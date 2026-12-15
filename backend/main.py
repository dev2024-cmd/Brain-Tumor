"""FastAPI backend for EM-wave S11 Antenna Tumor Detection (Vercel + Supabase ready)."""

from __future__ import annotations

import csv
import io
import json
import pickle
from typing import Any, Dict, List

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.ml_pipeline import (
    ARTIFACTS_DIR,
    BASE_DIR,
    CLASS_NAMES,
    compute_rf_features_from_sweep,
    compute_single_point_features,
    extract_resonant_dips,
    get_writable_artifacts_dir,
    load_reference_curves,
    train_and_evaluate,
)
from backend.supabase_client import (
    check_supabase_connection,
    clear_predictions,
    insert_custom_sweep,
    insert_prediction,
    is_supabase_configured,
    list_predictions,
)


FRONTEND_DIR = BASE_DIR / "frontend"
FRONTEND_DIST_DIR = FRONTEND_DIR / "dist"
FRONTEND_VENDOR_DIR = FRONTEND_DIR / "vendor"
STANDALONE_HTML = FRONTEND_DIR / "standalone.html"

app = FastAPI(
    title="EM-Wave S11 Tumor Detection API",
    description=(
        "Supervised ML backend (Logistic Regression, SVM, Random Forest) "
        "for antenna S11 return-loss tumor classification with Supabase persistence."
    ),
    version="1.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PointPredictRequest(BaseModel):
    frequency_ghz: float = Field(..., ge=1.0, le=120.0, description="Frequency in GHz")
    s11_db: float = Field(..., ge=-100.0, le=0.0, description="Return loss S11 in dB")
    preferred_model: str = Field("random_forest", description="Active model selected in UI")


class SweepPoint(BaseModel):
    frequency_ghz: float
    s11_db: float


class SweepPredictRequest(BaseModel):
    sweep_name: str = "Custom Sweep"
    preferred_model: str = "random_forest"
    mode: str = "full_sweep"
    points: List[SweepPoint]


class RetrainRequest(BaseModel):
    rf_estimators: int = Field(150, ge=10, le=1000)
    svm_c: float = Field(10.0, gt=0.0, le=1000.0)
    lr_c: float = Field(1.0, gt=0.0, le=1000.0)


_STATE: Dict[str, Any] = {
    "models": None,
    "summary": None,
}


def ensure_models_loaded() -> None:
    """Load pre-trained models and metrics summary (falling back to /tmp or training if missing)."""
    if _STATE["models"] is not None and _STATE["summary"] is not None:
        return

    writable_dir = get_writable_artifacts_dir(ARTIFACTS_DIR)
    for candidate_dir in (writable_dir, ARTIFACTS_DIR):
        models_path = candidate_dir / "models.pkl"
        summary_path = candidate_dir / "metrics_summary.json"
        if models_path.exists() and summary_path.exists():
            with models_path.open("rb") as f:
                _STATE["models"] = pickle.load(f)
            with summary_path.open("r", encoding="utf-8") as f:
                _STATE["summary"] = json.load(f)
            return

    summary = train_and_evaluate()
    with (writable_dir / "models.pkl").open("rb") as f:
        _STATE["models"] = pickle.load(f)
    _STATE["summary"] = summary


@app.on_event("startup")
def on_startup() -> None:
    ensure_models_loaded()


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    ensure_models_loaded()
    return {
        "status": "ok",
        "models_loaded": list(_STATE["models"].keys()),
        "supabase": check_supabase_connection(),
    }


@app.get("/api/dataset/summary")
def get_dataset_summary() -> Dict[str, Any]:
    ensure_models_loaded()
    ref_freqs, ref_healthy, ref_tumor = load_reference_curves(BASE_DIR)
    curve = [
        {
            "frequency_ghz": round(float(f), 6),
            "without_tumor_s11_db": round(float(h), 6),
            "with_tumor_s11_db": round(float(t), 6),
            "delta_db": round(float(t - h), 6),
        }
        for f, h, t in zip(ref_freqs, ref_healthy, ref_tumor)
    ]
    return {
        "dataset_info": _STATE["summary"]["dataset_info"],
        "resonance_analysis": _STATE["summary"]["resonance_analysis"],
        "curve": curve,
    }


@app.get("/api/models/metrics")
def get_model_metrics() -> Dict[str, Any]:
    ensure_models_loaded()
    return {
        "models": _STATE["summary"]["models"],
        "hyperparameters": _STATE["summary"]["hyperparameters"],
        "dataset_info": _STATE["summary"]["dataset_info"],
    }


@app.post("/api/models/retrain")
def retrain_models(req: RetrainRequest) -> Dict[str, Any]:
    summary = train_and_evaluate(
        rf_estimators=req.rf_estimators,
        svm_c=req.svm_c,
        lr_c=req.lr_c,
    )
    target_dir = get_writable_artifacts_dir(ARTIFACTS_DIR)
    with (target_dir / "models.pkl").open("rb") as f:
        _STATE["models"] = pickle.load(f)
    _STATE["summary"] = summary
    return {
        "message": "Models retrained successfully.",
        "models": summary["models"],
        "hyperparameters": summary["hyperparameters"],
    }


def _persist_prediction_to_supabase(
    mode: str,
    summary_text: str,
    preferred_model: str,
    predictions: Dict[str, Any],
    consensus: Dict[str, Any],
    frequency_ghz: float | None = None,
    s11_db: float | None = None,
) -> Dict[str, Any] | None:
    return insert_prediction(
        {
            "mode": mode,
            "summary": summary_text,
            "frequency_ghz": frequency_ghz,
            "s11_db": s11_db,
            "preferred_model": preferred_model,
            "consensus_label": int(consensus["label"]),
            "consensus_class": str(consensus["class_name"]),
            "mean_tumor_probability": float(consensus["mean_tumor_probability"]),
            "model_outputs": predictions,
        }
    )


@app.post("/api/predict/point")
def predict_single_point(req: PointPredictRequest) -> Dict[str, Any]:
    ensure_models_loaded()
    feature_matrix, named_features = compute_single_point_features(
        frequency_ghz=req.frequency_ghz,
        s11_db=req.s11_db,
    )

    predictions: Dict[str, Any] = {}
    for model_key, model in _STATE["models"].items():
        prob_tumor = float(model.predict_proba(feature_matrix)[0, 1])
        pred_label = int(prob_tumor >= 0.5)
        predictions[model_key] = {
            "label": pred_label,
            "class_name": CLASS_NAMES[pred_label],
            "tumor_probability": round(prob_tumor, 4),
            "healthy_probability": round(1.0 - prob_tumor, 4),
        }

    avg_prob = float(np.mean([p["tumor_probability"] for p in predictions.values()]))
    consensus_label = int(avg_prob >= 0.5)
    consensus = {
        "label": consensus_label,
        "class_name": CLASS_NAMES[consensus_label],
        "mean_tumor_probability": round(avg_prob, 4),
    }

    db_row = _persist_prediction_to_supabase(
        mode="single_point",
        summary_text=f"{req.frequency_ghz} GHz, {req.s11_db} dB",
        preferred_model=req.preferred_model,
        predictions=predictions,
        consensus=consensus,
        frequency_ghz=req.frequency_ghz,
        s11_db=req.s11_db,
    )

    return {
        "input": {"frequency_ghz": req.frequency_ghz, "s11_db": req.s11_db},
        "engineered_features": named_features,
        "predictions": predictions,
        "consensus": consensus,
        "db_saved": db_row is not None,
        "db_id": db_row.get("id") if db_row else None,
    }


def _run_sweep_prediction(
    sweep_name: str,
    freqs: List[float],
    s11_vals: List[float],
    preferred_model: str = "random_forest",
    mode: str = "full_sweep",
) -> Dict[str, Any]:
    ensure_models_loaded()
    if len(freqs) < 2:
        raise HTTPException(status_code=400, detail="A frequency sweep requires at least 2 points.")

    sorted_freqs, sorted_s11, x_sweep = compute_rf_features_from_sweep(freqs, s11_vals)

    dips = extract_resonant_dips(sorted_freqs.tolist(), sorted_s11.tolist())
    min_idx = int(np.argmin(sorted_s11))
    primary_dip = min(dips, key=lambda d: d["s11_db"]) if dips else {
        "frequency_ghz": round(float(sorted_freqs[min_idx]), 6),
        "s11_db": round(float(sorted_s11[min_idx]), 6),
    }

    healthy_ref = _STATE["summary"]["resonance_analysis"]["primary_resonance_without_tumor"]
    tumor_ref = _STATE["summary"]["resonance_analysis"]["primary_resonance_with_tumor"]

    model_results: Dict[str, Any] = {}
    band_mask = (sorted_freqs >= 61.5) & (sorted_freqs <= 63.5)
    has_band = bool(band_mask.any())
    for model_key, model in _STATE["models"].items():
        probs = model.predict_proba(x_sweep)[:, 1]
        mean_prob = float(np.mean(probs))
        band_prob = float(np.mean(probs[band_mask])) if has_band else mean_prob
        decision_prob = band_prob if has_band else mean_prob
        pred_label = int(decision_prob >= 0.5)
        model_results[model_key] = {
            "label": pred_label,
            "class_name": CLASS_NAMES[pred_label],
            "mean_tumor_probability": round(mean_prob, 4),
            "primary_band_tumor_probability": round(band_prob, 4),
            "tumor_point_fraction": round(float((probs >= 0.5).mean()), 4),
        }

    consensus_prob = float(
        np.mean(
            [
                m["primary_band_tumor_probability"] if has_band else m["mean_tumor_probability"]
                for m in model_results.values()
            ]
        )
    )
    consensus_label = int(consensus_prob >= 0.5)
    consensus = {
        "label": consensus_label,
        "class_name": CLASS_NAMES[consensus_label],
        "mean_tumor_probability": round(consensus_prob, 4),
    }

    db_row = _persist_prediction_to_supabase(
        mode=mode,
        summary_text=f"{sweep_name} ({len(sorted_freqs)} pts)",
        preferred_model=preferred_model,
        predictions=model_results,
        consensus=consensus,
        frequency_ghz=primary_dip["frequency_ghz"],
        s11_db=primary_dip["s11_db"],
    )
    if is_supabase_configured():
        insert_custom_sweep(
            {
                "sweep_name": sweep_name,
                "num_points": int(len(sorted_freqs)),
                "primary_dip_freq_ghz": primary_dip["frequency_ghz"],
                "primary_dip_s11_db": primary_dip["s11_db"],
                "consensus_label": consensus_label,
                "points": [
                    {"frequency_ghz": round(float(f), 6), "s11_db": round(float(s), 6)}
                    for f, s in zip(sorted_freqs, sorted_s11)
                ],
            }
        )

    return {
        "sweep_name": sweep_name,
        "num_points": int(len(sorted_freqs)),
        "frequency_range_ghz": [
            round(float(sorted_freqs.min()), 4),
            round(float(sorted_freqs.max()), 4),
        ],
        "resonant_dips": dips,
        "primary_resonance": primary_dip,
        "shift_vs_healthy_ref": {
            "delta_freq_ghz": round(float(primary_dip["frequency_ghz"] - healthy_ref["frequency_ghz"]), 6),
            "delta_s11_db": round(float(primary_dip["s11_db"] - healthy_ref["s11_db"]), 6),
            "healthy_ref": healthy_ref,
            "tumor_ref": tumor_ref,
        },
        "predictions": model_results,
        "consensus": consensus,
        "db_saved": db_row is not None,
        "db_id": db_row.get("id") if db_row else None,
    }


@app.post("/api/predict/sweep")
def predict_sweep(req: SweepPredictRequest) -> Dict[str, Any]:
    freqs = [p.frequency_ghz for p in req.points]
    s11_vals = [p.s11_db for p in req.points]
    return _run_sweep_prediction(
        req.sweep_name,
        freqs,
        s11_vals,
        preferred_model=req.preferred_model,
        mode=req.mode,
    )


@app.post("/api/predict/sweep-csv")
async def predict_sweep_csv(
    file: UploadFile = File(...),
    preferred_model: str = Query("random_forest"),
) -> Dict[str, Any]:
    raw_bytes = await file.read()
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=400, detail="Uploaded CSV must be UTF-8 encoded.") from exc

    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise HTTPException(status_code=400, detail="CSV file is empty or missing headers.")

    norm_map = {col.strip().lower(): col for col in reader.fieldnames}
    freq_col = next((norm_map[k] for k in ("frequency_ghz", "frequency", "freq") if k in norm_map), None)
    s11_col = next((norm_map[k] for k in ("s11_db", "s11", "return_loss_db") if k in norm_map), None)

    if not freq_col or not s11_col:
        raise HTTPException(
            status_code=400,
            detail="CSV must contain frequency (frequency_ghz/frequency) and S11 (s11_db/s11) columns.",
        )

    freqs: List[float] = []
    s11_vals: List[float] = []
    for row in reader:
        try:
            freqs.append(float(row[freq_col]))
            s11_vals.append(float(row[s11_col]))
        except (TypeError, ValueError):
            continue

    return _run_sweep_prediction(
        file.filename or "Uploaded CSV",
        freqs,
        s11_vals,
        preferred_model=preferred_model,
        mode="csv_sweep",
    )


@app.get("/api/history")
def get_prediction_history(limit: int = Query(100, ge=1, le=500)) -> Dict[str, Any]:
    conn = check_supabase_connection()
    if not conn.get("connected"):
        return {
            "storage": "local_only",
            "supabase": conn,
            "items": [],
        }

    rows = list_predictions(limit=limit)
    items = []
    for row in rows:
        preds = row.get("model_outputs") or {}
        pref = row.get("preferred_model") or "random_forest"
        items.append(
            {
                "id": row.get("id"),
                "timestamp": row.get("created_at"),
                "mode": row.get("mode"),
                "summary": row.get("summary"),
                "preferredModel": pref,
                "preferredPrediction": preds.get(pref)
                or {
                    "label": row.get("consensus_label"),
                    "class_name": row.get("consensus_class"),
                },
                "consensus": {
                    "label": row.get("consensus_label"),
                    "class_name": row.get("consensus_class"),
                    "mean_tumor_probability": row.get("mean_tumor_probability"),
                },
                "payload": {"predictions": preds},
                "source": "supabase",
            }
        )
    return {
        "storage": "supabase",
        "supabase": conn,
        "items": items,
    }


@app.delete("/api/history")
def delete_prediction_history() -> Dict[str, Any]:
    if not is_supabase_configured():
        return {"cleared": False, "storage": "local_only"}
    cleared = clear_predictions()
    return {"cleared": cleared, "storage": "supabase"}


if FRONTEND_VENDOR_DIR.exists():
    app.mount("/vendor", StaticFiles(directory=FRONTEND_VENDOR_DIR), name="vendor")

if FRONTEND_DIST_DIR.exists():
    assets_dir = FRONTEND_DIST_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")


@app.get("/", response_class=HTMLResponse)
def serve_frontend() -> Any:
    dist_index = FRONTEND_DIST_DIR / "index.html"
    if dist_index.exists():
        return FileResponse(dist_index)
    if STANDALONE_HTML.exists():
        return FileResponse(STANDALONE_HTML)
    return HTMLResponse("<h1>EM-Wave S11 Tumor Detection API</h1><p>Visit <a href='/docs'>/docs</a>.</p>")
