"""ML training, evaluation, and resonance-feature pipeline for EM-wave S11 tumor detection.

Uses NumPy + stdlib csv (no pandas dependency) so the Vercel Python serverless
bundle remains fast and well under bundle limits.

Models included:
    1. Logistic Regression (base linear model)
    2. Support Vector Machine (RBF kernel with probability calibration)
    3. Random Forest Classifier (compact ensemble tree model)

Label convention:
    0 -> without_tumor
    1 -> with_tumor
"""

from __future__ import annotations

import csv
import json
import os
import pickle
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np


BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"

FEATURE_COLUMNS = [
    "frequency_ghz",
    "s11_db",
    "s11_linear",
    "reflected_power_ratio",
    "vswr",
    "delta_from_healthy_db",
    "abs_delta_from_healthy_db",
]

CLASS_NAMES = {
    0: "without_tumor",
    1: "with_tumor",
}


def get_writable_artifacts_dir(artifacts_dir: Path = ARTIFACTS_DIR) -> Path:
    """Return writable directory for model artifacts (uses /tmp on read-only Vercel)."""
    if os.environ.get("VERCEL"):
        return Path("/tmp/tumor_artifacts")
    return artifacts_dir


def _read_csv_columns(csv_path: Path, columns: Sequence[str]) -> Dict[str, np.ndarray]:
    """Read numeric columns from a CSV file into float NumPy arrays."""
    buckets: Dict[str, List[float]] = {col: [] for col in columns}
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            for col in columns:
                buckets[col].append(float(row[col]))
    return {col: np.asarray(vals, dtype=float) for col, vals in buckets.items()}


def load_reference_curves(data_dir: Path = BASE_DIR) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load sorted reference (frequency, without_tumor_s11, with_tumor_s11) arrays."""
    cols = _read_csv_columns(
        data_dir / "raw_antenna_s11.csv",
        ["frequency_ghz", "without_tumor_s11_db", "with_tumor_s11_db"],
    )
    order = np.argsort(cols["frequency_ghz"])
    return (
        cols["frequency_ghz"][order],
        cols["without_tumor_s11_db"][order],
        cols["with_tumor_s11_db"][order],
    )


def build_feature_matrix(
    freqs: Sequence[float],
    s11_values: Sequence[float],
    ref_freqs: np.ndarray,
    ref_healthy_s11: np.ndarray,
) -> np.ndarray:
    """Build 2D NumPy feature matrix ordered strictly by FEATURE_COLUMNS."""
    freqs_arr = np.asarray(freqs, dtype=float)
    s11_arr = np.asarray(s11_values, dtype=float)

    gamma_mag = np.power(10.0, s11_arr / 20.0)
    power_ratio = np.power(10.0, s11_arr / 10.0)
    vswr = (1.0 + gamma_mag) / np.maximum(1.0 - gamma_mag, 1e-12)

    healthy_ref = np.interp(freqs_arr, ref_freqs, ref_healthy_s11)
    delta_healthy = s11_arr - healthy_ref
    abs_delta_healthy = np.abs(delta_healthy)

    return np.column_stack(
        [
            freqs_arr,
            s11_arr,
            gamma_mag,
            power_ratio,
            vswr,
            delta_healthy,
            abs_delta_healthy,
        ]
    )


def compute_rf_features_from_sweep(
    freqs: Sequence[float],
    s11_values: Sequence[float],
    data_dir: Path = BASE_DIR,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return sorted (freqs, s11_vals, feature_matrix) for a frequency sweep."""
    freqs_arr = np.asarray(freqs, dtype=float)
    s11_arr = np.asarray(s11_values, dtype=float)
    order = np.argsort(freqs_arr)
    freqs_arr = freqs_arr[order]
    s11_arr = s11_arr[order]

    ref_freqs, ref_healthy, _ = load_reference_curves(data_dir)
    matrix = build_feature_matrix(freqs_arr, s11_arr, ref_freqs, ref_healthy)
    return freqs_arr, s11_arr, matrix


def compute_single_point_features(
    frequency_ghz: float,
    s11_db: float,
    data_dir: Path = BASE_DIR,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Compute feature matrix + named dict solely from (frequency_ghz, s11_db)."""
    ref_freqs, ref_healthy, _ = load_reference_curves(data_dir)
    matrix = build_feature_matrix([float(frequency_ghz)], [float(s11_db)], ref_freqs, ref_healthy)
    named = {col: round(float(val), 6) for col, val in zip(FEATURE_COLUMNS, matrix[0])}
    return matrix, named


def extract_resonant_dips(
    freqs: Sequence[float],
    s11_values: Sequence[float],
    threshold_db: float = -10.0,
) -> List[Dict[str, float]]:
    """Find local S11 minima below threshold_db (antenna resonant frequencies)."""
    dips: List[Dict[str, float]] = []
    for i in range(1, len(s11_values) - 1):
        val = float(s11_values[i])
        if val < float(s11_values[i - 1]) and val < float(s11_values[i + 1]) and val < threshold_db:
            dips.append(
                {
                    "frequency_ghz": round(float(freqs[i]), 6),
                    "s11_db": round(val, 6),
                }
            )
    return dips


def build_models(
    rf_estimators: int = 150,
    svm_c: float = 10.0,
    lr_c: float = 1.0,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Instantiate the three supervised classification pipelines."""
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    return {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        alpha=1.0 / lr_c,
                        max_iter=2000,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "svm": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        SVC(
                            C=svm_c,
                            kernel="rbf",
                            gamma="scale",
                            random_state=random_state,
                        ),
                        cv=3,
                        ensemble=False,
                    ),
                ),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=rf_estimators,
            max_depth=14,
            min_samples_leaf=5,
            random_state=random_state,
            n_jobs=-1,
        ),
    }


def evaluate_model(model: Any, x_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
    """Compute classification metrics for a fitted model."""
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y_pred = model.predict(x_test)
    y_prob = model.predict_proba(x_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "confusion_matrix": cm.tolist(),
    }


def _augment_training_tolerance(
    freqs: np.ndarray,
    s11_vals: np.ndarray,
    labels: np.ndarray,
    ref_freqs: np.ndarray,
    ref_healthy: np.ndarray,
    ref_tumor: np.ndarray,
    copies: int = 4,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Add small measurement-tolerance jitter around S11 so models learn smooth margins."""
    rng = np.random.default_rng(seed)
    local_gap = np.abs(
        np.interp(freqs, ref_freqs, ref_tumor) - np.interp(freqs, ref_freqs, ref_healthy)
    )
    sigma = np.minimum(0.25 * local_gap, 0.4)

    aug_f = [freqs]
    aug_s = [s11_vals]
    aug_y = [labels]
    for _ in range(copies):
        aug_f.append(freqs)
        aug_s.append(s11_vals + rng.normal(0.0, sigma))
        aug_y.append(labels)

    x_aug = build_feature_matrix(
        np.concatenate(aug_f),
        np.concatenate(aug_s),
        ref_freqs,
        ref_healthy,
    )
    return x_aug, np.concatenate(aug_y)


def train_and_evaluate(
    data_dir: Path = BASE_DIR,
    artifacts_dir: Path = ARTIFACTS_DIR,
    rf_estimators: int = 150,
    svm_c: float = 10.0,
    lr_c: float = 1.0,
) -> Dict[str, Any]:
    """Train Logistic Regression, SVM, and Random Forest and evaluate on untouched test data."""
    from sklearn.model_selection import StratifiedKFold, cross_val_score

    ref_freqs, ref_healthy, ref_tumor = load_reference_curves(data_dir)
    train_cols = _read_csv_columns(data_dir / "antenna_s11_train.csv", ["frequency_ghz", "s11_db", "label"])
    test_cols = _read_csv_columns(data_dir / "antenna_s11_test.csv", ["frequency_ghz", "s11_db", "label"])
    full_cols = _read_csv_columns(data_dir / "antenna_s11_labelled_features.csv", ["frequency_ghz", "s11_db", "label"])

    x_train, y_train = _augment_training_tolerance(
        train_cols["frequency_ghz"],
        train_cols["s11_db"],
        train_cols["label"].astype(int),
        ref_freqs,
        ref_healthy,
        ref_tumor,
    )
    x_test = build_feature_matrix(test_cols["frequency_ghz"], test_cols["s11_db"], ref_freqs, ref_healthy)
    y_test = test_cols["label"].astype(int)

    x_full = build_feature_matrix(full_cols["frequency_ghz"], full_cols["s11_db"], ref_freqs, ref_healthy)
    y_full = full_cols["label"].astype(int)

    band_train_mask = full_cols["frequency_ghz"] < 58.0
    band_test_mask = full_cols["frequency_ghz"] >= 58.0
    x_band_train, y_band_train = _augment_training_tolerance(
        full_cols["frequency_ghz"][band_train_mask],
        full_cols["s11_db"][band_train_mask],
        full_cols["label"][band_train_mask].astype(int),
        ref_freqs,
        ref_healthy,
        ref_tumor,
    )
    x_band_test = x_full[band_test_mask]
    y_band_test = y_full[band_test_mask]

    models = build_models(rf_estimators=rf_estimators, svm_c=svm_c, lr_c=lr_c)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    results: Dict[str, Any] = {}
    fitted_models: Dict[str, Any] = {}

    display_names = {
        "logistic_regression": "Logistic Regression (Base)",
        "svm": "Support Vector Machine (RBF)",
        "random_forest": "Random Forest Classifier",
    }

    for name, model in models.items():
        model.fit(x_train, y_train)
        fitted_models[name] = model

        test_metrics = evaluate_model(model, x_test, y_test)
        cv_scores = cross_val_score(model, x_full, y_full, cv=cv, scoring="accuracy")

        band_model = build_models(rf_estimators=rf_estimators, svm_c=svm_c, lr_c=lr_c)[name]
        band_model.fit(x_band_train, y_band_train)
        band_acc = float((band_model.predict(x_band_test) == y_band_test).mean())

        extra: Dict[str, Any] = {}
        if name == "random_forest":
            importances = model.feature_importances_
            extra["feature_importances"] = [
                {"feature": col, "importance": round(float(imp), 4)}
                for col, imp in sorted(
                    zip(FEATURE_COLUMNS, importances),
                    key=lambda item: item[1],
                    reverse=True,
                )
            ]
        elif name == "logistic_regression":
            coefs = model.named_steps["clf"].coef_[0]
            extra["feature_weights"] = [
                {"feature": col, "weight": round(float(w), 4)}
                for col, w in sorted(
                    zip(FEATURE_COLUMNS, coefs),
                    key=lambda item: abs(item[1]),
                    reverse=True,
                )
            ]

        results[name] = {
            "display_name": display_names[name],
            "test_metrics": test_metrics,
            "cv_5fold_mean_accuracy": round(float(cv_scores.mean()), 4),
            "cv_5fold_std": round(float(cv_scores.std()), 4),
            "unseen_band_holdout_accuracy": round(band_acc, 4),
            **extra,
        }

    without_dips = extract_resonant_dips(ref_freqs, ref_healthy)
    with_dips = extract_resonant_dips(ref_freqs, ref_tumor)

    summary = {
        "dataset_info": {
            "total_points_per_sweep": int(len(ref_freqs)),
            "total_labelled_rows": int(len(y_full)),
            "train_rows": int(len(train_cols["label"])),
            "test_rows": int(len(y_test)),
            "frequency_min_ghz": float(ref_freqs.min()),
            "frequency_max_ghz": float(ref_freqs.max()),
            "frequency_step_ghz": 0.04,
            "sweep_count_per_class": 1,
            "labels": {"0": "without_tumor", "1": "with_tumor"},
            "features": FEATURE_COLUMNS,
        },
        "resonance_analysis": {
            "without_tumor_dips": without_dips,
            "with_tumor_dips": with_dips,
            "primary_resonance_without_tumor": min(without_dips, key=lambda d: d["s11_db"]),
            "primary_resonance_with_tumor": min(with_dips, key=lambda d: d["s11_db"]),
        },
        "models": results,
        "hyperparameters": {
            "rf_estimators": rf_estimators,
            "svm_c": svm_c,
            "lr_c": lr_c,
        },
    }

    target_dir = get_writable_artifacts_dir(artifacts_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    with (target_dir / "models.pkl").open("wb") as f:
        pickle.dump(fitted_models, f)
    with (target_dir / "metrics_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    output = train_and_evaluate()
    print(json.dumps(output["models"], indent=2))
