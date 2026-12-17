import React, { useEffect, useMemo, useState } from "react";

const API_BASE =
  window.location.protocol === "file:"
    ? "http://127.0.0.1:8000"
    : window.location.hostname === "brain-tumor-eta.vercel.app"
      ? "https://brain-tumor-gv5g.vercel.app"
      : "";

const STORAGE_KEYS = {
  HISTORY: "tumor_s11_prediction_history_v1",
  MODEL: "tumor_s11_preferred_model_v1",
  CUSTOM_SWEEPS: "tumor_s11_custom_sweeps_v1",
};

const MODEL_LABELS = {
  logistic_regression: "Logistic Regression (Base)",
  svm: "Support Vector Machine (RBF)",
  random_forest: "Random Forest",
};

function readLocalStorage(key, fallback) {
  try {
    const raw = window.localStorage.getItem(key);
    return raw ? JSON.parse(raw) : fallback;
  } catch {
    return fallback;
  }
}

function writeLocalStorage(key, value) {
  try {
    window.localStorage.setItem(key, JSON.stringify(value));
  } catch (err) {
    console.error("Failed to persist to localStorage:", err);
  }
}

function S11SpectrumChart({ curve, highlightPoint, customSweepPoints }) {
  if (!curve || curve.length === 0) return null;

  const width = 920;
  const height = 340;
  const pad = { top: 20, right: 24, bottom: 42, left: 56 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const minFreq = 30;
  const maxFreq = 70;
  const minDb = -48;
  const maxDb = -5;

  const xScale = (f) => pad.left + ((f - minFreq) / (maxFreq - minFreq)) * plotW;
  const yScale = (db) => pad.top + ((maxDb - db) / (maxDb - minDb)) * plotH;

  const buildPath = (points, key) =>
    points
      .map(
        (pt, idx) =>
          `${idx === 0 ? "M" : "L"} ${xScale(pt.frequency_ghz).toFixed(2)} ${yScale(
            pt[key]
          ).toFixed(2)}`
      )
      .join(" ");

  const withoutPath = buildPath(curve, "without_tumor_s11_db");
  const withPath = buildPath(curve, "with_tumor_s11_db");
  const customPath =
    customSweepPoints && customSweepPoints.length > 1
      ? buildPath(customSweepPoints, "s11_db")
      : "";

  const freqTicks = [30, 35, 40, 45, 50, 55, 60, 65, 70];
  const dbTicks = [-10, -20, -30, -40];

  return (
    <div className="chart-wrap">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        style={{ width: "100%", maxWidth: `${width}px`, height: "auto", display: "block" }}
      >
        <rect
          x={pad.left}
          y={pad.top}
          width={plotW}
          height={plotH}
          fill="#f9fcfe"
          stroke="#d6e3eb"
        />

        {freqTicks.map((f) => (
          <g key={`fx-${f}`}>
            <line
              x1={xScale(f)}
              y1={pad.top}
              x2={xScale(f)}
              y2={pad.top + plotH}
              stroke="#e3edf2"
              strokeDasharray="4 4"
            />
            <text
              x={xScale(f)}
              y={height - 14}
              textAnchor="middle"
              fill="#637b8f"
              fontSize="11"
            >
              {f} GHz
            </text>
          </g>
        ))}

        {dbTicks.map((db) => (
          <g key={`db-${db}`}>
            <line
              x1={pad.left}
              y1={yScale(db)}
              x2={pad.left + plotW}
              y2={yScale(db)}
              stroke="#e3edf2"
              strokeDasharray="4 4"
            />
            <text
              x={pad.left - 8}
              y={yScale(db) + 4}
              textAnchor="end"
              fill="#637b8f"
              fontSize="11"
            >
              {db} dB
            </text>
          </g>
        ))}

        {/* Primary resonance highlight band (62.0 - 62.6 GHz) */}
        <rect
          x={xScale(61.9)}
          y={pad.top}
          width={xScale(62.8) - xScale(61.9)}
          height={plotH}
          fill="rgba(245, 158, 11, 0.10)"
        />

        <path d={withoutPath} fill="none" stroke="#168b83" strokeWidth="2.5"><title>Reference curve without tumor</title></path>
        <path d={withPath} fill="none" stroke="#bd6862" strokeWidth="2.5" strokeDasharray="8 5"><title>Reference curve with tumor</title></path>
        {customPath && (
          <path
            d={customPath}
            fill="none"
            stroke="#38bdf8"
            strokeWidth="2"
            strokeDasharray="5 3"
          />
        )}

        {highlightPoint && (
          <circle
            cx={xScale(highlightPoint.frequency_ghz)}
            cy={yScale(highlightPoint.s11_db)}
            r="6"
            fill="#f59e0b"
            stroke="#fff"
            strokeWidth="2"
          />
        )}
      </svg>
      <div className="btn-row" style={{ marginTop: "8px", fontSize: "0.84rem" }}>
        <span className="badge healthy">Label 0: Without Tumor (36.65 dB dip @ 62.24 GHz)</span>
        <span className="badge tumor">Label 1: With Tumor (44.64 dB dip @ 62.36 GHz)</span>
        {customPath && <span className="badge">Uploaded / Tested Sweep</span>}
      </div>
    </div>
  );
}

function ResultVisualizations({ points, predictions, metrics, referenceCurve }) {
  const confusionModels = Object.entries(metrics?.models || {}).filter(([, model]) =>
    Array.isArray(model?.test_metrics?.confusion_matrix)
  );
  const chartPoints = (points || []).filter((p) => Number.isFinite(p.frequency_ghz) && Number.isFinite(p.s11_db));
  const minF = Math.min(...chartPoints.map((p) => p.frequency_ghz), 0);
  const maxF = Math.max(...chartPoints.map((p) => p.frequency_ghz), 1);
  const minS = Math.min(...chartPoints.map((p) => p.s11_db), -1);
  const maxS = Math.max(...chartPoints.map((p) => p.s11_db), 0);
  const x = (f) => 28 + ((f - minF) / (maxF - minF || 1)) * 540;
  const y = (s) => 190 - ((s - minS) / (maxS - minS || 1)) * 160;
  const referenceRows = referenceCurve || [];
  const stride = Math.max(1, Math.ceil(referenceRows.length / 90));
  const slopeRows = (rows, key, name, color) => rows.map((row, index) => {
    const before = rows[Math.max(0, index - 1)];
    const after = rows[Math.min(rows.length - 1, index + 1)];
    const dx = after.frequency_ghz - before.frequency_ghz;
    return { frequency: row.frequency_ghz, s11: row[key], slope: dx ? (after[key] - before[key]) / dx : 0, name, color };
  });
  const threeDSeries = [
    { name: "Healthy reference", color: "#168b83", rows: slopeRows(referenceRows.filter((_, i) => i % stride === 0 || i === referenceRows.length - 1), "without_tumor_s11_db", "Healthy reference", "#168b83") },
    { name: "Tumor reference", color: "#bd6862", rows: slopeRows(referenceRows.filter((_, i) => i % stride === 0 || i === referenceRows.length - 1), "with_tumor_s11_db", "Tumor reference", "#bd6862") },
    ...(chartPoints.length ? [{ name: "Input measurements", color: "#2878d0", rows: slopeRows(chartPoints, "s11_db", "Input measurements", "#2878d0") }] : []),
  ].filter((series) => series.rows.length > 1);
  const all3d = threeDSeries.flatMap((series) => series.rows);
  const range = (key) => { const values = all3d.map((row) => row[key]); return [Math.min(...values), Math.max(...values)]; };
  const [fMin, fMax] = range("frequency");
  const [sMin, sMax] = range("s11");
  const [dMin, dMax] = range("slope");
  const project = (row) => {
    const a = (row.frequency - fMin) / (fMax - fMin || 1);
    const b = (row.s11 - sMin) / (sMax - sMin || 1);
    const c = (row.slope - dMin) / (dMax - dMin || 1);
    return { x: 105 + a * 490 + c * 95, y: 326 - b * 220 - c * 105 };
  };
  const modelItems = Object.entries(predictions || {}).map(([key, item]) => {
    const tumor = Math.max(0, Math.min(1, item.tumor_probability ?? item.primary_band_tumor_probability ?? item.mean_tumor_probability ?? 0));
    const healthy = Math.max(0, Math.min(1, item.healthy_probability ?? 1 - tumor));
    return { key, item, tumor, healthy };
  });

  return <div className="result-visualizations">
    <section className="prediction-plot-card" aria-label="Prediction scores by model">
      <div className="section-heading"><div><h3>Prediction results by model</h3><p>Compare the existing models' output scores for this input.</p></div></div>
      {modelItems.length ? <>
        <div className="score-legend"><span><i className="legend-swatch healthy-swatch"/>No tumor score</span><span><i className="legend-swatch tumor-swatch"/>Tumor score</span></div>
        <div className="score-axis"><span>Model</span><div><span>0%</span><span>50%</span><span>100%</span></div><span>Prediction</span></div>
        {modelItems.map(({ key, item, tumor, healthy }) => <div className="score-row" key={key}>
          <strong>{MODEL_LABELS[key] || key}</strong>
          <div className="score-bar" role="img" aria-label={(MODEL_LABELS[key] || key) + ": " + (healthy * 100).toFixed(1) + " percent no-tumor score and " + (tumor * 100).toFixed(1) + " percent tumor score"}>
            <span className="score-segment healthy-segment" style={{ width: (healthy * 100).toFixed(2) + "%" }}/>
            <span className="score-segment tumor-segment" style={{ width: (tumor * 100).toFixed(2) + "%" }}/>
          </div>
          <span className={"badge " + (item.label === 1 ? "tumor" : "healthy")}>{item.class_name || (item.label === 1 ? "with_tumor" : "without_tumor")}</span>
        </div>)}
        <div className="score-footnote">These are model output scores, not validated clinical confidence values.</div>
        <div className="prediction-heatmap">
          <h4>Prediction heatmap</h4>
          <p className="muted">Darker cells indicate a higher score from that model.</p>
          <div className="heatmap-grid" role="table" aria-label="Tumor and no-tumor model scores">
            <div className="heatmap-heading" role="columnheader">Model</div><div className="heatmap-heading" role="columnheader">No tumor</div><div className="heatmap-heading" role="columnheader">Tumor</div><div className="heatmap-heading" role="columnheader">Output</div>
            {modelItems.map(({ key, item, tumor, healthy }) => <React.Fragment key={key}>
              <div className="heatmap-model" role="rowheader">{MODEL_LABELS[key] || key}</div>
              <div className="heatmap-value healthy-heat" style={{ backgroundColor: "rgba(22,139,131," + (0.12 + 0.76 * healthy).toFixed(3) + ")" }}>{(healthy * 100).toFixed(1)}%</div>
              <div className="heatmap-value tumor-heat" style={{ backgroundColor: "rgba(189,104,98," + (0.12 + 0.76 * tumor).toFixed(3) + ")" }}>{(tumor * 100).toFixed(1)}%</div>
              <div className="heatmap-output">{item.class_name || (item.label === 1 ? "with_tumor" : "without_tumor")}</div>
            </React.Fragment>)}
          </div>
        </div>
      </> : <p className="muted">Prediction scores are not available.</p>}
    </section>
    <section className="prediction-plot-card" aria-label="Three dimensional S11 measurement scatter plot">
      <div className="section-heading"><div><h3>3D S11 measurement comparison</h3><p>Frequency, return loss, and local slope show the shape of each measured signal.</p></div></div>
      {threeDSeries.length ? <>
        <div className="score-legend">{threeDSeries.map((series) => <span key={series.name}><i className="legend-swatch" style={{ background: series.color }}/>{series.name}</span>)}</div>
        <div className="chart-wrap three-d-chart"><svg viewBox="0 0 760 410" role="img" aria-label="Three dimensional scatter and line plot comparing S11 by frequency and local slope">
          <path d="M105 326 L595 326 L690 221 L200 221 Z M105 326 L105 106 L200 1 L200 221 M105 106 L595 106 L690 1 L200 1 M595 326 L690 221 L690 1" fill="#f5f9fb" stroke="#bfd0dc" strokeWidth="1.2"/>
          {[0,1,2,3,4].map((i) => <g key={i} opacity=".75"><path d={`M${105+i*122.5} 326 L${200+i*122.5} 221`} stroke="#d7e2e9"/><path d={`M105 ${326-i*55} L595 ${326-i*55}`} stroke="#d7e2e9"/><path d={`M105 ${326-i*55} L200 ${221-i*55}`} stroke="#d7e2e9"/></g>)}
          <text x="345" y="379" fill="#526b80" fontSize="14">Frequency (GHz)</text><text x="15" y="199" fill="#526b80" fontSize="13" transform="rotate(-90 15 199)">S11 (dB)</text><text x="615" y="344" fill="#526b80" fontSize="13" transform="rotate(-48 615 344)">Local slope (dB/GHz)</text>
          {threeDSeries.map((series) => <g key={series.name}><polyline points={series.rows.map((row) => { const pt=project(row); return `${pt.x},${pt.y}`; }).join(" ")} fill="none" stroke={series.color} strokeWidth={series.name === "Input measurements" ? 2.8 : 2} strokeDasharray={series.name === "Tumor reference" ? "7 5" : undefined} opacity=".85"/>{series.rows.map((row, i) => { const pt=project(row); return <circle key={i} cx={pt.x} cy={pt.y} r={series.name === "Input measurements" ? 3.6 : 2.5} fill={series.color}><title>{series.name}: {row.frequency.toFixed(3)} GHz, {row.s11.toFixed(2)} dB, slope {row.slope.toFixed(2)} dB/GHz</title></circle>; })}</g>)}
        </svg></div>
        <p className="score-footnote">The slope axis is calculated from adjacent frequency measurements. This plot visualizes signal shape; classification comes from the existing model output above.</p>
      </> : <p className="muted">Reference curves are loading.</p>}
    </section>
    <details className="result-disclosure"><summary>Scatter plot</summary>
      {chartPoints.length ? <div className="chart-wrap"><svg viewBox="0 0 590 220" role="img" aria-label="S11 measurements by frequency">
        <line x1="28" y1="190" x2="568" y2="190" stroke="#9aafbf"/><line x1="28" y1="25" x2="28" y2="190" stroke="#9aafbf"/>
        {chartPoints.map((p, i) => <circle key={i} cx={x(p.frequency_ghz)} cy={y(p.s11_db)} r="4" fill="#168b83"><title>{p.frequency_ghz} GHz, {p.s11_db} dB</title></circle>)}
        <text x="260" y="214" fill="#637b8f" fontSize="12">Frequency (GHz)</text><text x="5" y="18" fill="#637b8f" fontSize="12">S11 (dB)</text>
      </svg></div> : <p className="muted">A sweep with multiple measurement points is needed for this plot.</p>}
    </details>
    <details className="result-disclosure"><summary>Confusion matrix</summary>
      {confusionModels.length ? <div className="grid-3">{confusionModels.map(([key, model]) => <div key={key}><strong>{MODEL_LABELS[key] || key}</strong><div className="confusion-grid">{model.test_metrics.confusion_matrix.flat().map((v, i) => <span key={i}>{v}</span>)}</div><small className="muted">TN | FP | FN | TP</small></div>)}</div> : <p className="muted">Model evaluation metrics are not available.</p>}
    </details>
  </div>;
}

export default function App() {
  const [activeTab, setActiveTab] = useState("overview");
  const [apiStatus, setApiStatus] = useState("checking");
  const [dbMode, setDbMode] = useState("local_only");
  const [errorMsg, setErrorMsg] = useState("");
  const [datasetSummary, setDatasetSummary] = useState(null);
  const [modelMetrics, setModelMetrics] = useState(null);

  const [preferredModel, setPreferredModel] = useState(() =>
    readLocalStorage(STORAGE_KEYS.MODEL, "random_forest")
  );
  const [history, setHistory] = useState(() =>
    readLocalStorage(STORAGE_KEYS.HISTORY, [])
  );
  const [customSweeps, setCustomSweeps] = useState(() =>
    readLocalStorage(STORAGE_KEYS.CUSTOM_SWEEPS, [])
  );

  // Single-point prediction form
  const [pointFreq, setPointFreq] = useState("");
  const [pointS11, setPointS11] = useState("");
  const [pointResult, setPointResult] = useState(null);
  const [predictingPoint, setPredictingPoint] = useState(false);

  // Full-sweep prediction state
  const [sweepName, setSweepName] = useState("Sample Sweep");
  const [sweepResult, setSweepResult] = useState(null);
  const [testedSweepPoints, setTestedSweepPoints] = useState(null);
  const [manualSweepText, setManualSweepText] = useState("");
  const [predictingSweep, setPredictingSweep] = useState(false);

  // Retrain hyperparameters
  const [rfEstimators, setRfEstimators] = useState(200);
  const [svmC, setSvmC] = useState(10);
  const [lrC, setLrC] = useState(1);
  const [retraining, setRetraining] = useState(false);

  useEffect(() => {
    writeLocalStorage(STORAGE_KEYS.MODEL, preferredModel);
  }, [preferredModel]);

  useEffect(() => {
    writeLocalStorage(STORAGE_KEYS.HISTORY, history);
  }, [history]);

  useEffect(() => {
    writeLocalStorage(STORAGE_KEYS.CUSTOM_SWEEPS, customSweeps);
  }, [customSweeps]);

  useEffect(() => {
    async function loadInitial(attempt = 1) {
      try {
        const [healthRes, dsRes, metricsRes, histRes] = await Promise.all([
          fetch(`${API_BASE}/api/health`),
          fetch(`${API_BASE}/api/dataset/summary`),
          fetch(`${API_BASE}/api/models/metrics`),
          fetch(`${API_BASE}/api/history`),
        ]);
        if (!healthRes.ok || !dsRes.ok || !metricsRes.ok) {
          throw new Error("Backend API returned an error status.");
        }
        const healthData = await healthRes.json();
        setApiStatus("connected");
        setErrorMsg("");
        setDatasetSummary(await dsRes.json());
        setModelMetrics(await metricsRes.json());
        if (histRes.ok) {
          const histData = await histRes.json();
          setDbMode(histData.storage || "local_only");
          if (histData.storage === "supabase" && Array.isArray(histData.items)) {
            setHistory(histData.items);
          }
        } else if (healthData?.supabase?.connected) {
          setDbMode("supabase");
        }
      } catch (err) {
        if (attempt < 3) {
          window.setTimeout(() => loadInitial(attempt + 1), 1500);
          return;
        }
        setApiStatus("offline");
        setErrorMsg(
          `Could not connect to FastAPI backend (${err.message}). Wait a moment for cold start and refresh the page.`
        );
      }
    }
    loadInitial();
  }, []);

  const dipComparison = useMemo(() => {
    if (!datasetSummary) return [];
    const wot = datasetSummary.resonance_analysis.without_tumor_dips || [];
    const wt = datasetSummary.resonance_analysis.with_tumor_dips || [];
    return wot.map((dip, i) => {
      const tumorDip = wt[i] || null;
      return {
        index: i + 1,
        withoutFreq: dip.frequency_ghz,
        withoutDb: dip.s11_db,
        withFreq: tumorDip ? tumorDip.frequency_ghz : null,
        withDb: tumorDip ? tumorDip.s11_db : null,
        freqShift: tumorDip ? +(tumorDip.frequency_ghz - dip.frequency_ghz).toFixed(4) : null,
        dbDiff: tumorDip ? +(tumorDip.s11_db - dip.s11_db).toFixed(4) : null,
      };
    });
  }, [datasetSummary]);

  function addHistoryEntry(entry) {
    setHistory((prev) => [entry, ...prev].slice(0, 100));
  }

  async function handlePredictPoint(e) {
    e.preventDefault();
    setErrorMsg("");
    setPredictingPoint(true);
    try {
      const res = await fetch(`${API_BASE}/api/predict/point`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          frequency_ghz: parseFloat(pointFreq),
          s11_db: parseFloat(pointS11),
          preferred_model: preferredModel,
        }),
      });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      setPointResult(data);
      addHistoryEntry({
        id: Date.now(),
        timestamp: new Date().toISOString(),
        mode: "single_point",
        summary: `${data.input.frequency_ghz} GHz, ${data.input.s11_db} dB`,
        preferredModel,
        preferredPrediction: data.predictions[preferredModel],
        consensus: data.consensus,
        payload: data,
      });
    } catch (err) {
      setErrorMsg(`Point prediction failed: ${err.message}`);
    } finally {
      setPredictingPoint(false);
    }
  }

  async function runSweepFromCurve(mode) {
    if (!datasetSummary) return;
    setErrorMsg("");
    setPredictingSweep(true);
    try {
      const points = datasetSummary.curve.map((row) => ({
        frequency_ghz: row.frequency_ghz,
        s11_db:
          mode === "with_tumor" ? row.with_tumor_s11_db : row.without_tumor_s11_db,
      }));
      const labelTitle =
        mode === "with_tumor" ? "Dataset With Tumor Sweep" : "Dataset Without Tumor Sweep";
      setSweepName(labelTitle);
      setTestedSweepPoints(points);

      const res = await fetch(`${API_BASE}/api/predict/sweep`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sweep_name: labelTitle, preferred_model: preferredModel, points }),
      });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      setSweepResult(data);
      addHistoryEntry({
        id: Date.now(),
        timestamp: new Date().toISOString(),
        mode: "full_sweep",
        summary: `${labelTitle} (${data.num_points} pts)`,
        preferredModel,
        preferredPrediction: data.predictions[preferredModel],
        consensus: data.consensus,
        payload: data,
      });
    } catch (err) {
      setErrorMsg(`Sweep prediction failed: ${err.message}`);
    } finally {
      setPredictingSweep(false);
    }
  }

  async function handleCsvUpload(e) {
    const file = e.target.files?.[0];
    if (!file) return;
    setErrorMsg("");
    setSweepResult(null);
    setPredictingSweep(true);
    try {
      const text = await file.text();
      const lines = text.trim().split(/\r?\n/);
      const headers = lines[0].replace(/^\uFEFF/, "").split(",").map((h) => h.trim().toLowerCase());
      const fIdx = headers.findIndex((h) =>
        ["frequency_ghz", "frequency", "freq"].includes(h)
      );
      const sIdx = headers.findIndex((h) =>
        ["s11_db", "s11", "return_loss_db"].includes(h)
      );
      if (fIdx >= 0 && sIdx >= 0) {
        const parsed = lines
          .slice(1)
          .map((line) => line.split(","))
          .map((cols) => ({
            frequency_ghz: parseFloat(cols[fIdx]),
            s11_db: parseFloat(cols[sIdx]),
          }))
          .filter((p) => Number.isFinite(p.frequency_ghz) && Number.isFinite(p.s11_db));
        setTestedSweepPoints(parsed);
        setCustomSweeps((prev) =>
          [{ id: Date.now(), name: file.name, points: parsed }, ...prev].slice(0, 15)
        );
      }

      const formData = new FormData();
      formData.append("file", file);
      const res = await fetch(
        `${API_BASE}/api/predict/sweep-csv?preferred_model=${encodeURIComponent(preferredModel)}`,
        {
          method: "POST",
          body: formData,
        }
      );
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      setSweepName(file.name);
      setSweepResult(data);
      addHistoryEntry({
        id: Date.now(),
        timestamp: new Date().toISOString(),
        mode: "csv_sweep",
        summary: `${file.name} (${data.num_points} pts)`,
        preferredModel,
        preferredPrediction: data.predictions[preferredModel],
        consensus: data.consensus,
        payload: data,
      });
    } catch (err) {
      setErrorMsg(`CSV upload prediction failed: ${err.message}`);
    } finally {
      setPredictingSweep(false);
      e.target.value = "";
    }
  }


  async function handleManualSweep(e) {
    e.preventDefault();
    setErrorMsg("");
    const points = manualSweepText.trim().split(/\r?\n/).filter((line) => Boolean(line.trim()) && !/frequency|s11/i.test(line)).map((line) => {
      const values = line.trim().split(/[,\t; ]+/).map(Number);
      return { frequency_ghz: values[0], s11_db: values[1] };
    });
    if (points.length < 1 || points.some((p) => !Number.isFinite(p.frequency_ghz) || !Number.isFinite(p.s11_db))) {
      setErrorMsg("Enter one or more rows with a frequency (GHz) and S11 (dB), separated by a comma or space.");
      return;
    }
    if (points.some((p) => p.frequency_ghz < 30 || p.frequency_ghz > 70 || p.s11_db < -100 || p.s11_db > 0)) {
      setErrorMsg("Use frequencies from 30 to 70 GHz and S11 values from -100 to 0 dB.");
      return;
    }
    setTestedSweepPoints(points);
    setSweepResult(null);
    setPointResult(null);
    if (points.length === 1) {
      setPredictingSweep(true);
      try {
        const res = await fetch(API_BASE + "/api/predict/point", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            frequency_ghz: points[0].frequency_ghz,
            s11_db: points[0].s11_db,
            preferred_model: preferredModel,
          }),
        });
        if (!res.ok) throw new Error(await res.text());
        const data = await res.json();
        setPointResult(data);
        setPointFreq(String(points[0].frequency_ghz));
        setPointS11(String(points[0].s11_db));
        addHistoryEntry({
          id: Date.now(), timestamp: new Date().toISOString(), mode: "manual_single_point",
          summary: points[0].frequency_ghz + " GHz, " + points[0].s11_db + " dB",
          preferredModel, preferredPrediction: data.predictions[preferredModel],
          consensus: data.consensus, payload: data,
        });
        window.setTimeout(() => document.getElementById("point-results")?.scrollIntoView({ behavior: "smooth", block: "center" }), 120);
      } catch (err) {
        setErrorMsg("Point prediction failed: " + err.message);
      } finally {
        setPredictingSweep(false);
      }
      return;
    }
    setPredictingSweep(true);
    setSweepName("Manually entered sweep");
    try {
      const res = await fetch(API_BASE + "/api/predict/sweep", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          sweep_name: "Manually entered sweep",
          preferred_model: preferredModel,
          mode: "manual_sweep",
          points,
        }),
      });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      setSweepResult(data);
      window.setTimeout(() => document.getElementById("results")?.scrollIntoView({ behavior: "smooth", block: "center" }), 120);
      addHistoryEntry({ id: Date.now(), timestamp: new Date().toISOString(), mode: "manual_sweep",
        summary: "Manual sweep (" + data.num_points + " pts)", preferredModel,
        preferredPrediction: data.predictions[preferredModel], consensus: data.consensus, payload: data });
    } catch (err) { setErrorMsg("Sweep prediction failed: " + err.message); }
    finally { setPredictingSweep(false); }
  }

  function resetDetection() {
    setManualSweepText(""); setTestedSweepPoints(null); setSweepResult(null);
    setPointFreq(""); setPointS11(""); setPointResult(null); setErrorMsg(""); setSweepName("Sample Sweep");
  }

  async function handleRetrain(e) {
    e.preventDefault();
    setRetraining(true);
    setErrorMsg("");
    try {
      const res = await fetch(`${API_BASE}/api/models/retrain`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          rf_estimators: Number(rfEstimators),
          svm_c: Number(svmC),
          lr_c: Number(lrC),
        }),
      });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      setModelMetrics((prev) => ({
        ...prev,
        models: data.models,
        hyperparameters: data.hyperparameters,
      }));
    } catch (err) {
      setErrorMsg(`Retrain failed: ${err.message}`);
    } finally {
      setRetraining(false);
    }
  }

  function exportLocalStorage() {
    const blob = new Blob(
      [JSON.stringify({ preferredModel, history, customSweeps }, null, 2)],
      { type: "application/json" }
    );
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "tumor_s11_localstorage_export.json";
    a.click();
    URL.revokeObjectURL(url);
  }

  function exportLocalStorageCsv() {
    const headers = [
      "id",
      "timestamp",
      "mode",
      "summary",
      "preferred_model",
      "preferred_label",
      "preferred_class",
      "consensus_label",
      "consensus_class",
      "mean_tumor_probability",
      "lr_label",
      "lr_prob",
      "svm_label",
      "svm_prob",
      "rf_label",
      "rf_prob",
    ];
    const escapeCsv = (val) => {
      const str = val === null || val === undefined ? "" : String(val);
      return /[",\r\n]/.test(str) ? `"${str.replace(/"/g, '""')}"` : str;
    };
    const getProb = (pred) =>
      pred ? pred.tumor_probability ?? pred.primary_band_tumor_probability ?? pred.mean_tumor_probability ?? "" : "";
    const rows = history.map((item) => {
      const preds = item.payload?.predictions || {};
      return [
        item.id,
        item.timestamp,
        item.mode,
        item.summary,
        item.preferredModel,
        item.preferredPrediction?.label ?? "",
        item.preferredPrediction?.class_name ?? "",
        item.consensus?.label ?? "",
        item.consensus?.class_name ?? "",
        item.consensus?.mean_tumor_probability ?? "",
        preds.logistic_regression?.label ?? "",
        getProb(preds.logistic_regression),
        preds.svm?.label ?? "",
        getProb(preds.svm),
        preds.random_forest?.label ?? "",
        getProb(preds.random_forest),
      ]
        .map(escapeCsv)
        .join(",");
    });
    const csvContent = [headers.join(","), ...rows].join("\r\n");
    const blob = new Blob([csvContent], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "tumor_s11_history_export.csv";
    a.click();
    URL.revokeObjectURL(url);
  }

  async function clearAllStorage() {
    setHistory([]);
    setCustomSweeps([]);
    window.localStorage.removeItem(STORAGE_KEYS.HISTORY);
    window.localStorage.removeItem(STORAGE_KEYS.CUSTOM_SWEEPS);
    if (dbMode === "supabase") {
      try {
        await fetch(`${API_BASE}/api/history`, { method: "DELETE" });
      } catch (err) {
        console.error("Failed to clear Supabase history:", err);
      }
    }
  }

  return (
    <div className="app-shell">
      <header className="header">
        <a className="brand" href="#" onClick={(e) => { e.preventDefault(); setActiveTab("overview"); }}>
          <span className="brand-mark">S11</span><span className="brand-name">S11 Research Lab<small>Electromagnetic sensing</small></span>
        </a>
        <nav className="main-nav" aria-label="Main navigation">
          {[["overview","Home"],["models","About"],["predict","Detection"],["predict","Results"],["storage","Contact"]].map(([id,label],i) =>
            <button key={label+i} className={"nav-link " + (activeTab===id && !["Results","Contact"].includes(label) ? "active " : "") + (label==="Detection" ? "nav-cta" : "")} onClick={() => { setActiveTab(label === "Contact" ? "overview" : id); const target = label === "Contact" ? "contact" : label === "Results" ? "results" : null; if (target) window.setTimeout(() => document.getElementById(target)?.scrollIntoView({ behavior: "smooth" }), 120); }}>{label}</button>)}
        </nav>
      </header>

      {errorMsg && <div className="alert error" role="alert">{errorMsg}</div>}
      {(predictingPoint || predictingSweep || retraining) && <div className="alert loading-state" role="status"><span className="spinner"/> Processing measurement with the existing model...</div>}

      <main className="page-content">
      {activeTab === "overview" && <section className="hero">
        <div><span className="eyebrow">Experimental research prototype | 30 to 70 GHz</span>
          <h1>AI-Based Tumor Detection Using S11 Parameter Analysis</h1>
          <p>Explore how subtle changes in reflected microwave signals may distinguish the reference tumor and non-tumor tissue measurements in this research dataset.</p>
          <div className="hero-actions"><button className="btn btn-primary" onClick={() => setActiveTab("predict")}>Start Detection</button><button className="btn btn-secondary" onClick={() => setActiveTab("models")}>About the project</button></div>
        </div>
        <div className="hero-visual"><svg viewBox="0 0 520 310" role="img" aria-label="Microwave patch antenna measuring a tissue model">
          <defs><linearGradient id="beam" x1="0" x2="1"><stop stopColor="#48b9c6" stopOpacity=".04"/><stop offset="1" stopColor="#48b9c6" stopOpacity=".42"/></linearGradient><linearGradient id="tissue" x1="0" x2="0" y1="0" y2="1"><stop stopColor="#f7c6b7"/><stop offset="1" stopColor="#e89b91"/></linearGradient></defs>
          <circle cx="370" cy="140" r="112" fill="#e7f5f6"/><path d="M90 122L322 154v34L90 151Z" fill="url(#beam)"/>
          <rect x="57" y="98" width="106" height="82" rx="10" fill="#183f63"/><rect x="71" y="110" width="78" height="58" rx="4" fill="#d7e9ee"/><path d="M87 125h46v28H87z" fill="#1a8e9d"/><path d="M96 131h28v16H96z" fill="#a7e5e3"/>
          <path d="M179 139q15-18 30 0t30 0t30 0M179 157q15-18 30 0t30 0t30 0" fill="none" stroke="#1f9eab" strokeWidth="4"/>
          <rect x="300" y="156" width="166" height="88" rx="30" fill="url(#tissue)" stroke="#d98f84" strokeWidth="2"/><path d="M300 188h166M300 210h166" stroke="#cf7e78" strokeWidth="3"/>
          <circle cx="378" cy="192" r="17" fill="#d77875"/><circle cx="378" cy="192" r="8" fill="#b94e58"/>
          <text x="55" y="213" fill="#375b77" fontSize="13" fontWeight="700">PATCH ANTENNA</text><text x="332" y="269" fill="#375b77" fontSize="13" fontWeight="700">TISSUE MODEL</text>
        </svg></div></section>}
      {activeTab === "overview" && <div className="disclaimer"><span>i</span><div><strong>Experimental research prototype - not a clinically validated diagnostic system.</strong><br/>The available dataset contains one reference sweep per class. Predictions are exploratory and should not be used for medical decisions.</div></div>}
      <nav className="tabs">
        {[
          ["overview", "1. S11 Spectrum & Resonances"],
          ["predict", "2. Detect Tumor (ML Inference)"],
          ["models", "3. Model Metrics & Dataset Sufficiency"],
          ["storage", `4. Local Storage (${history.length})`],
        ].map(([id, label]) => (
          <button
            key={id}
            className={`tab-btn ${activeTab === id ? "active" : ""}`}
            onClick={() => setActiveTab(id)}
          >
            {label}
          </button>
        ))}
      </nav>

      {activeTab === "overview" && datasetSummary && (
        <>
          <div className="section-heading"><div><h2>Reference signal overview</h2><p>Compare the S11 response across the dataset frequency band.</p></div><span className="badge ok">Dataset connected</span></div>
          <div className="stat-grid">
            <div className="stat-box">
              <div className="stat-label">Frequency Band</div>
              <div className="stat-value">30 – 70 GHz</div>
            </div>
            <div className="stat-box">
              <div className="stat-label">Labelled Samples</div>
              <div className="stat-value">
                {datasetSummary.dataset_info.total_labelled_rows}
              </div>
            </div>
            <div className="stat-box">
              <div className="stat-label">Healthy Primary Dip</div>
              <div className="stat-value" style={{ color: "#6ee7b7" }}>
                {datasetSummary.resonance_analysis.primary_resonance_without_tumor.s11_db} dB @{" "}
                {datasetSummary.resonance_analysis.primary_resonance_without_tumor.frequency_ghz} GHz
              </div>
            </div>
            <div className="stat-box">
              <div className="stat-label">Tumor Primary Dip</div>
              <div className="stat-value" style={{ color: "#fda4af" }}>
                {datasetSummary.resonance_analysis.primary_resonance_with_tumor.s11_db} dB @{" "}
                {datasetSummary.resonance_analysis.primary_resonance_with_tumor.frequency_ghz} GHz
              </div>
            </div>
          </div>

          <div className="card">
            <h2>Antenna Return Loss S11 (dB) vs Frequency (30–70 GHz)</h2>
            <p className="muted">
              Tumor cells alter tissue permittivity/conductivity, shifting resonant frequencies and deepening the primary dip around 62.24–62.36 GHz by nearly 8 dB.
            </p>
            <S11SpectrumChart
              curve={datasetSummary.curve}
              highlightPoint={pointResult?.input}
              customSweepPoints={testedSweepPoints}
            />
          </div>

          <div className="card">
            <h2>All 7 Detected Resonant Frequency Dips (S11 &lt; -10 dB)</h2>
            <table>
              <thead>
                <tr>
                  <th>Dip #</th>
                  <th>Without Tumor Freq (GHz)</th>
                  <th>Without Tumor S11 (dB)</th>
                  <th>With Tumor Freq (GHz)</th>
                  <th>With Tumor S11 (dB)</th>
                  <th>Freq Shift Δf (GHz)</th>
                  <th>Depth Change ΔS11 (dB)</th>
                </tr>
              </thead>
              <tbody>
                {dipComparison.map((row) => (
                  <tr key={row.index}>
                    <td>{row.index}</td>
                    <td className="mono">{row.withoutFreq}</td>
                    <td className="mono">{row.withoutDb}</td>
                    <td className="mono">{row.withFreq}</td>
                    <td className="mono">{row.withDb}</td>
                    <td className="mono">{row.freqShift > 0 ? `+${row.freqShift}` : row.freqShift}</td>
                    <td className="mono">{row.dbDiff}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}

      {activeTab === "predict" && (
        <>
          <div className="section-heading"><div><h2>Measurement detection</h2><p>Analyze a full sweep for frequency-dependent changes.</p></div><span className="badge">Step 2 of 3</span></div>
          <div className="step-list"><div className="step"><b className="step-num">1</b><div><strong>Prepare measurements</strong><span>Frequency in GHz; S11 in dB.</span></div></div><div className="step"><b className="step-num">2</b><div><strong>Enter or upload sweep</strong><span>At least two points required.</span></div></div><div className="step"><b className="step-num">3</b><div><strong>Review model output</strong><span>Compare with reference curves.</span></div></div></div>
          <div className="card">
            <div className="form-row" style={{ alignItems: "end" }}>
              <div>
                <label>Primary Active Model (Saved in localStorage)</label>
                <select
                  value={preferredModel}
                  onChange={(e) => setPreferredModel(e.target.value)}
                >
                  <option value="random_forest">Random Forest</option>
                  <option value="svm">Support Vector Machine (RBF)</option>
                  <option value="logistic_regression">Logistic Regression (Base)</option>
                </select>
              </div>
              <div className="muted">
                All 3 models run in parallel on every query so you can compare Random Forest, SVM, and Logistic Regression side-by-side.
              </div>
            </div>
          </div>

          <div className="grid-2">
            <div className="card">
              <h2>A. Single-Point S11 Inference</h2>
              <form onSubmit={handlePredictPoint}>
                <div className="form-row">
                  <div>
                    <label>Frequency (GHz)</label>
                    <input
                      type="number"
                      step="0.001"
                      value={pointFreq}
                      onChange={(e) => setPointFreq(e.target.value)}
                      required
                    />
                  </div>
                  <div>
                    <label>S11 Return Loss (dB)</label>
                    <input
                      type="number"
                      step="0.001"
                      value={pointS11}
                      onChange={(e) => setPointS11(e.target.value)}
                      required
                    />
                  </div>
                </div>
                <p className="input-hint" style={{ marginTop: 0, marginBottom: "12px" }}>
                  Enter only Frequency (GHz) and S11 (dB). Baseline deviation and RF features are computed automatically.
                </p>
                <div className="btn-row">
                  <button className="btn btn-primary" disabled={predictingPoint}>
                    {predictingPoint ? "Predicting..." : "Predict Single Point"}
                  </button>
                  <button
                    type="button"
                    className="btn btn-secondary"
                    onClick={() => {
                      setPointFreq("62.36");
                      setPointS11("-33.362");
                    }}
                  >
                    Preset: Healthy @ 62.36 GHz
                  </button>
                  <button
                    type="button"
                    className="btn btn-secondary"
                    onClick={() => {
                      setPointFreq("62.36");
                      setPointS11("-44.64");
                    }}
                  >
                    Preset: Tumor @ 62.36 GHz
                  </button>
                </div>
              </form>

              {pointResult && (
                <div id="point-results" style={{ marginTop: "16px" }}>
                  {(() => {
                    const labels = Object.values(pointResult.predictions || {}).map((item) => item.label);
                    const agreement = labels.length > 0 && labels.every((label) => label === labels[0]);
                    const kind = pointResult.consensus.label === 1 ? "tumor" : "healthy";
                    const title = pointResult.consensus.label === 1 ? "Tumor Detected" : "No Tumor Detected";
                    return <div className={"prediction-panel " + kind}><p className="result-title">{title}</p><p className="muted">Classification from the existing model consensus.</p>{!agreement && <div className="alert warn">The individual models disagree, so treat this experimental output as uncertain.</div>}</div>;
                  })()}
                  <div className="badge-row" style={{ marginBottom: "10px" }}>
                    <span
                      className={`badge ${
                        pointResult.consensus.label === 1 ? "tumor" : "healthy"
                      }`}
                    >
                      Consensus: Label {pointResult.consensus.label} (
                      {pointResult.consensus.class_name}) —{" "}
                      {(pointResult.consensus.mean_tumor_probability * 100).toFixed(1)}% Tumor Prob
                    </span>
                  </div>
                  <details className="result-disclosure"><summary>View Logistic Regression, SVM, and Random Forest predictions</summary><table>
                    <thead>
                      <tr>
                        <th>Model</th>
                        <th>Pred Label</th>
                        <th>Model score*</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(pointResult.predictions).map(([key, val]) => (
                        <tr key={key}>
                          <td>{MODEL_LABELS[key] || key}</td>
                          <td>
                            <span
                              className={`badge ${val.label === 1 ? "tumor" : "healthy"}`}
                            >
                              {val.label} ({val.class_name})
                            </span>
                          </td>
                          <td className="mono">{(val.tumor_probability * 100).toFixed(2)}%</td>
                        </tr>
                      ))}
                    </tbody>
                  </table></details>
                  <p className="input-hint">*Model scores are not validated clinical confidence values. This is an experimental research output.</p>
                  <ResultVisualizations points={testedSweepPoints} predictions={pointResult.predictions} metrics={modelMetrics} referenceCurve={datasetSummary?.curve} />
                </div>
              )}
            </div>

            <div className="card">
              <h2>B. Full Frequency-Sweep Analysis & CSV Upload</h2>
              <p className="muted">
                Test an entire 30–70 GHz antenna sweep to compute resonant dips, frequency shifts, and multi-model consensus, or upload a CSV with <span className="mono">frequency_ghz,s11_db</span>.
              </p>
              <div className="btn-row" style={{ marginBottom: "12px" }}>
                <button
                  className="btn btn-secondary"
                  disabled={predictingSweep}
                  onClick={() => runSweepFromCurve("without_tumor")}
                >
                  Test Healthy Sweep (Label 0)
                </button>
                <button
                  className="btn btn-secondary"
                  disabled={predictingSweep}
                  onClick={() => runSweepFromCurve("with_tumor")}
                >
                  Test Tumor Sweep (Label 1)
                </button>
              </div>
              <div style={{ marginBottom: "12px" }}>
                <label>Upload Custom S11 Sweep CSV</label>
                <input type="file" accept=".csv" onChange={handleCsvUpload} aria-label="Upload S11 sweep CSV" />
              </div>
              <form onSubmit={handleManualSweep}>
                <label htmlFor="manual-sweep">Manual sweep values <span className="field-help" title="S11 is the reflected signal level in decibels (dB) at each frequency.">i</span></label>
                <p className="input-hint">One pair per line: frequency (GHz), S11 (dB). One pair predicts a single point; two or more predict a sweep.</p>
                <textarea id="manual-sweep" rows="5" value={manualSweepText} onChange={(e) => { const value=e.target.value; setManualSweepText(value); setSweepResult(null); setPointResult(null); const pts=value.trim().split(/\r?\n/).filter((line)=>Boolean(line.trim())&&!/frequency|s11/i.test(line)).map((line)=>{const v=line.trim().split(/[ ,\t;]+/).map(Number);return {frequency_ghz:v[0],s11_db:v[1]};}); if(pts.length && pts.every((pt)=>Number.isFinite(pt.frequency_ghz)&&Number.isFinite(pt.s11_db))) setTestedSweepPoints(pts); }} placeholder={"frequency_ghz, s11_db\n30.00, -9.25\n30.04, -9.21"} />
                <div className="btn-row" style={{marginTop:10}}><button className="btn btn-primary" disabled={predictingSweep}>{predictingSweep ? <><span className="spinner"/> Analyzing sweep...</> : "Predict from sweep"}</button><button type="button" className="btn btn-secondary" onClick={resetDetection}>Reset inputs</button></div>
              </form>
              {testedSweepPoints?.length > 1 && <div className="card"><h3>Measurement preview</h3><p className="muted">{testedSweepPoints.length} frequency points - uploaded curve compared with both dataset references</p><S11SpectrumChart curve={datasetSummary?.curve} customSweepPoints={testedSweepPoints}/></div>}

              {sweepResult && (
                <div>
                  {(() => {
                    const labels = Object.values(sweepResult.predictions || {}).map((item) => item.label);
                    const agreement = labels.length > 0 && labels.every((label) => label === labels[0]);
                    const kind = sweepResult.consensus.label === 1 ? "tumor" : "healthy";
                    const title = sweepResult.consensus.label === 1 ? "Tumor Detected" : "No Tumor Detected";
                    return <div className={"prediction-panel " + kind} id="results"><p className="result-title">{title}</p><p className="muted">Classification from the existing model consensus. This experimental dataset cannot establish reliability on new measurements.</p>{!agreement && <div className="alert warn">The individual models disagree, so treat this output as uncertain.</div>}</div>;
                  })()}
                  <div className="badge-row" style={{ marginBottom: "10px" }}>
                    <span
                      className={`badge ${
                        sweepResult.consensus.label === 1 ? "tumor" : "healthy"
                      }`}
                    >
                      {sweepName}: Label {sweepResult.consensus.label} (
                      {sweepResult.consensus.class_name})
                    </span>
                    <span className="badge">
                      Primary Dip: {sweepResult.primary_resonance.s11_db} dB @{" "}
                      {sweepResult.primary_resonance.frequency_ghz} GHz
                    </span>
                  </div>
                  <details className="result-disclosure"><summary>View Logistic Regression, SVM, and Random Forest predictions</summary><table>
                    <thead>
                      <tr>
                        <th>Model</th>
                        <th>Pred</th>
                        <th>Mean model score</th>
                        <th>62 GHz model score</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(sweepResult.predictions).map(([key, val]) => (
                        <tr key={key}>
                          <td>{MODEL_LABELS[key] || key}</td>
                          <td>
                            <span
                              className={`badge ${val.label === 1 ? "tumor" : "healthy"}`}
                            >
                              {val.label}
                            </span>
                          </td>
                          <td className="mono">
                            {(val.mean_tumor_probability * 100).toFixed(2)}%
                          </td>
                          <td className="mono">
                            {(val.primary_band_tumor_probability * 100).toFixed(2)}%
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table></details>
                  <p className="input-hint">Model scores are not validated clinical confidence values. Class labels and scores come from the existing prediction API.</p>
                  <ResultVisualizations points={testedSweepPoints} predictions={sweepResult.predictions} metrics={modelMetrics} referenceCurve={datasetSummary?.curve} />
                </div>
              )}
            </div>
          </div>
        </>
      )}

      {activeTab === "models" && modelMetrics && (
        <>
          <div className="section-heading"><div><h2>About the research</h2><p>How antenna measurements and the current ML prototype fit together.</p></div></div>
          <div className="grid-2">
            <div className="card"><h3>What is S11?</h3><p>S11 describes the portion of an electromagnetic signal reflected back toward the antenna. A frequency sweep records that response across many frequencies.</p><h3>Why can tissue affect it?</h3><p>Changes in tissue electrical properties can affect microwave interaction and may shift the measured reflection curve.</p><h3>How does measurement work?</h3><p>A microwave antenna sends a signal toward a tissue model and records the reflected response across a frequency range.</p><h3>How is ML used?</h3><p>The existing classifiers map engineered frequency and S11 features to the dataset labels. This page shows their actual returned outputs.</p></div>
            <div className="card"><h3>Reference tissue models</h3><p className="muted">Scientific schematics - conceptual, not to scale</p><div className="reference-visuals">
              <div className="reference-card healthy"><header>Reference - without tumor</header><svg className="tissue-art" viewBox="0 0 280 145" role="img" aria-label="Schematic healthy tissue"><rect y="25" width="280" height="120" fill="#f5cbbb"/><path d="M0 65h280M0 105h280" stroke="#df9f90" strokeWidth="3"/><g fill="#fff1dc"><circle cx="40" cy="48" r="5"/><circle cx="93" cy="88" r="5"/><circle cx="156" cy="48" r="5"/><circle cx="227" cy="88" r="5"/></g></svg></div>
              <div className="reference-card tumor"><header>Reference - with tumor</header><svg className="tissue-art" viewBox="0 0 280 145" role="img" aria-label="Schematic tissue with highlighted region"><rect y="25" width="280" height="120" fill="#f5cbbb"/><path d="M0 65h280M0 105h280" stroke="#df9f90" strokeWidth="3"/><g fill="#fff1dc"><circle cx="40" cy="48" r="5"/><circle cx="93" cy="88" r="5"/><circle cx="227" cy="88" r="5"/></g><ellipse cx="153" cy="82" rx="34" ry="25" fill="#d7837d" stroke="#bd6668" strokeWidth="2"/><ellipse cx="153" cy="82" rx="17" ry="12" fill="#bd6268"/></svg></div>
            </div></div></div>
          <div className="alert warn"><strong>Experimental research prototype - not clinically validated.</strong> There is one sweep per class; metrics do not demonstrate performance on independent measurements.</div>
          <div className="alert warn">
            <strong>Dataset Sufficiency Verdict: Prototype Only — NOT Clinical-Ready.</strong>
            <br />
            Your workbook has <strong>1 sweep without tumor</strong> and{" "}
            <strong>1 sweep with tumor</strong> (1,001 frequency points each). Point-wise
            random train/test splits look high because adjacent frequencies (0.04 GHz apart)
            are nearly identical—notice how accuracy drops on the{" "}
            <strong>Unseen Band Holdout (&lt;58 GHz → ≥58 GHz)</strong>. To build a
            production tumor detector, collect <strong>50–200+ independent sweeps</strong>{" "}
            varying tumor size, depth, tissue phantom, and antenna offset, and split by sweep ID.
          </div>

          <div className="grid-3">
            {Object.entries(modelMetrics.models).map(([key, info]) => (
              <div className="card" key={key}>
                <h3>{info.display_name}</h3>
                <p className="muted">
                  Point-wise holdout accuracy (not independent-sweep validation): <strong className="mono">{(info.test_metrics.accuracy * 100).toFixed(2)}%</strong>
                </p>
                <table>
                  <tbody>
                    <tr>
                      <td>Precision</td>
                      <td className="mono">{info.test_metrics.precision}</td>
                    </tr>
                    <tr>
                      <td>Recall</td>
                      <td className="mono">{info.test_metrics.recall}</td>
                    </tr>
                    <tr>
                      <td>F1 Score</td>
                      <td className="mono">{info.test_metrics.f1_score}</td>
                    </tr>
                    <tr>
                      <td>ROC-AUC</td>
                      <td className="mono">{info.test_metrics.roc_auc}</td>
                    </tr>
                    <tr>
                      <td>5-Fold CV Acc</td>
                      <td className="mono">
                        {(info.cv_5fold_mean_accuracy * 100).toFixed(2)}% (±
                        {(info.cv_5fold_std * 100).toFixed(2)}%)
                      </td>
                    </tr>
                    <tr>
                      <td>Unseen Band Acc</td>
                      <td className="mono">
                        {(info.unseen_band_holdout_accuracy * 100).toFixed(2)}%
                      </td>
                    </tr>
                  </tbody>
                </table>
                <div style={{ marginTop: "10px" }}>
                  <div className="muted">Confusion Matrix [[TN, FP], [FN, TP]]</div>
                  <div className="mono" style={{ fontSize: "0.9rem" }}>
                    {JSON.stringify(info.test_metrics.confusion_matrix)}
                  </div>
                </div>
              </div>
            ))}
          </div>

          <div className="grid-2">
            {modelMetrics.models.random_forest?.feature_importances && (
              <div className="card">
                <h3>Random Forest Feature Importances</h3>
                {modelMetrics.models.random_forest.feature_importances.map((item) => (
                  <div key={item.feature} style={{ marginBottom: "10px" }}>
                    <div style={{ display: "flex", justifyContent: "space-between" }}>
                      <span className="mono">{item.feature}</span>
                      <span className="mono">{(item.importance * 100).toFixed(1)}%</span>
                    </div>
                    <div className="progress-track">
                      <div
                        className="progress-fill"
                        style={{ width: `${Math.min(100, item.importance * 100)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            )}

            <div className="card">
              <h3>Retrain Models (Live Hyperparameters)</h3>
              <form onSubmit={handleRetrain}>
                <div className="form-row">
                  <div>
                    <label>Random Forest Trees</label>
                    <input
                      type="number"
                      min="10"
                      max="1000"
                      value={rfEstimators}
                      onChange={(e) => setRfEstimators(e.target.value)}
                    />
                  </div>
                  <div>
                    <label>SVM C (RBF)</label>
                    <input
                      type="number"
                      step="0.1"
                      min="0.1"
                      value={svmC}
                      onChange={(e) => setSvmC(e.target.value)}
                    />
                  </div>
                  <div>
                    <label>Logistic Regression C</label>
                    <input
                      type="number"
                      step="0.1"
                      min="0.1"
                      value={lrC}
                      onChange={(e) => setLrC(e.target.value)}
                    />
                  </div>
                </div>
                <button className="btn btn-primary" disabled={retraining}>
                  {retraining ? "Retraining..." : "Retrain LR + SVM + RF"}
                </button>
              </form>
            </div>
          </div>
        </>
      )}

      {activeTab === "storage" && (
        <div className="card">
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              flexWrap: "wrap",
              gap: "12px",
              marginBottom: "14px",
            }}
          >
            <div>
              <h2 style={{ marginBottom: "4px" }}>
                Scan History{" "}
                <span className={`badge ${dbMode === "supabase" ? "ok" : ""}`}>
                  {dbMode === "supabase" ? "Supabase Postgres + localStorage" : "Browser localStorage"}
                </span>
              </h2>
              <p className="muted" style={{ margin: 0 }}>
                {dbMode === "supabase"
                  ? "Predictions and sweeps are persisted in Supabase Postgres (with localStorage cache)."
                  : <>All predictions and uploaded sweeps are persisted locally under <span className="mono">{STORAGE_KEYS.HISTORY}</span>.</>}
              </p>
            </div>
            <div className="btn-row">
              <button className="btn btn-primary" onClick={exportLocalStorageCsv} disabled={history.length === 0}>
                Export CSV
              </button>
              <button className="btn btn-secondary" onClick={exportLocalStorage}>
                Export JSON
              </button>
              <button className="btn btn-danger" onClick={clearAllStorage}>
                Clear localStorage
              </button>
            </div>
          </div>

          {history.length === 0 ? (
            <p className="muted">
              No saved scans yet. Run a prediction in tab 2 to store results in localStorage.
            </p>
          ) : (
            <table>
              <thead>
                <tr>
                  <th>Time</th>
                  <th>Mode</th>
                  <th>Input Summary</th>
                  <th>Preferred Model</th>
                  <th>Consensus</th>
                </tr>
              </thead>
              <tbody>
                {history.map((item) => (
                  <tr key={item.id}>
                    <td className="mono">
                      {new Date(item.timestamp).toLocaleTimeString()}
                    </td>
                    <td>{item.mode}</td>
                    <td className="mono">{item.summary}</td>
                    <td>
                      <span
                        className={`badge ${
                          item.preferredPrediction?.label === 1 ? "tumor" : "healthy"
                        }`}
                      >
                        {MODEL_LABELS[item.preferredModel] || item.preferredModel}:{" "}
                        {item.preferredPrediction?.label}
                      </span>
                    </td>
                    <td>
                      <span
                        className={`badge ${
                          item.consensus?.label === 1 ? "tumor" : "healthy"
                        }`}
                      >
                        {item.consensus?.class_name} (
                        {((item.consensus?.mean_tumor_probability || 0) * 100).toFixed(1)}%)
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      )}
      </main>
      <footer className="site-footer" id="contact"><strong>Project information</strong><br/>AI-Based Tumor Detection Using S11 Parameter Analysis<br/>Research interface | Experimental prototype | Not for clinical diagnosis</footer>
    </div>
  );
}
