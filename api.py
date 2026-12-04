import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ART = Path(__file__).parent / "artifacts"
MAX_ROWS = 100_000

model = joblib.load(ART / "best_model.joblib")
with open(ART / "model_meta.json") as f:
    META = json.load(f)
FEATURES = META["features"]
SAMPLE = pd.read_csv(ART / "sample_traffic.csv")

app = FastAPI(
    title="Network Traffic Classification API",
    description="Classifies network flows as NORMAL or SUSPICIOUS (CIC-IDS2017, Decision Tree).",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
# confusion_matrices.png / feature_importance.png yahan se milengi: /static/<file>
app.mount("/static", StaticFiles(directory=str(ART)), name="static")


class FlowRequest(BaseModel):
    features: dict[str, float]
    threshold: float = Field(0.5, ge=0.0, le=1.0)


def _label(p: float, threshold: float) -> str:
    return "SUSPICIOUS" if p >= threshold else "NORMAL"


def _run_csv(raw: bytes, threshold: float):
    try:
        df = pd.read_csv(io.BytesIO(raw), encoding="latin-1", low_memory=False)
    except Exception as e:
        raise HTTPException(400, detail=f"Could not read CSV: {e}")
    df.columns = df.columns.str.strip()
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise HTTPException(422, detail={"missing_columns": missing})
    truncated = len(df) > MAX_ROWS
    df = df.head(MAX_ROWS).copy()
    df[FEATURES] = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    df[FEATURES] = df[FEATURES].replace([np.inf, -np.inf], np.nan)
    before = len(df)
    df = df.dropna(subset=FEATURES).reset_index(drop=True)
    removed = before - len(df)
    if df.empty:
        raise HTTPException(422, detail="No valid rows after removing missing/infinite values.")
    proba = model.predict_proba(df[FEATURES].astype("float64"))[:, 1]
    df["Suspicious_probability"] = proba.round(4)
    df["Prediction"] = np.where(proba >= threshold, "SUSPICIOUS", "NORMAL")
    return df, removed, truncated


@app.get("/")
def health():
    return {"status": "ok", "model": META["best_model"], "n_features": len(FEATURES)}


@app.get("/features")
def features():
    return {"model": META["best_model"], "features": FEATURES, "stats": META["feature_stats"]}


@app.get("/metrics")
def metrics():
    comp = pd.read_csv(ART / "model_comparison.csv")
    per = pd.read_csv(ART / "per_attack_detection.csv")
    return {
        "best_model": META["best_model"],
        "comparison": json.loads(comp.to_json(orient="records")),
        "per_attack": json.loads(per.to_json(orient="records")),
        "images": {
            "confusion_matrices": "/static/confusion_matrices.png",
            "feature_importance": "/static/feature_importance.png",
        },
    }


@app.get("/sample")
def sample(kind: str = "suspicious"):
    kind = kind.lower()
    if kind not in ("normal", "suspicious"):
        raise HTTPException(400, detail="kind must be 'normal' or 'suspicious'")
    if kind == "normal":
        sub = SAMPLE[SAMPLE["Attack_Type"] == "BENIGN"]
    else:
        sub = SAMPLE[SAMPLE["Attack_Type"] != "BENIGN"]
    row = sub.sample(1).iloc[0]
    return {
        "kind": kind,
        "attack_type": str(row["Attack_Type"]),
        "features": {f: float(row[f]) for f in FEATURES},
    }


@app.post("/predict")
def predict(req: FlowRequest):
    missing = [f for f in FEATURES if f not in req.features]
    if missing:
        raise HTTPException(422, detail={"missing_features": missing})
    row = pd.DataFrame([{f: req.features[f] for f in FEATURES}]).astype("float64")
    p = float(model.predict_proba(row)[0, 1])
    return {
        "prediction": _label(p, req.threshold),
        "suspicious_probability": round(p, 4),
        "threshold": req.threshold,
    }


@app.post("/predict-csv")
async def predict_csv(file: UploadFile = File(...), threshold: float = 0.5):
    df, removed, truncated = _run_csv(await file.read(), threshold)
    n_susp = int((df["Prediction"] == "SUSPICIOUS").sum())
    by_attack = None
    if "Attack_Type" in df.columns:
        ct = pd.crosstab(df["Attack_Type"], df["Prediction"]).reindex(
            columns=["NORMAL", "SUSPICIOUS"], fill_value=0)
        by_attack = {k: {c: int(v) for c, v in r.items()}
                     for k, r in ct.to_dict(orient="index").items()}
    cols = ["Prediction", "Suspicious_probability"] + FEATURES
    if "Attack_Type" in df.columns:
        cols.append("Attack_Type")
    return {
        "total": len(df),
        "suspicious": n_susp,
        "normal": len(df) - n_susp,
        "suspicious_percent": round(100 * n_susp / len(df), 2),
        "rows_removed_invalid": removed,
        "truncated_to_max_rows": truncated,
        "by_attack_type": by_attack,
        "results_shown": min(len(df), 1000),
        "results": json.loads(df[cols].head(1000).to_json(orient="records")),
    }


@app.post("/predict-csv/download")
async def predict_csv_download(file: UploadFile = File(...), threshold: float = 0.5):
    df, _, _ = _run_csv(await file.read(), threshold)
    return Response(
        content=df.to_csv(index=False),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=classification_results.csv"},
    )
