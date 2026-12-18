"""Run with: python -m uvicorn app:app --host 127.0.0.1 --port 8000"""
from pathlib import Path
from functools import lru_cache
import json
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from inference import load_bundle, predict
ROOT=Path(__file__).resolve().parent
app=FastAPI(title="OncoExplain AI",description="Research benchmark API; not a clinical diagnostic tool.",version="1.0.0")
@lru_cache(maxsize=1)
def bundle():
    return load_bundle()
class PredictionRequest(BaseModel):
    features: dict[str,float]
@app.get("/")
def home():
    return FileResponse(ROOT/"static"/"index.html")
@app.get("/health")
def health():
    return {"status":"ok","model":bundle()["metrics"]["selected_model"]}
@app.get("/api/metrics")
def metrics():
    return bundle()["metrics"]
@app.get("/api/examples")
def examples():
    return json.loads((ROOT/"artifacts"/"demo_cases.json").read_text())
@app.get("/api/evaluation.png")
def evaluation():
    return FileResponse(ROOT/"artifacts"/"evaluation.png")
@app.post("/api/predict")
def prediction(request:PredictionRequest):
    try:
        return predict(bundle(),request.features)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))
