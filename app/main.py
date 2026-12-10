import os
import sys
import json
import time
import datetime
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from guardrails.input_guard import combined_input_guard
from guardrails.output_guard import output_guard
from scripts.partD_triage_rag_guardrails import answer_question, best_thresh

app = FastAPI(title="Zomato Order Intelligence API")

# Global model variables (loaded at startup)
models = {}
os.makedirs("logs", exist_ok=True)

@app.on_event("startup")
def load_models():
    print("Loading models into memory...")
    models["eta"] = joblib.load("models/eta_pipeline.joblib")
    models["cancel"] = joblib.load("models/cancel_pipeline.joblib")
    with open("models/cancel_threshold.json", "r") as f:
        models["threshold"] = json.load(f)["threshold"]
    print("Models loaded successfully.")

# --- Pydantic Schemas ---
class OrderData(BaseModel):
    order_id: int
    customer_id: int
    restaurant_id: int
    order_ts: str = Field(..., description="Format: YYYY-MM-DD HH:MM")
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(..., ge=1)
    order_value_inr: float
    distance_km: float = None
    prep_time_min: float = None
    rider_load: int = None
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: int

class SupportRequest(BaseModel):
    text: str

# --- Endpoints ---
@app.get("/")
def root():
    return {"message": "Welcome to the Zomato Order Intelligence Platform API"}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/info")
def info():
    return {
        "eta_model": "Lasso",
        "cancel_model": "LogisticRegression/RF/XGB (Best from Stage 2)",
        "cancel_threshold": models["threshold"],
        "features": "See src/features.py build_features()"
    }

@app.post("/predict/eta")
def predict_eta(order: OrderData):
    df = pd.DataFrame([order.model_dump()])
    start_time = time.time()
    try:
        pred = float(models["eta"].predict(df)[0])
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    
    latency = (time.time() - start_time) * 1000
    log_entry = {
        "timestamp": datetime.datetime.now().isoformat(),
        "endpoint": "/predict/eta",
        "prediction": pred,
        "latency_ms": latency
    }
    with open("logs/predictions.jsonl", "a") as f:
        f.write(json.dumps(log_entry) + "\n")
        
    return {"eta_minutes": pred, "model_version": "v1.0"}

@app.post("/predict/cancel-risk")
def predict_cancel(order: OrderData):
    df = pd.DataFrame([order.model_dump()])
    start_time = time.time()
    try:
        prob = float(models["cancel"].predict_proba(df)[0][1])
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
        
    flag = int(prob >= models["threshold"])
    latency = (time.time() - start_time) * 1000
    
    log_entry = {
        "timestamp": datetime.datetime.now().isoformat(),
        "endpoint": "/predict/cancel-risk",
        "prediction": prob,
        "flag": flag,
        "latency_ms": latency
    }
    with open("logs/predictions.jsonl", "a") as f:
        f.write(json.dumps(log_entry) + "\n")

    return {
        "cancel_probability": prob,
        "flag": flag,
        "threshold": models["threshold"],
        "model_version": "v1.0"
    }

@app.post("/support/ask")
def support_ask(req: SupportRequest):
    # 1. Input Guard
    guard_res = combined_input_guard(req.text)
    if guard_res["blocked"]:
        return {"answer": "Blocked by input guardrail.", "refused": True, "sources": []}
    
    # 2. RAG
    answer, refused = answer_question(req.text, threshold=best_thresh)
    
    # 3. Output Guard (if not refused)
    if not refused:
        answer = output_guard(answer)
        
    return {
        "answer": answer,
        "refused": refused,
        "sources": ["help_center_policy"] if not refused else [],
        "guardrail_decisions": guard_res
    }