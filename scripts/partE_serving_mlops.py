import os
import sys
import time
import json
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from app.main import app
from mlops.pipeline_gates import DataQualityGate, ModelGate, OutputGate
from mlops.monitoring import MetricsTracker
from mlops.drift import run_drift_check

SEED = 42

print("Running MLOps checks...")

# --- 1. Data Gates ---
train = pd.read_csv("data/train_imputed.csv")
test = pd.read_csv("data/test_imputed.csv")

dq_gate = DataQualityGate(train)
dq_pass, dq_reasons = dq_gate.run()

# --- 2. API & Monitoring ---
tracker = MetricsTracker()
valid_order = {
    "order_id": 999999, "customer_id": 1, "restaurant_id": 10,
    "order_ts": "2026-01-01 12:00", "city": "Bengaluru", "items": 2,
    "order_value_inr": 500.0, "distance_km": 3.5, "prep_time_min": 15.0,
    "rider_load": 2, "weather": "clear", "payment_mode": "upi", "promo_used": 1
}

print("Simulating 200 API requests...")
with TestClient(app) as client:
    for _ in range(200):
        start = time.time()
        r = client.post("/predict/cancel-risk", json=valid_order)
        latency = (time.time() - start) * 1000
        if r.status_code == 200:
            tracker.record(latency, cancel_flag=r.json()["flag"])
        else:
            tracker.record(latency, is_error=True)

metrics = tracker.get_metrics()

# --- 3. Drift ---
print("Running drift checks...")
drift_test = run_drift_check(train, test)

# Shifted Test set
shifted_test = test.copy()
shifted_test["distance_km"] += 4.0
# Relabel weather to heavy_rain until exactly 25% (598 rows)
n_heavy_rain_target = int(len(shifted_test) * 0.25)
current_heavy_rain = (shifted_test["weather"] == "heavy_rain").sum()
rows_to_relabel = n_heavy_rain_target - current_heavy_rain
if rows_to_relabel > 0:
    idx_to_change = shifted_test[shifted_test["weather"] != "heavy_rain"].sample(rows_to_relabel, random_state=SEED).index
    shifted_test.loc[idx_to_change, "weather"] = "heavy_rain"

drift_shifted = run_drift_check(train, shifted_test)

# --- 4. Generate Report ---
md = []
md.append("# Part E - Serving, MLOps, Monitoring, and Responsible AI\n")

md.append("## 1. Release Gates\n")
md.append(f"**Data Quality Gate:** {'PASS' if dq_pass else 'FAIL'} {dq_reasons}\n")

md.append("## 2. Monitoring (200 simulated requests)\n")
md.append("| Metric | Value |\n|---|---|\n")
for k, v in metrics.items():
    md.append(f"| {k} | {v:.4f} |\n")

md.append("\n## 3. Drift Detection (Train vs Test)\n")
md.append("| Feature | KS p-value | PSI | Bins | Status |\n|---|---|---|---|---|\n")
for _, r in drift_test.iterrows():
    md.append(f"| {r['Feature']} | {r['KS p-value']} | {r['PSI']:.4f} | {r['Bins']} | {r['Status']} |\n")

md.append("\n## 4. Drift Detection (Train vs Shifted Test)\n")
md.append("| Feature | KS p-value | PSI | Bins | Status |\n|---|---|---|---|---|\n")
for _, r in drift_shifted.iterrows():
    md.append(f"| {r['Feature']} | {r['KS p-value']} | {r['PSI']:.4f} | {r['Bins']} | {r['Status']} |\n")

md.append("\n**Retraining Rule:** If more than 3 features show 'Significant drift' (PSI > 0.2), or if the distance_km PSI exceeds 0.2, schedule an immediate retraining pipeline. Otherwise, monitor PSI weekly.\n")

with open("reports/partE_serving_and_responsible_ai.md", "w") as f:
    f.write("\n".join(md))
    
print("Wrote reports/partE_serving_and_responsible_ai.md")