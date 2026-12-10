# Zomato Order Intelligence Platform 🍕📊
## Project Overview
The Zomato Order Intelligence Platform is a production-ready, end-to-end machine learning system built for a high-scale food-delivery platform. It handles the complete lifecycle of order intelligence: from cleaning raw, dirty data and predicting delivery times (ETA) and cancellation risks, to providing an AI-driven customer support assistant with strict guardrails, and finally serving everything via a monitored FastAPI MLOps pipeline.

## Problem Statement & Objectives
A food-delivery platform processes thousands of orders per hour. The business needs to:
1. **Predict Delivery Time (ETA):** Show customers an accurate arrival time (Stage 1).
2. **Predict Cancellation Risk:** Flag orders likely to fail, using a custom cost-based threshold to minimize financial loss (Stage 2 & 3).
3. **Customer Segmentation & Recommendation:** Identify customer clusters and recommend restaurants (Part C).
4. **AI Support Assistant:** Triage support tickets and answer policy questions using RAG, while resisting prompt injections (Part D).
5. **MLOps & Responsible AI:** Serve models via an API, monitor drift, and ensure fairness (Part E).

## Technologies Used
- **Data & ML:** Python 3.12, Pandas, Scikit-Learn, XGBoost, PyTorch, Imbalanced-Learn, SHAP.
- **NLP & Retrieval:** TF-IDF (chosen over ChromaDB for Windows compatibility), BM25, Hybrid RRF (Reciprocal Rank Fusion).
- **MLOps & Serving:** FastAPI, Uvicorn, Pydantic, Docker, Kolmogorov-Smirnov (KS) Test, Population Stability Index (PSI).

## Project Structure
```text
├── app/                  # FastAPI application (main.py)
├── data/                 # Data generator, raw data, and train/test splits
├── docs/                 # Verification logs, model cards, and decision records
├── experiments/          # experiment_log.csv tracking all model runs
├── guardrails/           # Input/Output safety checks (PII masking, injection defense)
├── mlops/                # Release gates, monitoring, and data drift detection
├── models/               # Saved .joblib and .pt models
├── reports/              # Markdown reports for each Part (A-E)
├── scripts/              # Runnable scripts to reproduce all results
├── src/                  # Core Python modules (cleaning, feature engineering)
├── tests/                # Automated API checks
└── README.md

#Data Dictionary(orders.csv)
1.order_id - 	Unique identifier for the order
2.customer_id	- Joins to customers.csv
3.restaurant_id - Joins to restaurants.csv
4.order_ts -	Order time (Mixed formats: YYYY-MM-DD and DD/MM/YYYY)
5.city -	City name  (Inconsistent case/spelling in raw data)
6.items - Number of items in the basket
7.order_value_inr - 	Basket value in Indian Rupees
8.distance_km -	Restaurant-to-customer distance
9.prep_time_min -	Kitchen preparation time
10.rider_load -	Orders already assigned to the rider
11.weather -	clear, rain, heavy_rain, or NA
12.payment_mode -	upi, card, cod, wallet
13.promo_used -	0 or 1
14.delivery_time_min -	Target of Stage 1 (ETA)
15.cancelled -   Target of Stage 2 and 3 (Cancellation risk)
16.refund_issued - Recorded after outcome (Excluded from features to prevent leakage)

#INSTALLATION & SETUP
1. install all the dependencies using this command:
python -m venv .venv
source .venv/bin/activate  # On Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

2. generate data
python data/generate_data.py

3. How to execute ?
# Part A: Clean and split data
PYTHONPATH=. python scripts/partA_clean_and_audit.py

# Part B: Train predictive models (ETA, Cancellation, Neural Net)
PYTHONPATH=. python scripts/partB_eta.py
PYTHONPATH=. python scripts/partB_cancel.py
PYTHONPATH=. python scripts/partB_neural.py

# Part C: Unsupervised & Recommender
PYTHONPATH=. python scripts/partC_customer_intelligence.py

# Part D: NLP & RAG
PYTHONPATH=. python scripts/partD_build_index.py
PYTHONPATH=. python scripts/partD_triage_rag_guardrails.py

# Part E: MLOps & Verification
PYTHONPATH=. python scripts/partE_serving_mlops.py
PYTHONPATH=. python tests/api_checks.py
 

