# Model Card: ETA Regression
- **Intended Use:** Estimate delivery time for customers at order checkout.
- **Training Data:** `data/train.csv` (orders from Jan-Apr 2026).
- **Metrics:** Test RMSE and MAE are recorded in `experiments/experiment_log.csv`.
- **Limitations:** Fails on extreme weather or missing distance data. Predictions should be shown as a range (e.g., 30-35 mins).
- **Ethical Considerations:** No direct PII used; however, predictions might affect rider pay if used for dispatching.