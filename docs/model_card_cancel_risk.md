# Model Card: Cancellation Risk
- **Intended Use:** Flag high-risk orders for proactive customer support confirmation calls.
- **Training Data:** `data/train.csv`. Positive class = 6.5%.
- **Metrics:** PR-AUC, Recall, Precision at the business threshold (see `reports/partB_cancel_risk.md`).
- **Limitations:** Flags may over-index on COD (Cash on Delivery) and long distances. Human oversight required.
- **Ethical Considerations:** High false-positive rates could lead to annoyance if customers are called unnecessarily.