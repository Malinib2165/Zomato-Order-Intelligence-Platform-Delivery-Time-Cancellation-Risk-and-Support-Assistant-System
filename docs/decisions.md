# Architecture Decision Records (ADR)

## 1. Using Lasso for ETA
**Context:** Needed fast, interpretable ETA predictions.
**Decision:** Used Lasso regression.
**Consequence:** Highly interpretable, fast, and achieved >30% RMSE reduction over baseline.

## 2. Using a Cost-Based Threshold for Cancellation
**Context:** Missing a cancellation (FN) costs 120 INR, while a false alarm (FP) costs 15 INR.
**Decision:** Moved the probability threshold away from 0.5 to minimize total business cost.
**Consequence:** Maximizes savings but lowers overall accuracy.

## 3. TF-IDF over ChromaDB
**Context:** Windows Python 3.12 environment failed to compile `chroma-hnswlib`.
**Decision:** Implemented a custom TF-IDF cosine-similarity index.
**Consequence:** Fast, zero-compilation, works fully offline. Limited semantic search compared to neural embeddings.