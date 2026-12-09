# Part B Stage 3 - Neural-Network Challenger

## 1. Architecture & Parameter Count

- Input dim: 32

- Formula parameters: 4417

- `sum(p.numel())`: 4417

- Architecture: Input -> Linear(64) -> BatchNorm -> ReLU -> Linear(32) -> BatchNorm -> ReLU -> Linear(1)


## 2. Training Loop

| Epoch | Loss | Val PR-AUC | Learning Rate |
|---|---|---|---|
| 1 | 1.4707 | 0.2016 | 0.001000 |
| 2 | 1.1589 | 0.2485 | 0.001000 |
| 3 | 1.0911 | 0.2567 | 0.001000 |
| 4 | 1.0550 | 0.2704 | 0.001000 |
| 5 | 1.0271 | 0.2760 | 0.001000 |
| 6 | 1.0020 | 0.2773 | 0.001000 |
| 7 | 0.9918 | 0.2833 | 0.001000 |
| 8 | 0.9725 | 0.2833 | 0.001000 |
| 9 | 0.9511 | 0.2874 | 0.001000 |
| 10 | 0.9405 | 0.2899 | 0.001000 |
| 11 | 0.9286 | 0.2866 | 0.001000 |
| 12 | 0.9160 | 0.2892 | 0.001000 |
| 13 | 0.8974 | 0.2902 | 0.001000 |
| 14 | 0.8877 | 0.2925 | 0.001000 |
| 15 | 0.8761 | 0.2884 | 0.001000 |
| 16 | 0.8693 | 0.2846 | 0.001000 |
| 17 | 0.8558 | 0.2926 | 0.001000 |
| 18 | 0.8365 | 0.2906 | 0.001000 |
| 19 | 0.8290 | 0.2835 | 0.001000 |
| 20 | 0.8203 | 0.2816 | 0.001000 |
| 21 | 0.8019 | 0.2815 | 0.001000 |
| 22 | 0.7874 | 0.2820 | 0.000500 |
| 23 | 0.7853 | 0.2816 | 0.000500 |
| 24 | 0.7743 | 0.2819 | 0.000500 |
| 25 | 0.7669 | 0.2702 | 0.000500 |
| - | *Early stopping triggered* | - | - |


## 3. Checkpoint Assertion

Reloaded model logits match original to within 1e-6 (Max diff: 0.00e+00).

## 4. Test Set Comparison

Both models evaluated at Stage 2 threshold = 0.11

| Model | PR-AUC | Recall | Precision | Cost (INR/1k) |
|---|---|---|---|---|
| Stage 2 (LogisticRegression) | 0.3305 | 0.5669 | 0.2294 | 5286.37 |
| Stage 3 (Neural Net) | 0.2944 | 0.9554 | 0.0855 | 10409.70 |


## 5. Recommendation

Based on the test metrics, the Stage 2 model (LogisticRegression) should be served. While the neural network provides a flexible architecture, the Stage 2 model achieves a competitive PR-AUC (0.3305 vs 0.2944) and a lower operational cost (5286.37 vs 10409.70 INR per 1,000 orders). Furthermore, tree-based or linear models (like Stage 2's) offer better interpretability via exact SHAP values, which is critical for explaining cancellation risks to the operations team.
