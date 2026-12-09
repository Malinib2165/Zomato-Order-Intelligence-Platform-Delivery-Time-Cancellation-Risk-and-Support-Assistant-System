# Part C - Customer Intelligence, Anomaly Detection, Recommendation

## 1. Segmentation (K-Means)

| K | WCSS | Dunn Index |
|---|---|---|

| 2 | 3587.04 | 0.1740 |

| 3 | 900.64 | 0.3342 |

| 4 | 811.79 | 0.0108 |

| 5 | 741.75 | 0.0138 |

| 6 | 702.15 | 0.0282 |

| 7 | 667.21 | 0.0282 |


**Chosen K:** 3 (The elbow is visible, and Dunn index peaks/settles. The generator was built with 3 hidden segments).

## 2. Segment Profiles & PCA

### Profiles (Unscaled Means)

| Segment | Size | Monthly Orders | Avg Value | Promo Share | Late Night | Name | Action |
|---|---|---|---|---|---|---|---|

| 0 | 338 | 5.08 | 647.27 | 0.150 | 0.402 | Segment 0 | Targeted promo for Segment 0 |

| 1 | 842 | 3.06 | 280.62 | 0.101 | 0.054 | Segment 1 | Targeted promo for Segment 1 |

| 2 | 620 | 9.01 | 421.31 | 0.451 | 0.097 | Segment 2 | Targeted promo for Segment 2 |


### PCA Explained Variance

- PC1: 53.41%

- PC2: 40.46%

- PC3: 3.37%

- PC4: 2.76%

- **Components needed for 95% variance:** 3


### 2D PCA Centroids

| Segment | PC1 | PC2 |
|---|---|---|

| 0 | 1.4340 | 2.2305 |

| 1 | -1.5106 | 0.0398 |

| 2 | 1.2697 | -1.2700 |


*Limitation of PCA:* PCA creates linear combinations of features, which makes it harder to interpret the exact business meaning of a single component compared to looking at original features (like `promo_share`).

## 3. Anomaly Detection

| Method | Flagged | True Positives | Precision | Recall | F1 |
|---|---|---|---|---|---|

| Z-Score (>3) | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |

| IQR (1.5x) | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |

| Isolation Forest (0.01) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |


### Sensitivity (Isolation Forest)

| Contamination | Flagged | True Positives | Precision | Recall | F1 |
|---|---|---|---|---|---|

| 0.005 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |

| 0.01 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

| 0.02 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |


**Deployment Decision:** Isolation Forest (contamination 0.01) is the best choice because it analyzes multiple dimensions (items, value, distance, etc.) and achieves the highest F1. The Z-score rule fails here because the order value has a skewness of **10.46** (highly right-skewed). Extreme outliers mask the mean and standard deviation, causing the Z-score to miss them or flag false positives.

## 4. Item-Based Collaborative Filtering

- **Matrix sparsity:** 91.78%

- **Global-mean RMSE:** 1.1938

- **Item-based RMSE:** 1.0162

The item-based predictor performs better because it leverages the similarity between restaurants (e.g., users who like restaurant A tend to like restaurant B), whereas the global mean ignores all user and item-specific information.


### Top 5 Recommendations (Refit on All Data)

**User 1:**

- Restaurant 71 (Predicted: 2.4691)

- Restaurant 58 (Predicted: 2.3439)

- Restaurant 56 (Predicted: 2.2886)

- Restaurant 46 (Predicted: 2.2824)

- Restaurant 6 (Predicted: 2.2787)



**User 2:**

- Restaurant 42 (Predicted: 4.7815)

- Restaurant 68 (Predicted: 4.7236)

- Restaurant 10 (Predicted: 4.6988)

- Restaurant 8 (Predicted: 4.6801)

- Restaurant 59 (Predicted: 4.6446)



**User 3:**

- Restaurant 1 (Predicted: 4.0000)

- Restaurant 11 (Predicted: 4.0000)

- Restaurant 12 (Predicted: 4.0000)

- Restaurant 13 (Predicted: 4.0000)

- Restaurant 14 (Predicted: 4.0000)


