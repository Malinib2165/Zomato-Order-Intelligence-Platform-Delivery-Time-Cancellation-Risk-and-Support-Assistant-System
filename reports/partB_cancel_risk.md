# Part B Stage 2 - Cancellation-Risk Classifier

## 1. Framing and Imbalance

- **Training class counts:** 0 = 8942, 1 = 626 (6.54%)

- **Test class counts:** 0 = 2235, 1 = 157

- **Dummy classifier accuracy:** 93.44%

- **No-skill PR-AUC:** 0.0656

*Accuracy and ROC-AUC are poor here because predicting 'never cancelled' yields 93.5% accuracy. PR-AUC is preferred because it focuses entirely on the rare positive class.*

## 2. Leakage Audit

If we include `refund_issued` and `delivery_time_min`, the ROC-AUC jumps to **0.9979** (near perfect). These are excluded because they are only known *after* the order is completed or cancelled.

## 3. Resampling and Model Comparison

| Approach | PR-AUC | ROC-AUC | F1 | Precision | Recall |
|---|---|---|---|---|---|

| LR Default | 0.2632 ± 0.0344 | 0.7793 | 0.0951 | 0.5147 | 0.0527 |

| LR Weighted | 0.2523 ± 0.0308 | 0.7773 | 0.2517 | 0.1542 | 0.6870 |

| LR SMOTE | 0.2501 ± 0.0303 | 0.7754 | 0.2527 | 0.1549 | 0.6870 |

| RF Weighted | 0.2227 ± 0.0208 | 0.7573 | 0.1369 | 0.4018 | 0.0831 |

| XGB Weighted | 0.1842 ± 0.0248 | 0.7009 | 0.2132 | 0.2502 | 0.1870 |


**Chosen:** LR Default by CV PR-AUC.

## 4. Tree and Gini

- **Unpruned Tree:** Train PR-AUC = 1.0000, Test PR-AUC = 0.0777 (severe overfit)

- **Pruned Tree:** Train PR-AUC = 0.2157, Test PR-AUC = 0.2228

- **Root Gini manual check:** 1 - (0.0654^2 + 0.9346^2) = 0.1223. Library matches to 1e-9.

### Pruned Tree Rules
```text
|--- num__distance_km <= 1.52
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 0.02
|   |   |   |--- num__rider_load <= 0.36
|   |   |   |   |--- cat__weather_heavy_rain <= 0.50
|   |   |   |   |   |--- truncated branch of depth 17
|   |   |   |   |--- cat__weather_heavy_rain >  0.50
|   |   |   |   |   |--- truncated branch of depth 9
|   |   |   |--- num__rider_load >  0.36
|   |   |   |   |--- num__distance_km <= 1.02
|   |   |   |   |   |--- truncated branch of depth 18
|   |   |   |   |--- num__distance_km >  1.02
|   |   |   |   |   |--- truncated branch of depth 8
|   |   |--- num__order_value_inr >  0.02
|   |   |   |--- num__rider_load <= 1.07
|   |   |   |   |--- num__promo_used <= 0.44
|   |   |   |   |   |--- truncated branch of depth 17
|   |   |   |   |--- num__promo_used >  0.44
|   |   |   |   |   |--- truncated branch of depth 11
|   |   |   |--- num__rider_load >  1.07
|   |   |   |   |--- cat__weather_heavy_rain <= 0.50
|   |   |   |   |   |--- truncated branch of depth 12
|   |   |   |   |--- cat__weather_heavy_rain >  0.50
|   |   |   |   |   |--- truncated branch of depth 5
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__rider_load <= 1.78
|   |   |   |--- num__order_value_inr <= 0.05
|   |   |   |   |--- num__avg_prep_min <= -2.23
|   |   |   |   |   |--- truncated branch of depth 5
|   |   |   |   |--- num__avg_prep_min >  -2.23
|   |   |   |   |   |--- truncated branch of depth 16
|   |   |   |--- num__order_value_inr >  0.05
|   |   |   |   |--- num__rider_load <= 0.36
|   |   |   |   |   |--- truncated branch of depth 12
|   |   |   |   |--- num__rider_load >  0.36
|   |   |   |   |   |--- truncated branch of depth 9
|   |   |--- num__rider_load >  1.78
|   |   |   |--- num__rider_load <= 3.21
|   |   |   |   |--- num__prep_time_min <= -1.15
|   |   |   |   |   |--- truncated branch of depth 2
|   |   |   |   |--- num__prep_time_min >  -1.15
|   |   |   |   |   |--- truncated branch of depth 7
|   |   |   |--- num__rider_load >  3.21
|   |   |   |   |--- num__avg_prep_min <= -0.92
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- num__avg_prep_min >  -0.92
|   |   |   |   |   |--- truncated branch of depth 2
|--- num__distance_km >  1.52
|   |--- num__rider_load <= 0.36
|   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |--- num__order_value_inr <= -0.00
|   |   |   |   |--- num__price_tier <= -0.56
|   |   |   |   |   |--- truncated branch of depth 10
|   |   |   |   |--- num__price_tier >  -0.56
|   |   |   |   |   |--- truncated branch of depth 6
|   |   |   |--- num__order_value_inr >  -0.00
|   |   |   |   |--- num__distance_km <= 4.59
|   |   |   |   |   |--- truncated branch of depth 13
|   |   |   |   |--- num__distance_km >  4.59
|   |   |   |   |   |--- class: 1
|   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |--- num__rest_freq <= -1.10
|   |   |   |   |--- num__promo_used <= 0.44
|   |   |   |   |   |--- class: 1
|   |   |   |   |--- num__promo_used >  0.44
|   |   |   |   |   |--- truncated branch of depth 2
|   |   |   |--- num__rest_freq >  -1.10
|   |   |   |   |--- num__prep_time_min <= 1.39
|   |   |   |   |   |--- truncated branch of depth 7
|   |   |   |   |--- num__prep_time_min >  1.39
|   |   |   |   |   |--- class: 1
|   |--- num__rider_load >  0.36
|   |   |--- cat__weather_heavy_rain <= 0.50
|   |   |   |--- num__order_value_inr <= -0.27
|   |   |   |   |--- num__rest_freq <= 2.12
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- num__rest_freq >  2.12
|   |   |   |   |   |--- class: 1
|   |   |   |--- num__order_value_inr >  -0.27
|   |   |   |   |--- cat__cuisine_Pizza <= 0.50
|   |   |   |   |   |--- truncated branch of depth 12
|   |   |   |   |--- cat__cuisine_Pizza >  0.50
|   |   |   |   |   |--- truncated branch of depth 6
|   |   |--- cat__weather_heavy_rain >  0.50
|   |   |   |--- num__rating <= -0.66
|   |   |   |   |--- class: 0
|   |   |   |--- num__rating >  -0.66
|   |   |   |   |--- cat__cuisine_Desserts <= 0.50
|   |   |   |   |   |--- truncated branch of depth 4
|   |   |   |   |--- cat__cuisine_Desserts >  0.50
|   |   |   |   |   |--- class: 0

```

## 5. Business Cost Threshold

Sweeping 0.05 to 0.95, the minimum cost on training OOF predictions is at threshold **0.11**.

| Threshold | Cost (INR/1k) | Precision | Recall | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|

| 0.50 (default) | 7318.14 | 0.6316 | 0.0764 | 2228 | 7 | 145 | 12 |

| 0.11 (chosen) | 5286.37 | 0.2294 | 0.5669 | 1936 | 299 | 68 | 89 |

## 6. SHAP Explanations

### Global Top 5 Features
| Rank | Feature | Mean Absolute SHAP |
|---|---|---|

| 1 | num__distance_km | 0.6351 |

| 2 | num__order_value_inr | 0.6279 |

| 3 | num__rider_load | 0.5729 |

| 4 | cat__payment_mode_cod | 0.4519 |

| 5 | num__promo_used | 0.3018 |


### Local Explanations (Top 3 Features)

**Highest Risk** (Predicted Risk: 0.8332)

Base value: -3.0357

- num__distance_km: +1.5333

- num__prep_time_min: -1.0001

- cat__weather_heavy_rain: +0.8677



**Median Risk** (Predicted Risk: 0.0366)

Base value: -3.0357

- num__avg_prep_min: -1.4516

- num__prep_time_min: +0.6399

- num__distance_km: -0.5400



**Lowest Risk** (Predicted Risk: 0.0001)

Base value: -3.0357

- num__items: -2.2705

- num__order_value_inr: +1.0173

- num__promo_used: -0.8199



**Operations Manager Summary:**

For the highest-risk order, the model flags it because of the top features listed above (e.g., high distance or COD payment). For the lowest-risk order, those same features drive the risk down to near zero.
