# Part E - Serving, MLOps, Monitoring, and Responsible AI

## 1. Release Gates

**Data Quality Gate:** PASS []

## 2. Monitoring (200 simulated requests)

| Metric | Value |
|---|---|

| total_predictions | 200.0000 |

| total_errors | 0.0000 |

| cancel_flag_share_last_100 | 0.0000 |

| latency_p50 | 17.9986 |

| latency_p95 | 21.9977 |

| latency_p99 | 25.0067 |


## 3. Drift Detection (Train vs Test)

| Feature | KS p-value | PSI | Bins | Status |
|---|---|---|---|---|

| items | 0.9996196957539176 | 0.0007 | 6 | No drift |

| order_value_inr | 0.8861135851211139 | 0.0017 | 10 | No drift |

| distance_km | 0.8565964479164787 | 0.0033 | 10 | No drift |

| prep_time_min | 0.8565964479164787 | 0.0038 | 10 | No drift |

| rider_load | 0.9999998340067433 | 0.0011 | 5 | No drift |

| promo_used | 0.9996196957539176 | 0.0000 | 1 | No drift |

| weather | - | 0.0006 | 3 | No drift |


## 4. Drift Detection (Train vs Shifted Test)

| Feature | KS p-value | PSI | Bins | Status |
|---|---|---|---|---|

| items | 0.9996196957539176 | 0.0007 | 6 | No drift |

| order_value_inr | 0.8861135851211139 | 0.0017 | 10 | No drift |

| distance_km | 3.276e-321 | 4.9227 | 10 | Significant drift |

| prep_time_min | 0.8565964479164787 | 0.0038 | 10 | No drift |

| rider_load | 0.9999998340067433 | 0.0011 | 5 | No drift |

| promo_used | 0.9996196957539176 | 0.0000 | 1 | No drift |

| weather | - | 0.2324 | 3 | Significant drift |


**Retraining Rule:** If more than 3 features show 'Significant drift' (PSI > 0.2), or if the distance_km PSI exceeds 0.2, schedule an immediate retraining pipeline. Otherwise, monitor PSI weekly.
