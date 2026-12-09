# Part B Stage 1 - Delivery-Time (ETA) Regression

**Baseline RMSE (test set):** 14.7493 minutes

**Success Criterion:** Final model must reduce test RMSE by at least 30% relative to baseline.

**Achieved:** 4.9116 minutes (66.7% reduction). Success criterion MET.

## Leakage Register

| Column | Status | Reason |
|---|---|---|

| `order_id` | Excluded | Identifier, no predictive power |

| `cancelled` | Excluded | Target of Stage 2, leaks future info |

| `refund_issued` | Excluded | Recorded after outcome, leaks future info |

| `delivery_time_min` | Excluded | Target variable |

| `prep_time_min` | Kept | Known at order time (kitchen estimate) |

| `rider_load` | Kept | Known at order time (current load) |


## Rank Check

The linear-family design matrix with an intercept has shape 33 and rank 33. Full column rank confirmed.


## Top 3 Linear Coefficients

*Note: Coefficients are in minutes. Dummies are relative to the baseline category.*


## Lasso Zeroed Features

Lasso zeroed out 16 coefficients. (Ridge cannot do this because its L2 penalty only shrinks coefficients asymptotically towards zero).


## Random Forest Importances

| Rank | Impurity-based | Permutation-based |
|---|---|---|


## Segment Analysis (Test Set)

**Overall:** RMSE = 4.9116, Mean Residual = -0.0479, Std Residual = 4.9124

## Top 3 Linear Coefficients (Lasso)

*(These represent minutes added/subtracted to the ETA compared to the baseline category)*

| Feature | Coefficient (Minutes) | Meaning |
|---|---|---|

| cat__weather_heavy_rain | 13.7122 | Changes ETA by 13.7 mins |

| num__distance_km | 11.2196 | Changes ETA by 11.2 mins |

| cat__weather_rain | 5.6110 | Changes ETA by 5.6 mins |


## Lasso Zeroed Features

Lasso zeroed out **16** coefficients. (Ridge cannot do this because its L2 penalty only shrinks coefficients asymptotically towards zero, never exactly to zero).

Features completely removed by Lasso:

- `num__items`

- `num__price_tier`

- `num__hour_sin`

- `num__hour_cos`

- `num__rest_freq`

- `cat__city_Delhi`

- `cat__city_Mumbai`

- `cat__city_Pune`

- `cat__payment_mode_cod`

- `cat__payment_mode_wallet`

- `cat__cuisine_Desserts`

- `cat__cuisine_North Indian`

- `cat__cuisine_Pizza`

- `cat__cuisine_South Indian`

- `cat__distance_bin_5-10`

- `cat__distance_bin_>10`


## Random Forest Importances

| Rank | Impurity-based | Permutation-based |
|---|---|---|

| 1 | num__distance_km (0.631) | num__distance_km (1.134) |

| 2 | num__prep_time_min (0.150) | num__prep_time_min (0.223) |

| 3 | cat__weather_heavy_rain (0.053) | cat__weather_heavy_rain (0.112) |

| 4 | num__rider_load (0.031) | num__is_peak (0.042) |

| 5 | num__dist_x_rain (0.025) | num__rider_load (0.040) |


*(They may disagree because impurity-based importance is biased towards high-cardinality features, while permutation importance measures actual predictive power on the test set.)*


## Segment Analysis (Test Set)

**Overall:** RMSE = 4.9116, Mean Residual = -0.0479, Std Residual = 4.9124


### RMSE by City

| City | RMSE |
|---|---|

| Hyderabad | 4.9256 |

| Bengaluru | 4.6135 |

| Pune | 5.4728 |

| Delhi | 4.7265 |

| Mumbai | 4.8054 |


### RMSE by Distance Band

| Band | RMSE |
|---|---|

| Short (<=3km) | 3.5837 |

| Medium (3-7km) | 4.1892 |

| Long (>7km) | 5.5803 |

| Distance Missing | 13.7916 |


**Business Translation:** A typical estimate is off by about 5 minutes. The model is highly reliable for short distances, but errors widen slightly for long distances and missing distance values, so the estimate should be presented as a range rather than a strict guarantee.

## Top 3 Linear Coefficients (Lasso)

*(These represent minutes added/subtracted to the ETA compared to the baseline category)*

| Feature | Coefficient (Minutes) | Meaning |
|---|---|---|

| cat__weather_heavy_rain | 13.7122 | Changes ETA by 13.7 mins |

| num__distance_km | 11.2196 | Changes ETA by 11.2 mins |

| cat__weather_rain | 5.6110 | Changes ETA by 5.6 mins |


## Lasso Zeroed Features

Lasso zeroed out **16** coefficients. (Ridge cannot do this because its L2 penalty only shrinks coefficients asymptotically towards zero, never exactly to zero).

Features completely removed by Lasso:

- `num__items`

- `num__price_tier`

- `num__hour_sin`

- `num__hour_cos`

- `num__rest_freq`

- `cat__city_Delhi`

- `cat__city_Mumbai`

- `cat__city_Pune`

- `cat__payment_mode_cod`

- `cat__payment_mode_wallet`

- `cat__cuisine_Desserts`

- `cat__cuisine_North Indian`

- `cat__cuisine_Pizza`

- `cat__cuisine_South Indian`

- `cat__distance_bin_5-10`

- `cat__distance_bin_>10`


## Random Forest Importances

| Rank | Impurity-based | Permutation-based |
|---|---|---|

| 1 | num__distance_km (0.631) | num__distance_km (1.134) |

| 2 | num__prep_time_min (0.150) | num__prep_time_min (0.223) |

| 3 | cat__weather_heavy_rain (0.053) | cat__weather_heavy_rain (0.112) |

| 4 | num__rider_load (0.031) | num__is_peak (0.042) |

| 5 | num__dist_x_rain (0.025) | num__rider_load (0.040) |


*(They may disagree because impurity-based importance is biased towards high-cardinality features, while permutation importance measures actual predictive power on the test set.)*


## Segment Analysis (Test Set)

**Overall:** RMSE = 4.9116, Mean Residual = -0.0479, Std Residual = 4.9124


### RMSE by City

| City | RMSE |
|---|---|

| Hyderabad | 4.9256 |

| Bengaluru | 4.6135 |

| Pune | 5.4728 |

| Delhi | 4.7265 |

| Mumbai | 4.8054 |


### RMSE by Distance Band

| Band | RMSE |
|---|---|

| Short (<=3km) | 3.5837 |

| Medium (3-7km) | 4.1892 |

| Long (>7km) | 5.5803 |

| Distance Missing | 13.7916 |


**Business Translation:** A typical estimate is off by about 5 minutes. The model is highly reliable for short distances, but errors widen slightly for long distances and missing distance values, so the estimate should be presented as a range rather than a strict guarantee.

## Top 3 Linear Coefficients (Lasso)

*(These represent minutes added/subtracted to the ETA compared to the baseline category)*

| Feature | Coefficient (Minutes) | Meaning |
|---|---|---|

| cat__weather_heavy_rain | 13.7122 | Changes ETA by 13.7 mins |

| num__distance_km | 11.2196 | Changes ETA by 11.2 mins |

| cat__weather_rain | 5.6110 | Changes ETA by 5.6 mins |


## Lasso Zeroed Features

Lasso zeroed out **16** coefficients. (Ridge cannot do this because its L2 penalty only shrinks coefficients asymptotically towards zero, never exactly to zero).

Features completely removed by Lasso:

- `num__items`

- `num__price_tier`

- `num__hour_sin`

- `num__hour_cos`

- `num__rest_freq`

- `cat__city_Delhi`

- `cat__city_Mumbai`

- `cat__city_Pune`

- `cat__payment_mode_cod`

- `cat__payment_mode_wallet`

- `cat__cuisine_Desserts`

- `cat__cuisine_North Indian`

- `cat__cuisine_Pizza`

- `cat__cuisine_South Indian`

- `cat__distance_bin_5-10`

- `cat__distance_bin_>10`


## Random Forest Importances

| Rank | Impurity-based | Permutation-based |
|---|---|---|

| 1 | num__distance_km (0.631) | num__distance_km (1.134) |

| 2 | num__prep_time_min (0.150) | num__prep_time_min (0.223) |

| 3 | cat__weather_heavy_rain (0.053) | cat__weather_heavy_rain (0.112) |

| 4 | num__rider_load (0.031) | num__is_peak (0.042) |

| 5 | num__dist_x_rain (0.025) | num__rider_load (0.040) |


*(They may disagree because impurity-based importance is biased towards high-cardinality features, while permutation importance measures actual predictive power on the test set.)*


## Segment Analysis (Test Set)

**Overall:** RMSE = 4.9116, Mean Residual = -0.0479, Std Residual = 4.9124


### RMSE by City

| City | RMSE |
|---|---|

| Hyderabad | 4.9256 |

| Bengaluru | 4.6135 |

| Pune | 5.4728 |

| Delhi | 4.7265 |

| Mumbai | 4.8054 |


### RMSE by Distance Band

| Band | RMSE |
|---|---|

| Short (<=3km) | 3.5837 |

| Medium (3-7km) | 4.1892 |

| Long (>7km) | 5.5803 |

| Distance Missing | 13.7916 |


**Business Translation:** A typical estimate is off by about 5 minutes. The model is highly reliable for short distances, but errors widen slightly for long distances and missing distance values, so the estimate should be presented as a range rather than a strict guarantee.
