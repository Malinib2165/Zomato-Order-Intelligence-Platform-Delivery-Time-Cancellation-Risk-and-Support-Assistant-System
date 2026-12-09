# Part A - Data foundation and statistical audit

Every number below is produced by `scripts/partA_clean_and_audit.py` when it is run from the repository root with `PYTHONPATH=. python scripts/partA_clean_and_audit.py`. The same run re-creates `data/train.csv`, `data/test.csv`, `data/train_imputed.csv`, `data/test_imputed.csv`.

## 1. Cleaning-step log

Row count and missing-cell count (across `distance_km`, `prep_time_min`, `rider_load`, `weather`) after each cleaning step. The rise at step 2 comes from the text `NA` in `weather` becoming a true missing value; the small drop at step 4 is from removing impossible rows that also had a missing cell.

| Step | Rows | Missing cells |
|---|---|---|
| 0. raw (as loaded) | 12400 | 1245 |
| 1. remove exact duplicates | 12000 | 1200 |
| 2. standardise strings | 12000 | 1440 |
| 3. correct types | 12000 | 1440 |
| 4. remove impossible values | 11960 | 1437 |

## 2. Outlier flag (`order_value_inr`)

IQR fences computed on the **training set only**, applied to both sets: Q1 = 404.00, Q3 = 1066.00, IQR = 662.00, lower fence = -589.00, upper fence = 2059.00.

- Training rows flagged `is_value_outlier == 1`: **124**
- Test rows flagged: **30**
- Flagged rows are kept (Part C requires the extreme baskets).

## 3. Imputation

Medians learned on the training set only: `distance_km` = 3.560, `prep_time_min` = 18.200, `rider_load` = 2.000. `weather` mode = `clear`. Zero missing cells after imputation in both splits (asserted).

## 4. Merge with restaurants and customers

Left merges with `indicator="_merge_restaurant"` and `indicator="_merge_customer"`; **zero** unmatched rows on either side. `customers.city` is dropped before the second merge so no duplicate `city` column is created.

## 5. Groupby tables (imputed training set)

### 5a. Mean delivery time, order count, cancel rate by (city, weather)

| city | weather | mean_delivery_min | n_orders | cancel_rate |
|---|---|---|---|---|
| Bengaluru | clear | 51.683 | 1332 | 0.0593 |
| Bengaluru | heavy_rain | 65.616 | 140 | 0.1643 |
| Bengaluru | rain | 57.988 | 420 | 0.0524 |
| Delhi | clear | 51.388 | 1304 | 0.0521 |
| Delhi | heavy_rain | 64.714 | 149 | 0.1342 |
| Delhi | rain | 57.213 | 409 | 0.0465 |
| Hyderabad | clear | 51.418 | 1249 | 0.0568 |
| Hyderabad | heavy_rain | 65.839 | 119 | 0.1176 |
| Hyderabad | rain | 56.650 | 365 | 0.0630 |
| Mumbai | clear | 51.495 | 1502 | 0.0732 |
| Mumbai | heavy_rain | 64.611 | 186 | 0.1344 |
| Mumbai | rain | 58.150 | 431 | 0.0742 |
| Pune | clear | 51.621 | 1372 | 0.0510 |
| Pune | heavy_rain | 67.694 | 162 | 0.1605 |
| Pune | rain | 57.215 | 428 | 0.0561 |

### 5b. Percentage of orders with delivery > 60 minutes, by city

| city | pct_over_60 |
|---|---|
| Bengaluru | 30.2854 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Mumbai | 30.1085 |
| Pune | 30.0204 |

## 6. NumPy exercise (task 6) - cross-check vs pandas

Computed with Boolean masks and axis operations on NumPy arrays. Max absolute difference vs the pandas tables above: **1.42e-14** (< 1e-6, asserted).

Per-city percentage recomputed with NumPy:

| city | pct_over_60 (numpy) |
|---|---|
| Bengaluru | 30.2854 |
| Mumbai | 30.1085 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Pune | 30.0204 |

5x3 matrix of mean delivery time by (city, weather), NumPy:

| city | clear | rain | heavy_rain |
|---|---|---|---|
| Bengaluru | 51.683 | 57.988 | 65.616 |
| Mumbai | 51.495 | 58.150 | 64.611 |
| Delhi | 51.388 | 57.213 | 64.714 |
| Hyderabad | 51.418 | 56.650 | 65.839 |
| Pune | 51.621 | 57.215 | 67.694 |

## 7. Exploratory analysis (training set)

### 7a. Skewness before and after log1p

| Variable | Skewness (raw) | Skewness (log1p) |
|---|---|---|
| delivery_time_min | 0.7171 | -0.0730 |
| order_value_inr | 10.5761 | 0.6739 |

### 7b. Top 3 features correlated with delivery_time_min

| Feature | Correlation with delivery_time_min |
|---|---|
| distance_km | 0.7820 |
| prep_time_min | 0.3703 |
| avg_prep_min | 0.3310 |

### 7c. Data-quality table

| Dimension | Concrete defect | Affected rows (raw file) | Cleaning step |
|---|---|---|---|
| accuracy | exact duplicate rows | 400 | cleaning step 1 |
| accuracy | items == 0 | 25 | cleaning step 4 |
| accuracy | negative distance_km | 15 | cleaning step 4 |
| completeness | missing cells in distance_km / prep_time_min / rider_load | 1245 | imputation (Part A task 4) |
| completeness | text 'NA' in weather | 246 | cleaning step 2 |
| consistency | two date formats (9916 year-first, 2484 day-first) | 12400 | cleaning step 3 |
| consistency | city variants (case / stray spaces / 'Bangalore' spelling) | 1481 | cleaning step 2 |
| consistency | order_value_inr stored as text ('INR 1,240') | 1254 | cleaning step 3 |
| timeliness | timestamps outside [2026-01-01, 2026-04-30] | 0 | none found - assertion in task 3 confirms 0 rows |

## 8. Hypothesis tests (imputed training set, alpha = 0.05)

### H1 - delivery_time_min, clear vs rain

Shapiro-Wilk on 500-row samples: clear p = 2.175e-09, rain p = 9.232e-06. At least one sample is not normal, so the correct test is **Mann-Whitney U**.

| H0 | H1 | Test | Statistic | p-value | Decision (alpha = 0.05) |
|---|---|---|---|---|---|
| mean delivery (clear) = mean delivery (rain) | mean delivery (clear) != mean delivery (rain) | Mann-Whitney U | 89128.5000 | 3.996e-15 | reject H0 |

### H2 - delivery_time_min across five cities

Per-city Shapiro p-values: Bengaluru 4.114e-09, Mumbai 2.112e-07, Delhi 4.151e-08, Hyderabad 1.174e-05, Pune 2.122e-10. So the correct test is **Kruskal-Wallis**.

| H0 | H1 | Test | Statistic | p-value | Decision (alpha = 0.05) |
|---|---|---|---|---|---|
| all five city means are equal | at least one city mean differs | Kruskal-Wallis | 2.9936 | 0.5589 | fail to reject H0 |

### H3 - independence of payment_mode and cancelled

Observed frequencies:

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

Expected frequencies (under H0 of independence):

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1810.27 | 126.73 |
| cod | 1701.86 | 119.14 |
| upi | 4577.54 | 320.46 |
| wallet | 852.33 | 59.67 |

| H0 | H1 | Test | Statistic | dof | p-value | Decision (alpha = 0.05) |
|---|---|---|---|---|---|---|
| payment_mode and cancelled are independent | payment_mode and cancelled are associated | chi-square test of independence | 182.2249 | 3 | 2.917e-39 | reject H0 |

**Why this does not prove causation:** an association between payment mode and cancellation may be explained by an unobserved confounder (for example, cash-on-delivery orders may come from less price-sensitive customers who cancel more freely); the chi-square test only detects that the two variables move together, not that one causes the other.

### H4 - 95% confidence interval of mean delivery_time_min

n = 9568, mean = 53.917 min, sd = 14.557 min, 95% CI = [53.625, 54.208] minutes.

**Correct interpretation:** if we repeated this sampling process many times, about 95% of the intervals we built this way would contain the true population mean delivery time. It is **not** a statement that any one interval has a 95% chance of containing the true mean.

### Type I / Type II errors for H1

- **Type I error** here means concluding that clear-weather and rain-weather orders have different mean delivery times when, in truth, they do not (we would be spending resources optimising for a difference that is not real).
- **Type II error** here means concluding the two means are the same when they are, in truth, different (we would miss a real operational problem with rainy-weather deliveries).
