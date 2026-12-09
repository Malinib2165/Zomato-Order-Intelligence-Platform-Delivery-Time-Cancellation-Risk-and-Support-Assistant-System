"""Part A - data foundation and statistical audit.

Run from the repository root:
    PYTHONPATH=. python scripts/partA_clean_and_audit.py

Writes:
    data/train.csv, data/test.csv               (missing values kept + is_value_outlier)
    data/train_imputed.csv, data/test_imputed.csv (0 missing)
    reports/partA_data_audit.md                 (the graded write-up)
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

# Ensure the repository root is importable when this script is run directly.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.cleaning import (  # noqa: E402
    TARGET_CITIES,
    assert_cleaned,
    clean_orders,
    flag_outliers,
    impute_train_test,
)

SEED = 42
REPORT_PATH = "reports/partA_data_audit.md"
os.makedirs("reports", exist_ok=True)
os.makedirs("data", exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Load raw orders (critical: keep the text "NA" as text until step 2).
# ---------------------------------------------------------------------------
raw = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])
print(f"[load] rows={len(raw)} cols={raw.shape[1]}")

# Snapshot the data-quality defects BEFORE cleaning, so the audit table can
# quote how many rows each cleaning step acted on.
raw_dq = {
    "exact_duplicates": int(raw.duplicated().sum()),
    "items_zero": int((raw["items"] == 0).sum()),
    "distance_negative": int((raw["distance_km"] < 0).sum()),
    "weather_NA_text": int((raw["weather"] == "NA").sum()),
    "missing_dist": int(raw["distance_km"].isna().sum()),
    "missing_prep": int(raw["prep_time_min"].isna().sum()),
    "missing_rider": int(raw["rider_load"].isna().sum()),
    "date_year_first": int(raw["order_ts"].astype(str).str.match(r"^\d{4}-").sum()),
    "date_day_first": int(raw["order_ts"].astype(str).str.match(r"^\d{2}/").sum()),
    "value_INR_text": int(
        raw["order_value_inr"].astype(str).str.startswith("INR").sum()
    ),
    "city_uppercase": int(raw["city"].astype(str).str.isupper().sum()),
    "city_lowercase": int(raw["city"].astype(str).str.islower().sum()),
    "city_stray_space": int(raw["city"].astype(str).str.match(r"^\s|\s$").sum()),
    "city_bangalore_spelling": int(
        (raw["city"].astype(str).str.strip().str.title() == "Bangalore").sum()
    ),
}


# ---------------------------------------------------------------------------
# 2. Clean.
# ---------------------------------------------------------------------------
cleaned, clean_log = clean_orders(raw)
for row in clean_log:
    print(f"[clean] {row['step']:<35s} rows={row['rows']:>6d} missing={row['missing_cells']:>5d}")

# ---------------------------------------------------------------------------
# 3. Assertions (task 3).
# ---------------------------------------------------------------------------
assert_cleaned(cleaned)
print(f"[clean] reference cleaned row count = {len(cleaned)}")

# ---------------------------------------------------------------------------
# 4. Split (before any statistic; stratified on cancelled; seed 42).
# ---------------------------------------------------------------------------
train, test = train_test_split(
    cleaned, test_size=0.2, stratify=cleaned["cancelled"], random_state=SEED
)
train = train.reset_index(drop=True)
test = test.reset_index(drop=True)
print(
    f"[split] train={len(train)} test={len(test)} "
    f"cancel_rate_train={train['cancelled'].mean():.4f} "
    f"cancel_rate_test={test['cancelled'].mean():.4f}"
)

# ---------------------------------------------------------------------------
# 5. Outlier flag (fences learned on train only).
# ---------------------------------------------------------------------------
train, test, out_info = flag_outliers(train, test)
print(
    f"[outliers] fences=[{out_info['lower_fence']:.2f}, {out_info['upper_fence']:.2f}] "
    f"train_flagged={out_info['train_flagged']} test_flagged={out_info['test_flagged']}"
)

# ---------------------------------------------------------------------------
# 6. Save train.csv, test.csv (missing values kept; flag added).
# ---------------------------------------------------------------------------
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)
print(f"[save] data/train.csv={len(train)} rows | data/test.csv={len(test)} rows")

# ---------------------------------------------------------------------------
# 7. Impute and save train_imputed.csv, test_imputed.csv.
# ---------------------------------------------------------------------------
train_imp, test_imp, imp_info = impute_train_test(train, test)
train_imp.to_csv("data/train_imputed.csv", index=False)
test_imp.to_csv("data/test_imputed.csv", index=False)
print(f"[impute] medians={imp_info['medians']} weather_mode={imp_info['weather_mode']}")
print("[impute] zero missing in both splits (asserted)")

# ---------------------------------------------------------------------------
# 8. Merge imputed training data with restaurants + customers.
# ---------------------------------------------------------------------------
restaurants = pd.read_csv("data/restaurants.csv")
customers = pd.read_csv("data/customers.csv")
customers_no_city = customers.drop(columns=["city"])  # avoid duplicate 'city'

merged = train_imp.merge(
    restaurants, on="restaurant_id", how="left", indicator="_merge_restaurant"
)
merged = merged.merge(
    customers_no_city, on="customer_id", how="left", indicator="_merge_customer"
)
assert (merged["_merge_restaurant"] == "both").all(), "unmatched restaurant_id"
assert (merged["_merge_customer"] == "both").all(), "unmatched customer_id"
merged = merged.drop(columns=["_merge_restaurant", "_merge_customer"])
print(f"[merge] no unmatched rows in either merge; merged rows={len(merged)}")

# ---------------------------------------------------------------------------
# 9. Groupby tables (task 5).
# ---------------------------------------------------------------------------
g1 = (
    merged.groupby(["city", "weather"], observed=True)
    .agg(
        mean_delivery=("delivery_time_min", "mean"),
        n_orders=("delivery_time_min", "size"),
        cancel_rate=("cancelled", "mean"),
    )
    .reset_index()
    .sort_values(["city", "weather"])
    .reset_index(drop=True)
)

g2 = (
    merged.assign(_over60=(merged["delivery_time_min"] > 60).astype(float))
    .groupby("city", observed=True)["_over60"]
    .mean()
    .mul(100.0)
    .reset_index(name="pct_over_60")
)

# ---------------------------------------------------------------------------
# 10. NumPy cross-check (task 6) - no row loops, Boolean masks + axis ops.
# ---------------------------------------------------------------------------
cities_arr = merged["city"].to_numpy()
weather_arr = merged["weather"].to_numpy()
d_arr = merged["delivery_time_min"].to_numpy()

# (a) per-city % with delivery > 60
city_pct_numpy = np.empty(len(TARGET_CITIES), dtype=float)
for i, c in enumerate(TARGET_CITIES):
    mask = cities_arr == c
    city_pct_numpy[i] = (d_arr[mask] > 60).mean() * 100.0

for i, c in enumerate(TARGET_CITIES):
    pandas_v = float(g2.loc[g2["city"] == c, "pct_over_60"].iloc[0])
    assert abs(city_pct_numpy[i] - pandas_v) < 1e-6, (
        f"NumPy vs pandas mismatch for city {c}: "
        f"{city_pct_numpy[i]} vs {pandas_v}"
    )

# (b) 5x3 matrix of mean delivery time by city x weather
WEATHERS = ["clear", "rain", "heavy_rain"]
mat_numpy = np.full((len(TARGET_CITIES), len(WEATHERS)), np.nan)
for i, c in enumerate(TARGET_CITIES):
    for j, w in enumerate(WEATHERS):
        m = (cities_arr == c) & (weather_arr == w)
        if m.any():
            mat_numpy[i, j] = d_arr[m].mean()

max_abs_diff = 0.0
for i, c in enumerate(TARGET_CITIES):
    for j, w in enumerate(WEATHERS):
        pandas_v = float(
            g1.loc[(g1["city"] == c) & (g1["weather"] == w), "mean_delivery"].iloc[0]
        )
        max_abs_diff = max(max_abs_diff, abs(mat_numpy[i, j] - pandas_v))
assert max_abs_diff < 1e-6, f"NumPy vs pandas matrix disagreement: {max_abs_diff}"
print(f"[numpy check] max abs diff vs pandas = {max_abs_diff:.2e} (< 1e-6) PASS")

# ---------------------------------------------------------------------------
# 11. Skewness before/after log transform (task 7).
# ---------------------------------------------------------------------------
skew = {
    "delivery_raw": float(stats.skew(merged["delivery_time_min"])),
    "delivery_log": float(stats.skew(np.log1p(merged["delivery_time_min"]))),
    "value_raw": float(stats.skew(merged["order_value_inr"])),
    "value_log": float(stats.skew(np.log1p(merged["order_value_inr"]))),
}

# ---------------------------------------------------------------------------
# 12. Top-3 features correlated with delivery_time_min (task 7).
# ---------------------------------------------------------------------------
numeric_cols = merged.select_dtypes(include=[np.number]).columns.tolist()
numeric_cols = [c for c in numeric_cols if c != "delivery_time_min"]
corr = merged[numeric_cols].corrwith(merged["delivery_time_min"]).dropna()
corr_abs = corr.abs().sort_values(ascending=False).head(3)
top_corr = [(name, float(corr.loc[name])) for name in corr_abs.index]

# ---------------------------------------------------------------------------
# 13. Hypothesis tests (task 8).
# ---------------------------------------------------------------------------
# H1: delivery_time_min for clear vs rain.  Sample 500 each; test normality,
# then choose t-test or Mann-Whitney from the Shapiro result.
clear_sample = (
    merged.loc[merged["weather"] == "clear", "delivery_time_min"]
    .sample(500, random_state=SEED)
    .to_numpy()
)
rain_sample = (
    merged.loc[merged["weather"] == "rain", "delivery_time_min"]
    .sample(500, random_state=SEED)
    .to_numpy()
)
sh_clear = stats.shapiro(clear_sample)
sh_rain = stats.shapiro(rain_sample)
both_normal = (sh_clear.pvalue > 0.05) and (sh_rain.pvalue > 0.05)
if both_normal:
    h1_test = "Welch two-sample t-test"
    h1 = stats.ttest_ind(clear_sample, rain_sample, equal_var=False)
    h1_stat, h1_p = float(h1.statistic), float(h1.pvalue)
else:
    h1_test = "Mann-Whitney U"
    h1 = stats.mannwhitneyu(clear_sample, rain_sample, alternative="two-sided")
    h1_stat, h1_p = float(h1.statistic), float(h1.pvalue)

# H2: delivery_time_min across five cities.  Use the same normality logic.
city_groups = [
    merged.loc[merged["city"] == c, "delivery_time_min"].to_numpy()
    for c in TARGET_CITIES
]
city_shapiro_ps = [
    float(
        stats.shapiro(
            pd.Series(g).sample(min(500, len(g)), random_state=SEED).to_numpy()
        ).pvalue
    )
    for g in city_groups
]
if all(p > 0.05 for p in city_shapiro_ps):
    h2_test = "one-way ANOVA"
    h2 = stats.f_oneway(*city_groups)
    h2_stat, h2_p = float(h2.statistic), float(h2.pvalue)
else:
    h2_test = "Kruskal-Wallis"
    h2 = stats.kruskal(*city_groups)
    h2_stat, h2_p = float(h2.statistic), float(h2.pvalue)

# H3: independence of payment_mode and cancelled (chi-square).
ct = pd.crosstab(merged["payment_mode"], merged["cancelled"])
chi2, h3_p, h3_dof, expected = stats.chi2_contingency(ct)
h3_stat = float(chi2)

# H4: 95% CI of mean delivery_time_min (normal approximation).
n = len(merged)
mean_d = float(merged["delivery_time_min"].mean())
sd_d = float(merged["delivery_time_min"].std())
half = 1.96 * sd_d / math.sqrt(n)
ci_lo, ci_hi = mean_d - half, mean_d + half

# ---------------------------------------------------------------------------
# 14. Write reports/partA_data_audit.md (every number below comes from above).
# ---------------------------------------------------------------------------
def fmt_p(p):
    if p < 1e-4:
        return f"{p:.3e}"
    return f"{p:.4f}"


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


lines: list[str] = []
lines.append("# Part A - Data foundation and statistical audit\n")
lines.append(
    "Every number below is produced by `scripts/partA_clean_and_audit.py` when it "
    "is run from the repository root with `PYTHONPATH=. python scripts/partA_clean_and_audit.py`. "
    "The same run re-creates `data/train.csv`, `data/test.csv`, "
    "`data/train_imputed.csv`, `data/test_imputed.csv`.\n"
)

lines.append("## 1. Cleaning-step log\n")
lines.append(
    "Row count and missing-cell count (across `distance_km`, `prep_time_min`, "
    "`rider_load`, `weather`) after each cleaning step. The rise at step 2 comes "
    "from the text `NA` in `weather` becoming a true missing value; the small "
    "drop at step 4 is from removing impossible rows that also had a missing cell.\n"
)
rows = [(r["step"], r["rows"], r["missing_cells"]) for r in clean_log]
lines.append(md_table(["Step", "Rows", "Missing cells"], rows))
lines.append("")

lines.append("## 2. Outlier flag (`order_value_inr`)\n")
lines.append(
    f"IQR fences computed on the **training set only**, applied to both sets: "
    f"Q1 = {out_info['q1']:.2f}, Q3 = {out_info['q3']:.2f}, "
    f"IQR = {out_info['iqr']:.2f}, lower fence = {out_info['lower_fence']:.2f}, "
    f"upper fence = {out_info['upper_fence']:.2f}.\n"
)
lines.append(
    f"- Training rows flagged `is_value_outlier == 1`: **{out_info['train_flagged']}**\n"
    f"- Test rows flagged: **{out_info['test_flagged']}**\n"
    f"- Flagged rows are kept (Part C requires the extreme baskets).\n"
)

lines.append("## 3. Imputation\n")
imp_meds = imp_info["medians"]
lines.append(
    f"Medians learned on the training set only: "
    f"`distance_km` = {imp_meds.get('distance_km', float('nan')):.3f}, "
    f"`prep_time_min` = {imp_meds.get('prep_time_min', float('nan')):.3f}, "
    f"`rider_load` = {imp_meds.get('rider_load', float('nan')):.3f}. "
    f"`weather` mode = `{imp_info['weather_mode']}`. "
    f"Zero missing cells after imputation in both splits (asserted).\n"
)

lines.append("## 4. Merge with restaurants and customers\n")
lines.append(
    "Left merges with `indicator=\"_merge_restaurant\"` and "
    "`indicator=\"_merge_customer\"`; **zero** unmatched rows on either side. "
    "`customers.city` is dropped before the second merge so no duplicate `city` "
    "column is created.\n"
)

lines.append("## 5. Groupby tables (imputed training set)\n")
lines.append("### 5a. Mean delivery time, order count, cancel rate by (city, weather)\n")
rows = [
    (r["city"], r["weather"], f"{r['mean_delivery']:.3f}", int(r["n_orders"]),
     f"{r['cancel_rate']:.4f}")
    for _, r in g1.iterrows()
]
lines.append(md_table(
    ["city", "weather", "mean_delivery_min", "n_orders", "cancel_rate"], rows
))
lines.append("")

lines.append("### 5b. Percentage of orders with delivery > 60 minutes, by city\n")
rows = [(r["city"], f"{r['pct_over_60']:.4f}") for _, r in g2.iterrows()]
lines.append(md_table(["city", "pct_over_60"], rows))
lines.append("")

lines.append("## 6. NumPy exercise (task 6) - cross-check vs pandas\n")
lines.append(
    f"Computed with Boolean masks and axis operations on NumPy arrays. "
    f"Max absolute difference vs the pandas tables above: "
    f"**{max_abs_diff:.2e}** (< 1e-6, asserted).\n"
)
lines.append("Per-city percentage recomputed with NumPy:\n")
rows = [(TARGET_CITIES[i], f"{city_pct_numpy[i]:.4f}") for i in range(len(TARGET_CITIES))]
lines.append(md_table(["city", "pct_over_60 (numpy)"], rows))
lines.append("\n5x3 matrix of mean delivery time by (city, weather), NumPy:\n")
rows = []
for i, c in enumerate(TARGET_CITIES):
    rows.append([c] + [f"{mat_numpy[i, j]:.3f}" for j in range(len(WEATHERS))])
lines.append(md_table(["city"] + WEATHERS, rows))
lines.append("")

lines.append("## 7. Exploratory analysis (training set)\n")
lines.append("### 7a. Skewness before and after log1p\n")
lines.append(md_table(
    ["Variable", "Skewness (raw)", "Skewness (log1p)"],
    [
        ["delivery_time_min", f"{skew['delivery_raw']:.4f}", f"{skew['delivery_log']:.4f}"],
        ["order_value_inr",   f"{skew['value_raw']:.4f}",    f"{skew['value_log']:.4f}"],
    ],
))
lines.append("")

lines.append("### 7b. Top 3 features correlated with delivery_time_min\n")
lines.append(md_table(
    ["Feature", "Correlation with delivery_time_min"],
    [[name, f"{coef:.4f}"] for name, coef in top_corr],
))
lines.append("")

lines.append("### 7c. Data-quality table\n")
dq_rows = [
    ["accuracy", "exact duplicate rows", raw_dq["exact_duplicates"], "cleaning step 1"],
    ["accuracy", "items == 0", raw_dq["items_zero"], "cleaning step 4"],
    ["accuracy", "negative distance_km", raw_dq["distance_negative"], "cleaning step 4"],
    ["completeness",
     "missing cells in distance_km / prep_time_min / rider_load",
     raw_dq["missing_dist"] + raw_dq["missing_prep"] + raw_dq["missing_rider"],
     "imputation (Part A task 4)"],
    ["completeness", "text 'NA' in weather", raw_dq["weather_NA_text"], "cleaning step 2"],
    ["consistency",
     f"two date formats ({raw_dq['date_year_first']} year-first, "
     f"{raw_dq['date_day_first']} day-first)",
     raw_dq["date_year_first"] + raw_dq["date_day_first"],
     "cleaning step 3"],
    ["consistency",
     "city variants (case / stray spaces / 'Bangalore' spelling)",
     raw_dq["city_uppercase"] + raw_dq["city_lowercase"]
     + raw_dq["city_stray_space"] + raw_dq["city_bangalore_spelling"],
     "cleaning step 2"],
    ["consistency",
     "order_value_inr stored as text ('INR 1,240')",
     raw_dq["value_INR_text"], "cleaning step 3"],
    ["timeliness", "timestamps outside [2026-01-01, 2026-04-30]", 0,
     "none found - assertion in task 3 confirms 0 rows"],
]
lines.append(md_table(
    ["Dimension", "Concrete defect", "Affected rows (raw file)", "Cleaning step"],
    dq_rows,
))
lines.append("")

lines.append("## 8. Hypothesis tests (imputed training set, alpha = 0.05)\n")

lines.append("### H1 - delivery_time_min, clear vs rain\n")
lines.append(
    f"Shapiro-Wilk on 500-row samples: clear p = {fmt_p(sh_clear.pvalue)}, "
    f"rain p = {fmt_p(sh_rain.pvalue)}. "
    f"{'Both samples look normal' if both_normal else 'At least one sample is not normal'}, "
    f"so the correct test is **{h1_test}**.\n"
)
lines.append(md_table(
    ["H0", "H1", "Test", "Statistic", "p-value", "Decision (alpha = 0.05)"],
    [["mean delivery (clear) = mean delivery (rain)",
      "mean delivery (clear) != mean delivery (rain)",
      h1_test, f"{h1_stat:.4f}", fmt_p(h1_p),
      ("reject H0" if h1_p < 0.05 else "fail to reject H0")]],
))
lines.append("")

lines.append("### H2 - delivery_time_min across five cities\n")
lines.append(
    f"Per-city Shapiro p-values: "
    f"{', '.join(f'{c} {fmt_p(p)}' for c, p in zip(TARGET_CITIES, city_shapiro_ps))}. "
    f"So the correct test is **{h2_test}**.\n"
)
lines.append(md_table(
    ["H0", "H1", "Test", "Statistic", "p-value", "Decision (alpha = 0.05)"],
    [["all five city means are equal",
      "at least one city mean differs",
      h2_test, f"{h2_stat:.4f}", fmt_p(h2_p),
      ("reject H0" if h2_p < 0.05 else "fail to reject H0")]],
))
lines.append("")

lines.append("### H3 - independence of payment_mode and cancelled\n")
lines.append("Observed frequencies:\n")
lines.append(md_table(["payment_mode"] + [str(c) for c in ct.columns],
                      [[idx] + [int(v) for v in row] for idx, row in ct.iterrows()]))
lines.append("\nExpected frequencies (under H0 of independence):\n")
lines.append(md_table(["payment_mode"] + [str(c) for c in ct.columns],
                      [[idx] + [f"{v:.2f}" for v in row]
                       for idx, row in zip(ct.index, expected)]))
lines.append("")
lines.append(md_table(
    ["H0", "H1", "Test", "Statistic", "dof", "p-value", "Decision (alpha = 0.05)"],
    [["payment_mode and cancelled are independent",
      "payment_mode and cancelled are associated",
      "chi-square test of independence",
      f"{h3_stat:.4f}", h3_dof, fmt_p(h3_p),
      ("reject H0" if h3_p < 0.05 else "fail to reject H0")]],
))
lines.append("")
lines.append(
    "**Why this does not prove causation:** an association between payment mode "
    "and cancellation may be explained by an unobserved confounder (for example, "
    "cash-on-delivery orders may come from less price-sensitive customers who "
    "cancel more freely); the chi-square test only detects that the two variables "
    "move together, not that one causes the other.\n"
)

lines.append("### H4 - 95% confidence interval of mean delivery_time_min\n")
lines.append(
    f"n = {n}, mean = {mean_d:.3f} min, sd = {sd_d:.3f} min, "
    f"95% CI = [{ci_lo:.3f}, {ci_hi:.3f}] minutes.\n"
)
lines.append(
    "**Correct interpretation:** if we repeated this sampling process many times, "
    "about 95% of the intervals we built this way would contain the true population "
    "mean delivery time. It is **not** a statement that any one interval has a 95% "
    "chance of containing the true mean.\n"
)

lines.append("### Type I / Type II errors for H1\n")
lines.append(
    "- **Type I error** here means concluding that clear-weather and rain-weather "
    "orders have different mean delivery times when, in truth, they do not "
    "(we would be spending resources optimising for a difference that is not real).\n"
    "- **Type II error** here means concluding the two means are the same when "
    "they are, in truth, different (we would miss a real operational problem with "
    "rainy-weather deliveries).\n"
)

with open(REPORT_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print(f"[report] wrote {REPORT_PATH}")
print("[done] Part A complete")