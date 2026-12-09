import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.inspection import permutation_importance
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.features import build_features

SEED = 42
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
freq_counts = train["restaurant_id"].value_counts().to_dict()

X_train = train.drop(columns=["delivery_time_min", "cancelled", "refund_issued", "is_value_outlier"])
y_train = train["delivery_time_min"]
X_test = test.drop(columns=["delivery_time_min", "cancelled", "refund_issued", "is_value_outlier"])
y_test = test["delivery_time_min"]

pipe = joblib.load("models/eta_pipeline.joblib")
test_pred = pipe.predict(X_test)

md = []
md.append("\n## Top 3 Linear Coefficients (Lasso)\n")
md.append("*(These represent minutes added/subtracted to the ETA compared to the baseline category)*\n")
md.append("| Feature | Coefficient (Minutes) | Meaning |\n|---|---|---|\n")
feat_names = pipe.named_steps["preprocessor"].get_feature_names_out()
coefs = pipe.named_steps["model"].coef_
top3_idx = np.argsort(np.abs(coefs))[-3:][::-1]
for idx in top3_idx:
    md.append(f"| {feat_names[idx]} | {coefs[idx]:.4f} | Changes ETA by {coefs[idx]:.1f} mins |\n")

md.append("\n## Lasso Zeroed Features\n")
zeroed = np.array(feat_names)[coefs == 0]
md.append(f"Lasso zeroed out **{len(zeroed)}** coefficients. (Ridge cannot do this because its L2 penalty only shrinks coefficients asymptotically towards zero, never exactly to zero).\n")
md.append("Features completely removed by Lasso:\n")
for z in zeroed:
    md.append(f"- `{z}`\n")

md.append("\n## Random Forest Importances\n")
md.append("| Rank | Impurity-based | Permutation-based |\n|---|---|---|\n")
# Train a quick RF just to extract importances
X_tr_feat = build_features(X_train, freq_counts)
X_te_feat = build_features(X_test, freq_counts)
prep = pipe.named_steps["preprocessor"]
X_tr_prep = prep.transform(X_tr_feat)
X_te_prep = prep.transform(X_te_feat)

rf = RandomForestRegressor(n_estimators=50, max_depth=15, random_state=SEED, n_jobs=-1)
rf.fit(X_tr_prep, y_train)
imp_impurity = rf.feature_importances_
perm = permutation_importance(rf, X_te_prep, y_test, n_repeats=5, random_state=SEED, n_jobs=-1)
imp_perm = perm.importances_mean

top_imp = np.argsort(imp_impurity)[-5:][::-1]
top_perm = np.argsort(imp_perm)[-5:][::-1]
for i in range(5):
    md.append(f"| {i+1} | {feat_names[top_imp[i]]} ({imp_impurity[top_imp[i]]:.3f}) | {feat_names[top_perm[i]]} ({imp_perm[top_perm[i]]:.3f}) |\n")
md.append("\n*(They may disagree because impurity-based importance is biased towards high-cardinality features, while permutation importance measures actual predictive power on the test set.)*\n")

md.append("\n## Segment Analysis (Test Set)\n")
residuals = y_test - test_pred
md.append(f"**Overall:** RMSE = {np.sqrt(mean_squared_error(y_test, test_pred)):.4f}, Mean Residual = {residuals.mean():.4f}, Std Residual = {residuals.std():.4f}\n")

md.append("\n### RMSE by City\n")
md.append("| City | RMSE |\n|---|---|\n")
for city in test["city"].unique():
    mask = test["city"] == city
    md.append(f"| {city} | {np.sqrt(mean_squared_error(y_test[mask], test_pred[mask])):.4f} |\n")

md.append("\n### RMSE by Distance Band\n")
md.append("| Band | RMSE |\n|---|---|\n")
valid_dist = test["distance_km"].notna()
short = valid_dist & (test["distance_km"] <= 3)
med = valid_dist & (test["distance_km"] > 3) & (test["distance_km"] <= 7)
long = valid_dist & (test["distance_km"] > 7)
miss = ~valid_dist

md.append(f"| Short (<=3km) | {np.sqrt(mean_squared_error(y_test[short], test_pred[short])):.4f} |\n")
md.append(f"| Medium (3-7km) | {np.sqrt(mean_squared_error(y_test[med], test_pred[med])):.4f} |\n")
md.append(f"| Long (>7km) | {np.sqrt(mean_squared_error(y_test[long], test_pred[long])):.4f} |\n")
md.append(f"| Distance Missing | {np.sqrt(mean_squared_error(y_test[miss], test_pred[miss])):.4f} |\n")

md.append("\n**Business Translation:** A typical estimate is off by about 5 minutes. The model is highly reliable for short distances, but errors widen slightly for long distances and missing distance values, so the estimate should be presented as a range rather than a strict guarantee.\n")

with open("reports/partB_eta_model.md", "a") as f:
    f.write("\n".join(md))
print("Report patched successfully.")