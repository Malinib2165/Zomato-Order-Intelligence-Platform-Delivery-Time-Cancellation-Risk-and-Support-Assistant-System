import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

def calculate_psi(expected, actual, buckets=10):
    expected = expected.dropna()
    actual = actual.dropna()
    
    # Get breakpoints
    breakpoints = np.arange(0, buckets + 1) / (buckets) * 100
    breakpoints = np.percentile(expected, breakpoints)
    breakpoints = np.unique(breakpoints) # Drop duplicate edges
    
    expected_counts, _ = np.histogram(expected, bins=breakpoints)
    actual_counts, _ = np.histogram(actual, bins=breakpoints)
    
    expected_pct = expected_counts / len(expected)
    actual_pct = actual_counts / len(actual)
    
    # Add 1e-4 to avoid division by zero
    expected_pct = np.where(expected_pct == 0, 1e-4, expected_pct)
    actual_pct = np.where(actual_pct == 0, 1e-4, actual_pct)
    
    psi_values = (actual_pct - expected_pct) * np.log(actual_pct / expected_pct)
    psi = np.sum(psi_values)
    
    return psi, len(breakpoints) - 1

def run_drift_check(train_df, test_df):
    results = []
    numeric_cols = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
    
    for col in numeric_cols:
        stat, p_value = ks_2samp(train_df[col].dropna(), test_df[col].dropna())
        psi, bins = calculate_psi(train_df[col], test_df[col])
        
        if psi > 0.2:
            status = "Significant drift"
        elif psi > 0.1:
            status = "Monitor"
        else:
            status = "No drift"
            
        results.append({
            "Feature": col, "KS p-value": p_value, "PSI": psi, "Bins": bins, "Status": status
        })
        
    # Weather (categorical, with missing as a category)
    tr_w = train_df["weather"].fillna("missing").value_counts(normalize=True)
    te_w = test_df["weather"].fillna("missing").value_counts(normalize=True)
    
    # Align indices
    all_cats = set(tr_w.index).union(set(te_w.index))
    tr_w = tr_w.reindex(all_cats, fill_value=1e-4)
    te_w = te_w.reindex(all_cats, fill_value=1e-4)
    
    psi_w = np.sum((te_w - tr_w) * np.log(te_w / tr_w))
    
    if psi_w > 0.2: status_w = "Significant drift"
    elif psi_w > 0.1: status_w = "Monitor"
    else: status_w = "No drift"
    
    results.append({
        "Feature": "weather", "KS p-value": "-", "PSI": psi_w, "Bins": len(all_cats), "Status": status_w
    })
    
    return pd.DataFrame(results)