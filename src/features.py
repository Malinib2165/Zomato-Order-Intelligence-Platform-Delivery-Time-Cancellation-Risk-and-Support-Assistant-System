import numpy as np
import pandas as pd

def build_features(df: pd.DataFrame, freq_counts: dict) -> pd.DataFrame:
    """
    Builds features for ETA and Cancellation models.
    Must be the first step of the saved pipelines.
    """
    out = df.copy()
    
    # (a) Join restaurants (idempotent if we read from disk, but let's just merge)
    if "cuisine" not in out.columns:
        restaurants = pd.read_csv("data/restaurants.csv")
        out = out.merge(restaurants, on="restaurant_id", how="left")
        
    # (b) Extract hour and peak-hour flag
    if not pd.api.types.is_datetime64_any_dtype(out["order_ts"]):
        out["order_ts"] = pd.to_datetime(out["order_ts"])
    out["hour"] = out["order_ts"].dt.hour
    out["is_peak"] = ((out["hour"] >= 19) & (out["hour"] <= 21)).astype(int)
    
    # (c) Cyclical hour encoding
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    
    # (d) Frequency encode restaurant_id
    out["rest_freq"] = out["restaurant_id"].map(freq_counts).fillna(0)
    
    # (e) Interaction feature & binned feature
    out["dist_x_rain"] = out["distance_km"] * (out["weather"] == "rain").astype(int)
    # pd.cut handles NaN by assigning NaN, which we convert to string so OneHotEncoder can process it
    out["distance_bin"] = pd.cut(out["distance_km"], bins=[-0.1, 2, 5, 10, 100], labels=["<2", "2-5", "5-10", ">10"]).astype(str)
    
    # Drop raw timestamp and IDs (safety measure)
    out = out.drop(columns=["order_ts", "customer_id", "restaurant_id", "order_id"], errors="ignore")
    
    return out