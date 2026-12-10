import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

class DataQualityGate:
    def __init__(self, df):
        self.df = df
        self.reasons = []
        
    def run(self):
        if self.df.isna().sum().sum() > 0:
            self.reasons.append("Missing values found")
        if not set(self.df["cancelled"].unique()).issubset({0, 1}):
            self.reasons.append("Target not binary")
        
        num_cols = self.df.select_dtypes(include=[np.number]).columns
        for c in num_cols:
            if self.df[c].std() == 0:
                self.reasons.append(f"Constant feature: {c}")
                
        minority_share = self.df["cancelled"].mean()
        if minority_share < 0.05:
            self.reasons.append(f"Minority class share too low: {minority_share:.4f}")
            
        return len(self.reasons) == 0, self.reasons

class ModelGate:
    def __init__(self, baseline_rmse, eta_rmse, cancel_pr_auc, pos_rate, preds):
        self.reasons = []
        self.baseline_rmse = baseline_rmse
        self.eta_rmse = eta_rmse
        self.cancel_pr_auc = cancel_pr_auc
        self.pos_rate = pos_rate
        self.preds = preds
        
    def run(self):
        if self.eta_rmse > self.baseline_rmse * 0.7: # Must be 30% below
            self.reasons.append("ETA RMSE reduction < 30%")
        if self.cancel_pr_auc < self.pos_rate * 2:
            self.reasons.append("Cancel PR-AUC < 2x positive rate")
        if np.isnan(self.preds).any():
            self.reasons.append("NaNs in predictions")
        return len(self.reasons) == 0, self.reasons

class OutputGate:
    def __init__(self, cancel_flags, eta_preds):
        self.reasons = []
        self.cancel_flags = cancel_flags
        self.eta_preds = eta_preds
        
    def run(self):
        if not set(np.unique(self.cancel_flags)).issubset({0, 1}):
            self.reasons.append("Cancel flags not 0/1")
        if (self.eta_preds <= 0).any():
            self.reasons.append("ETA predictions negative or zero")
        return len(self.reasons) == 0, self.reasons