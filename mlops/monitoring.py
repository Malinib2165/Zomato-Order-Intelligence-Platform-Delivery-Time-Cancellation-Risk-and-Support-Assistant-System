import numpy as np
class MetricsTracker:
    def __init__(self):
        self.total_predictions = 0
        self.total_errors = 0
        self.cancel_flags_history = []
        self.latencies = []
        
    def record(self, latency_ms, cancel_flag=None, is_error=False):
        self.total_predictions += 1
        if is_error:
            self.total_errors += 1
        if cancel_flag is not None:
            self.cancel_flags_history.append(cancel_flag)
        self.latencies.append(latency_ms)
        
    def get_metrics(self):
        flag_share = np.mean(self.cancel_flags_history[-100:]) if self.cancel_flags_history else 0
        p50 = np.percentile(self.latencies, 50) if self.latencies else 0
        p95 = np.percentile(self.latencies, 95) if self.latencies else 0
        p99 = np.percentile(self.latencies, 99) if self.latencies else 0
        
        return {
            "total_predictions": self.total_predictions,
            "total_errors": self.total_errors,
            "cancel_flag_share_last_100": flag_share,
            "latency_p50": p50,
            "latency_p95": p95,
            "latency_p99": p99
        }