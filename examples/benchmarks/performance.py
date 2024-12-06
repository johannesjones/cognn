import time
import torch
import psutil
import numpy as np
from typing import Dict, Any


class PerformanceTracker:
    def __init__(self):
        self.metrics = {"epoch_times": [], "memory_usage": [], "gpu_usage": []}

    def track_epoch(self, func):
        def wrapper(*args, **kwargs):
            start = time.time()

            # Memory before
            mem_before = psutil.Process().memory_info().rss / 1024 / 1024

            # GPU memory if available
            if torch.cuda.is_available():
                gpu_before = torch.cuda.memory_allocated() / 1024 / 1024

            result = func(*args, **kwargs)

            # Track metrics
            self.metrics["epoch_times"].append(time.time() - start)
            self.metrics["memory_usage"].append(
                psutil.Process().memory_info().rss / 1024 / 1024 - mem_before
            )
            if torch.cuda.is_available():
                self.metrics["gpu_usage"].append(
                    torch.cuda.memory_allocated() / 1024 / 1024 - gpu_before
                )

            return result

        return wrapper

    def get_summary(self) -> Dict[str, Any]:
        return {
            "avg_epoch_time": np.mean(self.metrics["epoch_times"]),
            "max_memory": max(self.metrics["memory_usage"]),
            "avg_gpu_usage": (
                np.mean(self.metrics["gpu_usage"]) if self.metrics["gpu_usage"] else 0
            ),
        }


# Example outputs for documentation:
BENCHMARK_RESULTS = {
    "Cora": {
        "Accuracy": 0.834,
        "F1": 0.821,
        "Runtime": {"CPU": "1.2s/epoch on Intel i7", "GPU": "0.3s/epoch on RTX 3080"},
        "Memory": "2.1 GB peak",
    },
    "PROTEINS": {
        "Accuracy": 0.756,
        "Runtime": {"CPU": "5.3s/epoch", "GPU": "1.1s/epoch"},
        "Memory": "4.3 GB peak",
    },
}
