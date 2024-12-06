from examples.benchmarks.performance import PerformanceTracker, BENCHMARK_RESULTS
from examples.benchmarks.cora import run_cora_benchmark
from examples.benchmarks.proteins import run_proteins_benchmark
from examples.benchmarks.molecules import run_molecules_benchmark

__all__ = [
    "PerformanceTracker",
    "BENCHMARK_RESULTS",
    "run_cora_benchmark",
    "run_proteins_benchmark",
    "run_molecules_benchmark",
]
