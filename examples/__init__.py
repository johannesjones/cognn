from examples.basic import (
    run_node_classification,
    run_graph_classification,
    run_link_prediction,
)
from examples.advanced import (
    run_heterogeneous_example,
    run_dynamic_example,
    run_multi_task_example,
)
from examples.benchmarks import (
    run_cora_benchmark,
    run_proteins_benchmark,
    run_molecules_benchmark,
)

__all__ = [
    # Basic examples
    "run_node_classification",
    "run_graph_classification",
    "run_link_prediction",
    # Advanced examples
    "run_heterogeneous_example",
    "run_dynamic_example",
    "run_multi_task_example",
    # Benchmarks
    "run_cora_benchmark",
    "run_proteins_benchmark",
    "run_molecules_benchmark",
]
