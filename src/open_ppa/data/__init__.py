"""RTL benchmark generation, CircuitNet 3.0 ingestion, and leak-free datasets."""

from .circuitnet_loader import CircuitNetSample, discover_circuitnet_samples, parse_power_summary
from .dataset import PPADatasetSample, PPATargetScaler, group_train_val_test_split
from .rtl_benchmarks import RTLDesignSpec, generate_benchmark_suite

__all__ = [
    "RTLDesignSpec",
    "generate_benchmark_suite",
    "CircuitNetSample",
    "discover_circuitnet_samples",
    "parse_power_summary",
    "PPADatasetSample",
    "PPATargetScaler",
    "group_train_val_test_split",
]
