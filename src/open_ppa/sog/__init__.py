"""Simple Operator Graph (SOG) extraction, SRAM macro modeling, and hierarchical core partitioning."""

from .features import FEATURE_NAMES, extract_global_features, summarize_bottlenecks
from .graph_builder import NODE_TYPES, SOGGraph, build_sog_from_yosys_json, load_sog_json
from .hierarchy_runner import (
    HierarchicalPPAReport,
    LogicBlockEstimate,
    analyze_hierarchy_from_json,
    predict_hierarchical_ppa,
)
from .sram_macros import (
    SRAMGeometry,
    SRAMMacroPPA,
    estimate_sram_macro_ppa,
    is_sram_module,
    parse_sram_geometry,
)
from .yosys_runner import (
    YosysSOGResult,
    elaborate_hierarchy_json,
    json_module_to_sog_json,
    rtl_to_sog_json,
    yosys_slang_available,
)

__all__ = [
    "NODE_TYPES",
    "SOGGraph",
    "build_sog_from_yosys_json",
    "load_sog_json",
    "FEATURE_NAMES",
    "extract_global_features",
    "summarize_bottlenecks",
    "YosysSOGResult",
    "rtl_to_sog_json",
    "elaborate_hierarchy_json",
    "json_module_to_sog_json",
    "yosys_slang_available",
    "SRAMGeometry",
    "SRAMMacroPPA",
    "is_sram_module",
    "parse_sram_geometry",
    "estimate_sram_macro_ppa",
    "LogicBlockEstimate",
    "HierarchicalPPAReport",
    "analyze_hierarchy_from_json",
    "predict_hierarchical_ppa",
]
