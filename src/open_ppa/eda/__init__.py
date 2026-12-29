"""Open-source EDA ground-truth oracle (Yosys + OpenROAD/OpenSTA) and formal verifier."""

from .activity_profiler import ActivityProfile, parse_vcd_toggle_rate, profile_rtl_activity
from .eqy_verifier import EquivalenceResult, verify_rtl_equivalence
from .openroad_oracle import (
    PPALabel,
    OpenROADOracle,
    parse_opensta_reports,
    parse_yosys_stat,
)

__all__ = [
    "ActivityProfile",
    "parse_vcd_toggle_rate",
    "profile_rtl_activity",
    "PPALabel",
    "OpenROADOracle",
    "parse_opensta_reports",
    "parse_yosys_stat",
    "EquivalenceResult",
    "verify_rtl_equivalence",
]
