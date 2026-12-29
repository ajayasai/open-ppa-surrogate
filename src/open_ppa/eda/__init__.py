"""Open-source EDA ground-truth oracle (Yosys + OpenROAD/OpenSTA) and formal verifier."""

from .eqy_verifier import EquivalenceResult, verify_rtl_equivalence
from .openroad_oracle import (
    PPALabel,
    OpenROADOracle,
    parse_opensta_reports,
    parse_yosys_stat,
)

__all__ = [
    "PPALabel",
    "OpenROADOracle",
    "parse_opensta_reports",
    "parse_yosys_stat",
    "EquivalenceResult",
    "verify_rtl_equivalence",
]
