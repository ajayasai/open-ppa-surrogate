"""Gemini-powered RTL PPA Rewriter (supports both google-genai API & Zero-API Prompt-Pack mode).

Inspired by RTLRewriter, SymRTLO, and VeriPPA:
- Feeds SOG structural bottlenecks (critical endpoints, logic depth, high-fanout nets)
  and optional OpenSTA critical-path reports to Gemini.
- Requests N structurally distinct, synthesizable Verilog-2001/SV microarchitectural
  rewrites targeting specific PPA goals (delay, area, or power).
- Parses Verilog code blocks cleanly for automated EQY/Yosys equivalence gating and
  instant surrogate screening.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Optional

from open_ppa.sog.features import summarize_bottlenecks
from open_ppa.sog.graph_builder import SOGGraph


def build_rtl_optimization_prompt(
    verilog_code: str,
    sog: SOGGraph,
    objective: str = "Minimize critical-path arrival time while keeping area increase < 15%",
    predicted_ppa: Optional[dict[str, float]] = None,
    sta_critical_path: str = "",
    num_variants: int = 4,
    preserve_cycle_equivalence: bool = True,
) -> str:
    """Construct a hardware-grounded RTL optimization prompt using SOG & STA diagnostics."""
    bottlenecks = summarize_bottlenecks(sog, top_k=6)
    equiv_rule = (
        "MUST preserve cycle-accurate I/O functional equivalence (same module name, exact same "
        "ports, same cycle latency) so formal equivalence checking (Yosys equiv) passes."
        if preserve_cycle_equivalence
        else "Keep the exact same module name and port list; microarchitectural pipelining "
        "(changing latency) is allowed if clearly documented in a top comment."
    )

    ppa_block = (
        f"Current Surrogate / EDA PPA Estimate:\n{json.dumps(predicted_ppa, indent=2)}\n"
        if predicted_ppa
        else ""
    )
    sta_block = (
        f"OpenSTA Critical Path Report:\n```\n{sta_critical_path[:1500]}\n```\n"
        if sta_critical_path
        else ""
    )

    return f"""You are a principal digital ASIC microarchitect and RTL PPA optimization specialist.

## Optimization Objective
{objective}

## Hardware Constraints
1. {equiv_rule}
2. Output strictly synthesizable Verilog-2001 / SystemVerilog compatible with Yosys (`read_verilog -sv`).
3. Do NOT introduce latches, uninitialized registers, or non-synthesizable delays (`#`).
4. Generate exactly {num_variants} genuinely DIFFERENT microarchitectural rewrites (e.g., adder-tree balancing, common-subexpression / mux restructuring, operator strength reduction, carry-save decomposition, operand isolation / clock-enable gating, critical-signal late-arrival mux reordering).
5. Wrap EACH complete variant in its own fenced ```verilog ... ``` block preceded by a brief one-line comment `// VARIANT_STRATEGY: <short_name>`.

## RTL-Stage Simple Operator Graph (SOG) Diagnostics
```json
{json.dumps(bottlenecks, indent=2)}
```

{ppa_block}{sta_block}
## Baseline RTL Source
```verilog
{verilog_code.strip()}
```

Provide the {num_variants} complete, standalone Verilog modules now.
"""


def extract_verilog_blocks(llm_response: str) -> list[tuple[str, str]]:
    """Extract `(strategy_label, verilog_source)` pairs from fenced Markdown code blocks."""
    pattern = re.compile(r"```(?:systemverilog|verilog|sv|v)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
    matches = pattern.findall(llm_response)
    variants: list[tuple[str, str]] = []
    for idx, block in enumerate(matches, start=1):
        code = block.strip()
        if "module " not in code or "endmodule" not in code:
            continue
        m_strat = re.search(r"//\s*VARIANT_STRATEGY:\s*([^\n\r]+)", code)
        label = (
            re.sub(r"[^a-zA-Z0-9_\-]+", "_", m_strat.group(1).strip()).strip("_")[:40]
            if m_strat
            else f"variant_{idx}"
        )
        variants.append((label or f"variant_{idx}", code + "\n"))
    return variants


class GeminiRTLRewriter:
    """Proposes PPA-optimized RTL variants using Gemini API or Zero-API Prompt-Pack mode."""

    def __init__(
        self,
        model_name: str = "gemini-2.5-pro",
        api_key: Optional[str] = None,
    ) -> None:
        self.model_name = model_name
        self.api_key = api_key or self._resolve_api_key()

    @staticmethod
    def _resolve_api_key() -> Optional[str]:
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if key:
            return key
        # Seamless support for Google Colab Secrets
        try:
            from google.colab import userdata  # type: ignore

            return userdata.get("GEMINI_API_KEY")
        except Exception:
            return None

    def propose_variants_api(
        self,
        verilog_code: str,
        sog: SOGGraph,
        objective: str = "Minimize critical-path arrival time while keeping area increase < 15%",
        predicted_ppa: Optional[dict[str, float]] = None,
        sta_critical_path: str = "",
        num_variants: int = 4,
        preserve_cycle_equivalence: bool = True,
        temperature: float = 0.6,
    ) -> list[tuple[str, str]]:
        """Call Gemini via `google-genai` SDK and return extracted Verilog variants."""
        if not self.api_key:
            raise RuntimeError(
                "No GEMINI_API_KEY found in environment or Colab Secrets. "
                "Either claim your monthly Ultra 5x developer API credits in Google AI Studio "
                "and add GEMINI_API_KEY to Colab Secrets, OR use `export_prompt_pack()` to run "
                "zero-API interactive optimization via Antigravity / Gemini CLI / Gemini Ultra."
            )
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise ImportError("Install `google-genai` (`pip install google-genai`).") from exc

        prompt = build_rtl_optimization_prompt(
            verilog_code=verilog_code,
            sog=sog,
            objective=objective,
            predicted_ppa=predicted_ppa,
            sta_critical_path=sta_critical_path,
            num_variants=num_variants,
            preserve_cycle_equivalence=preserve_cycle_equivalence,
        )
        client = genai.Client(api_key=self.api_key)
        response = client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=temperature),
        )
        text = getattr(response, "text", "") or ""
        return extract_verilog_blocks(text)

    def export_prompt_pack(
        self,
        output_path: str | Path,
        verilog_code: str,
        sog: SOGGraph,
        objective: str = "Minimize critical-path arrival time while keeping area increase < 15%",
        predicted_ppa: Optional[dict[str, float]] = None,
        sta_critical_path: str = "",
        num_variants: int = 4,
        preserve_cycle_equivalence: bool = True,
    ) -> Path:
        """Export a self-contained prompt Markdown file for Zero-API Ultra 5x chat / CLI use."""
        prompt = build_rtl_optimization_prompt(
            verilog_code=verilog_code,
            sog=sog,
            objective=objective,
            predicted_ppa=predicted_ppa,
            sta_critical_path=sta_critical_path,
            num_variants=num_variants,
            preserve_cycle_equivalence=preserve_cycle_equivalence,
        )
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(prompt, encoding="utf-8")
        return out
