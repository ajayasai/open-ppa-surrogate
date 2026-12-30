"""Run Yosys (with automatic `yosys-slang` SystemVerilog support) to convert RTL into bit-level SOG JSON."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Literal, Optional


@dataclass
class YosysSOGResult:
    """Result metadata from running Yosys RTL -> SOG elaboration."""

    sog_json_path: Path
    top_module: Optional[str]
    elapsed_sec: float
    stdout: str
    stderr: str
    yosys_script: str
    frontend_used: str = "read_verilog"


def _escape_yosys_path(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/")


_SLANG_CACHE: dict[str, Optional[str]] = {}
_SLANG_HELP_CACHE: dict[str, str] = {}


def _help_has_read_slang(proc: subprocess.CompletedProcess[str]) -> bool:
    if proc.returncode != 0:
        return False
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    low = combined.lower()
    if "no help message" in low or "no such command" in low:
        return False
    return ("read_slang" in low) and ("usage:" in low or "--top" in low or "slang" in low)


def _resolve_slang_plugin(yosys_bin: str = "yosys") -> Optional[str]:
    """Locate `read_slang` support: returns `"builtin"` for Yosys 0.67+ with native slang,
    or a `-m` plugin path/name (`"slang"` / `.../slang.so`), or `None`.
    """
    resolved = shutil.which(yosys_bin)
    if resolved is None:
        return None
    if resolved in _SLANG_CACHE:
        return _SLANG_CACHE[resolved]

    # 1. Native built-in `read_slang` (do NOT pass `-q` because `-q` suppresses `help` output!)
    try:
        proc = subprocess.run(
            [resolved, "-p", "help read_slang"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if _help_has_read_slang(proc):
            _SLANG_CACHE[resolved] = "builtin"
            _SLANG_HELP_CACHE[resolved] = proc.stdout or ""
            return "builtin"
    except Exception:
        pass

    # 2. Dynamic `-m slang` plugin fallback
    bin_dir = Path(resolved).resolve().parent
    candidates = [
        "slang",
        str(bin_dir.parent / "share" / "yosys" / "plugins" / "slang.so"),
        str(bin_dir.parent / "lib" / "yosys" / "plugins" / "slang.so"),
        str(bin_dir.parent / "libexec" / "yosys" / "plugins" / "slang.so"),
    ]
    for cand in candidates:
        if cand != "slang" and not Path(cand).exists():
            continue
        try:
            proc = subprocess.run(
                [resolved, "-m", cand, "-p", "help read_slang"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if _help_has_read_slang(proc):
                _SLANG_CACHE[resolved] = cand
                _SLANG_HELP_CACHE[resolved] = proc.stdout or ""
                return cand
        except Exception:
            continue
    _SLANG_CACHE[resolved] = None
    return None


def sv2v_available(sv2v_bin: str = "sv2v") -> bool:
    """Return True if the `sv2v` IEEE 1800-2017 SystemVerilog-to-Verilog converter is on PATH."""
    return shutil.which(sv2v_bin) is not None


def convert_sv_with_sv2v(
    rtl_paths: list[Path],
    output_verilog: Path,
    include_dirs: Optional[Iterable[str | Path]] = None,
    defines: Optional[dict[str, str]] = None,
    sv2v_bin: str = "sv2v",
    timeout_sec: int = 90,
) -> Path:
    """Convert IEEE 1800-2017 SystemVerilog (packages, enums, structs, interfaces) to Verilog-2005 via `sv2v`."""
    resolved = shutil.which(sv2v_bin)
    if resolved is None:
        raise FileNotFoundError(f"Could not find '{sv2v_bin}' on PATH.")
    ordered = _order_sv_files(rtl_paths)
    eff_defines = dict(defines or {})
    if "SYNTHESIS" not in eff_defines:
        eff_defines["SYNTHESIS"] = "1"
    cmd = [resolved]
    for d in (include_dirs or ()):
        cmd.append(f"-I{Path(d).resolve()}")
    for k, v in eff_defines.items():
        cmd.append(f"-D{k}={v}" if v != "" else f"-D{k}")
    cmd.extend(str(p.resolve()) for p in ordered)

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec, check=False)
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError(f"sv2v failed (exit {proc.returncode}):\n{proc.stderr[:1200]}")
    output_verilog.parent.mkdir(parents=True, exist_ok=True)
    output_verilog.write_text(proc.stdout, encoding="utf-8")
    return output_verilog


def yosys_slang_available(yosys_bin: str = "yosys") -> bool:
    """Check whether Yosys can load the `slang` SystemVerilog plugin (`read_slang`)."""
    return _resolve_slang_plugin(yosys_bin) is not None


def _order_sv_files(rtl_paths: list[Path]) -> list[Path]:
    """Place SystemVerilog package / header / typedef files first so `read_slang` and
    `read_verilog -sv` resolve `import *_pkg::*;` before dependent modules.
    """
    def _rank(p: Path) -> tuple[int, str]:
        name = p.name.lower()
        if any(tok in name for tok in ("_pkg", "pkg.", "package", "_defs", "_types", "defines")):
            return (0, name)
        return (1, name)
    return sorted(rtl_paths, key=_rank)


def _build_read_commands(
    rtl_paths: list[Path],
    top_module: Optional[str],
    include_dirs: Optional[Iterable[str | Path]],
    defines: Optional[dict[str, str]],
    use_slang: bool,
    blackbox_modules: Optional[Iterable[str]] = None,
    slang_plugin: str = "slang",
    slang_help_text: str = "",
) -> tuple[list[str], list[str]]:
    """Return `(yosys_cli_extra_args, script_read_lines)` for either `read_slang` or `read_verilog -sv`."""
    ordered_paths = _order_sv_files(rtl_paths)
    eff_defines = dict(defines or {})
    if "SYNTHESIS" not in eff_defines:
        eff_defines["SYNTHESIS"] = "1"

    if use_slang:
        inc_flags = [f"-I{_escape_yosys_path(Path(d))}" for d in (include_dirs or ())]
        def_flags = [
            f"-D{k}={v}" if v != "" else f"-D{k}" for k, v in eff_defines.items()
        ]
        top_flag = [f"--top {top_module}"] if top_module else []
        # Only emit optional slang flags supported by this Yosys version (when help text is known)
        opt_flags: list[str] = []
        if not slang_help_text or "--keep-hierarchy" in slang_help_text:
            opt_flags.append("--keep-hierarchy")
        if not slang_help_text or "--ignore-unknown-modules" in slang_help_text:
            opt_flags.append("--ignore-unknown-modules")
        if not slang_help_text or "--allow-use-before-declare" in slang_help_text:
            opt_flags.append("--allow-use-before-declare")
        if slang_help_text and "--single-unit" in slang_help_text and len(ordered_paths) > 1:
            opt_flags.append("--single-unit")
        if slang_help_text and "--no-proc" not in slang_help_text:
            pass
        slang_opts = [
            *opt_flags,
            *top_flag,
            *inc_flags,
            *def_flags,
            *(_escape_yosys_path(p) for p in ordered_paths),
        ]
        lines = ["read_slang " + " ".join(slang_opts)]
        if blackbox_modules:
            for mod in blackbox_modules:
                lines.append(f"setattr -mod -set blackbox 1 {mod}")
        cli_extra = [] if slang_plugin == "builtin" else ["-m", slang_plugin]
        return cli_extra, lines

    inc_flags_s = " ".join(f"-I{_escape_yosys_path(Path(d))}" for d in (include_dirs or ()))
    def_flags_s = " ".join(
        f"-D{k}={v}" if v != "" else f"-D{k}" for k, v in eff_defines.items()
    )
    lines = [
        f"read_verilog -sv {inc_flags_s} {def_flags_s} {_escape_yosys_path(p)}".strip()
        for p in ordered_paths
    ]
    if blackbox_modules:
        for mod in blackbox_modules:
            lines.append(f"setattr -mod -set blackbox 1 {mod}")
    return [], lines


def rtl_to_sog_json(
    rtl_files: Iterable[str | Path],
    output_json: str | Path,
    top_module: Optional[str] = None,
    include_dirs: Optional[Iterable[str | Path]] = None,
    defines: Optional[dict[str, str]] = None,
    use_abc_sog: bool = True,
    use_slang: Literal["auto", "always", "never"] = "auto",
    blackbox_modules: Optional[Iterable[str]] = None,
    yosys_bin: str = "yosys",
    timeout_sec: int = 120,
) -> YosysSOGResult:
    """Elaborate Verilog/SystemVerilog RTL into a bit-level Simple Operator Graph JSON.

    Supports modern SystemVerilog (including Chisel/CIRCT-generated Kunminghu-v3 `.sv`) via
    `yosys-slang` (`read_slang`) when `use_slang="auto"` (default) or `"always"`, with
    automatic fallback to native `read_verilog -sv`.
    """
    resolved_bin = shutil.which(yosys_bin)
    if resolved_bin is None:
        raise FileNotFoundError(
            f"Could not find '{yosys_bin}' on PATH. On Google Colab, run "
            "'bash scripts/colab_setup_eda.sh' and add oss-cad-suite/bin to PATH."
        )

    rtl_paths = [Path(p) for p in rtl_files]
    if not rtl_paths:
        raise ValueError("rtl_files must contain at least one Verilog/SystemVerilog file.")
    for p in rtl_paths:
        if not p.exists():
            raise FileNotFoundError(f"RTL file not found: {p}")

    out_path = Path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    has_sv = any(p.suffix.lower() == ".sv" for p in rtl_paths)
    slang_plugin = _resolve_slang_plugin(yosys_bin) if (use_slang == "always" or (use_slang == "auto" and has_sv)) else None
    want_slang = (use_slang == "always") or (slang_plugin is not None)

    # 3-tier SystemVerilog frontend stack: read_slang -> read_verilog -sv -> sv2v + read_verilog
    modes: list[str] = []
    if want_slang:
        modes.append("read_slang")
    if use_slang != "always":
        modes.append("read_verilog")
        if has_sv and sv2v_available():
            modes.append("sv2v+read_verilog")

    all_errors: list[str] = []
    slang_help = _SLANG_HELP_CACHE.get(resolved_bin, "")
    for mode in modes:
        cur_paths = rtl_paths
        sv2v_tmp: Optional[Path] = None
        if mode == "sv2v+read_verilog":
            try:
                sv2v_tmp = out_path.parent / f"_sv2v_{out_path.stem}.v"
                convert_sv_with_sv2v(rtl_paths, sv2v_tmp, include_dirs=include_dirs, defines=defines)
                cur_paths = [sv2v_tmp]
            except Exception as exc:
                all_errors.append(f"mode=sv2v failed: {exc}")
                continue

        try_slang = mode == "read_slang"
        cli_extra, read_lines = _build_read_commands(
            rtl_paths=cur_paths,
            top_module=top_module,
            include_dirs=None if sv2v_tmp else include_dirs,
            defines=defines,
            use_slang=try_slang,
            blackbox_modules=blackbox_modules,
            slang_plugin=slang_plugin or "builtin",
            slang_help_text=slang_help if try_slang else "",
        )
        lines = list(read_lines)
        if not try_slang:
            if top_module:
                lines.append(f"hierarchy -check -top {top_module}")
            else:
                lines.append("hierarchy -check -auto-top")
        elif top_module:
            lines.append(f"hierarchy -top {top_module}")

        lines.extend(
            [
                "proc",
                "flatten",
                "opt -fast",
                "memory",
                "opt -fast",
                "techmap",
                "opt -fast",
            ]
        )
        if use_abc_sog:
            lines.append("abc -g AND,NAND,OR,NOR,XOR,XNOR,MUX")
        lines.extend(["opt_clean -purge", f"write_json {_escape_yosys_path(out_path)}"])
        script_text = "\n".join(lines) + "\n"

        t0 = time.perf_counter()
        with tempfile.NamedTemporaryFile(mode="w", suffix=".ys", delete=False) as tf:
            tf.write(script_text)
            script_path = Path(tf.name)

        try:
            proc = subprocess.run(
                [resolved_bin, "-q", *cli_extra, "-s", str(script_path)],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        finally:
            script_path.unlink(missing_ok=True)
            if sv2v_tmp is not None:
                sv2v_tmp.unlink(missing_ok=True)

        elapsed = time.perf_counter() - t0
        if proc.returncode == 0 and out_path.exists():
            return YosysSOGResult(
                sog_json_path=out_path,
                top_module=top_module,
                elapsed_sec=elapsed,
                stdout=proc.stdout,
                stderr=proc.stderr,
                yosys_script=script_text,
                frontend_used=mode,
            )
        all_errors.append(f"frontend={mode} (exit {proc.returncode}):\n{proc.stderr}\n{proc.stdout[-800:]}")

    raise RuntimeError("Yosys SOG extraction failed.\n" + "\n---\n".join(all_errors))


def elaborate_hierarchy_json(
    rtl_files: Iterable[str | Path],
    output_json: str | Path,
    top_module: Optional[str] = None,
    include_dirs: Optional[Iterable[str | Path]] = None,
    defines: Optional[dict[str, str]] = None,
    use_slang: Literal["auto", "always", "never"] = "auto",
    yosys_bin: str = "yosys",
    timeout_sec: int = 180,
) -> YosysSOGResult:
    """Elaborate a multi-module SoC/CPU WITHOUT flattening so the hierarchical partitioner
    can inspect submodules, blackbox SRAM macros, and score each leaf block independently.
    """
    resolved_bin = shutil.which(yosys_bin)
    if resolved_bin is None:
        raise FileNotFoundError(f"Could not find '{yosys_bin}' on PATH.")

    rtl_paths = [Path(p) for p in rtl_files]
    out_path = Path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    has_sv = any(p.suffix.lower() == ".sv" for p in rtl_paths)
    slang_plugin = _resolve_slang_plugin(yosys_bin) if (use_slang == "always" or (use_slang == "auto" and has_sv)) else None
    want_slang = (use_slang == "always") or (slang_plugin is not None)

    modes: list[str] = []
    if want_slang:
        modes.append("read_slang")
    if use_slang != "always":
        modes.append("read_verilog")
        if has_sv and sv2v_available():
            modes.append("sv2v+read_verilog")

    all_errors_h: list[str] = []
    slang_help = _SLANG_HELP_CACHE.get(resolved_bin, "")
    for mode in modes:
        cur_paths = rtl_paths
        sv2v_tmp: Optional[Path] = None
        if mode == "sv2v+read_verilog":
            try:
                sv2v_tmp = out_path.parent / f"_sv2v_hier_{out_path.stem}.v"
                convert_sv_with_sv2v(rtl_paths, sv2v_tmp, include_dirs=include_dirs, defines=defines)
                cur_paths = [sv2v_tmp]
            except Exception as exc:
                all_errors_h.append(f"mode=sv2v failed: {exc}")
                continue

        try_slang = mode == "read_slang"
        cli_extra, read_lines = _build_read_commands(
            rtl_paths=cur_paths,
            top_module=top_module,
            include_dirs=None if sv2v_tmp else include_dirs,
            defines=defines,
            use_slang=try_slang,
            slang_plugin=slang_plugin or "builtin",
            slang_help_text=slang_help if try_slang else "",
        )
        lines = list(read_lines)
        if top_module:
            lines.append(f"hierarchy -top {top_module}")
        elif not try_slang:
            lines.append("hierarchy -auto-top")
        lines.extend(["proc", "opt_clean", f"write_json {_escape_yosys_path(out_path)}"])
        script_text = "\n".join(lines) + "\n"

        t0 = time.perf_counter()
        with tempfile.NamedTemporaryFile(mode="w", suffix=".ys", delete=False) as tf:
            tf.write(script_text)
            script_path = Path(tf.name)

        try:
            proc = subprocess.run(
                [resolved_bin, "-q", *cli_extra, "-s", str(script_path)],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        finally:
            script_path.unlink(missing_ok=True)
            if sv2v_tmp is not None:
                sv2v_tmp.unlink(missing_ok=True)

        elapsed = time.perf_counter() - t0
        if proc.returncode == 0 and out_path.exists():
            return YosysSOGResult(
                sog_json_path=out_path,
                top_module=top_module,
                elapsed_sec=elapsed,
                stdout=proc.stdout,
                stderr=proc.stderr,
                yosys_script=script_text,
                frontend_used=mode,
            )
        all_errors_h.append(f"frontend={mode} (exit {proc.returncode}):\n{proc.stderr}\n{proc.stdout[-800:]}")

    raise RuntimeError("Yosys hierarchical elaboration failed.\n" + "\n---\n".join(all_errors_h))


def json_module_to_sog_json(
    hier_data: dict[str, Any],
    module_name: str,
    output_json: str | Path,
    blackbox_modules: Optional[Iterable[str]] = None,
    use_abc_sog: bool = True,
    yosys_bin: str = "yosys",
    timeout_sec: int = 120,
) -> YosysSOGResult:
    """Convert a single module (including Yosys `$paramod\\...` specializations) from an already-
    elaborated hierarchy JSON into a bit-level ABC Simple Operator Graph JSON.

    Renames the selected root to `openppa_leaf_top` inside a minimal sub-hierarchy JSON so
    parameterized module names with backslashes/quotes never break Yosys CLI parsing.
    """
    resolved_bin = shutil.which(yosys_bin)
    if resolved_bin is None:
        raise FileNotFoundError(f"Could not find '{yosys_bin}' on PATH.")

    all_mods: dict[str, Any] = hier_data.get("modules", {})
    if module_name not in all_mods:
        raise KeyError(f"Module '{module_name}' not found in hierarchy JSON.")

    bb_set = set(blackbox_modules or ())
    sub_mods: dict[str, Any] = {}
    queue = [module_name]
    visited: set[str] = set()
    while queue:
        cur = queue.pop()
        if cur in visited or cur not in all_mods:
            continue
        visited.add(cur)
        mcopy = json.loads(json.dumps(all_mods[cur]))
        if cur in bb_set:
            mcopy.setdefault("attributes", {})["blackbox"] = "00000000000000000000000000000001"
            mcopy["cells"] = {}
        else:
            for cdata in mcopy.get("cells", {}).values():
                ctype = cdata.get("type", "")
                if ctype in all_mods and ctype not in visited:
                    queue.append(ctype)
        target_key = "openppa_leaf_top" if cur == module_name else cur
        sub_mods[target_key] = mcopy

    out_path = Path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as td:
        in_json = Path(td) / "sub_hier.json"
        in_json.write_text(json.dumps({"creator": "open-ppa-sub", "modules": sub_mods}), encoding="utf-8")

        lines = [
            f"read_json {_escape_yosys_path(in_json)}",
            "hierarchy -check -top openppa_leaf_top",
            "proc",
            "flatten",
            "opt -fast",
            "memory",
            "opt -fast",
            "techmap",
            "opt -fast",
        ]
        if use_abc_sog:
            lines.append("abc -g AND,NAND,OR,NOR,XOR,XNOR,MUX")
        lines.extend(["opt_clean -purge", f"write_json {_escape_yosys_path(out_path)}"])
        script_text = "\n".join(lines) + "\n"
        script_path = Path(td) / "sub_sog.ys"
        script_path.write_text(script_text, encoding="utf-8")

        t0 = time.perf_counter()
        proc = subprocess.run(
            [resolved_bin, "-q", "-s", str(script_path)],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        elapsed = time.perf_counter() - t0

    if proc.returncode != 0 or not out_path.exists():
        raise RuntimeError(
            f"Yosys sub-JSON SOG extraction failed for '{module_name}' (exit {proc.returncode}):\n"
            f"{proc.stderr}\n{proc.stdout[-800:]}"
        )

    return YosysSOGResult(
        sog_json_path=out_path,
        top_module="openppa_leaf_top",
        elapsed_sec=elapsed,
        stdout=proc.stdout,
        stderr=proc.stderr,
        yosys_script=script_text,
        frontend_used="read_json",
    )
