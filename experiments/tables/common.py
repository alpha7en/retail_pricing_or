"""Shared read-only loaders and formatting helpers for Tables 1-5 and Online Supplement
Tables S1-S4. Reads only archived run files under data/runs/ (overridable via RUNS=<dir>).
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNS = REPO_ROOT / "data" / "runs"


def runs_dir() -> Path:
    """Directory holding archived benchmark summaries (`data/runs/`, overridable via `RUNS=<dir>`)."""
    env = os.environ.get("RUNS")
    return Path(env).resolve() if env else DEFAULT_RUNS


def load_suite_metrics(suite: str) -> dict[str, Any]:
    """Load the `metrics` payload from `data/runs/<suite>/summary.json`."""
    path = runs_dir() / suite / "summary.json"
    return json.loads(path.read_text(encoding="utf-8"))["metrics"]


def load_suite_json(suite: str, filename: str) -> dict[str, Any]:
    """Load a JSON archive from `data/runs/<suite>/<filename>`."""
    path = runs_dir() / suite / filename
    return json.loads(path.read_text(encoding="utf-8"))


def load_suite_jsonl(suite: str, filename: str) -> list[dict[str, Any]]:
    """Load a JSONL record stream from `data/runs/<suite>/<filename>`."""
    path = runs_dir() / suite / filename
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def parse_table_args(description: str) -> argparse.Namespace:
    """Standard CLI parser supporting plain stdout (default) and `--latex` booktabs output."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--latex",
        action="store_true",
        help="Emit publication booktabs LaTeX table instead of plain-text stdout.",
    )
    return parser.parse_args()


def zero_clamp(x: float, dec: int = 2) -> float:
    """Clamp near-zero values at half the last printed decimal to avoid `-0.00`."""
    eps = 0.5 * (10.0 ** (-dec))
    return 0.0 if abs(x) < eps else float(x)


def fmt_int(n: int) -> str:
    """Format an integer with LaTeX thousands separators (`246{,}973`)."""
    return f"{int(n):,}".replace(",", "{,}")


def fmt_num(x: float, dec: int = 1) -> str:
    """Format a float with LaTeX thousands separators."""
    return f"{zero_clamp(x, dec):,.{dec}f}".replace(",", "{,}")


def fmt_p_plain(p: float | None) -> str:
    """Format a p-value for plain-text stdout."""
    if p is None:
        return "---"
    if p >= 0.05:
        return f"{p + 1e-15:.3f}"
    if p >= 0.001:
        return f"{p + 1e-15:.4f}"
    return f"{p:.2e}"


def fmt_p_math(p: float | None, tight: bool = False) -> str:
    """Format a p-value for use inside LaTeX math mode."""
    if p is None:
        return r"\text{---}"
    if p >= 0.05:
        return f"{p + 1e-15:.3f}"
    if p >= 0.001:
        return f"{p + 1e-15:.4f}"
    exp = int(math.floor(math.log10(p)))
    mant = p / (10.0 ** exp)
    mul = r"{\times}" if tight else r"\times "
    return f"{mant + 1e-15:.2f}{mul}10^{{{exp}}}"


def fmt_p_tex(p: float | None, tight: bool = False) -> str:
    """Format a p-value wrapped in inline LaTeX math mode."""
    if p is None:
        return "---"
    return f"${fmt_p_math(p, tight=tight)}$"


def fmt_pm_plain(mean: float, std: float, dec: int = 2) -> str:
    """Format `mean +- std` for plain-text stdout."""
    m = zero_clamp(mean, dec)
    s = zero_clamp(std, dec)
    return f"{m:.{dec}f}+-{s:.{dec}f}"


def fmt_pm_tex(
    mean: float,
    std: float,
    dec: int = 2,
    tight: bool = False,
    bold: bool = False,
) -> str:
    """Format `mean +/- std` for LaTeX booktabs cells."""
    m = zero_clamp(mean, dec)
    s = zero_clamp(std, dec)
    op = r"{\pm}" if tight else r" \pm "
    if bold:
        return f"$\\bm{{{m:.{dec}f}{op}{s:.{dec}f}}}$"
    return f"${m:.{dec}f}{op}{s:.{dec}f}$"


def fmt_k(val: float, dec: int = 1) -> str:
    """Format thousands-scaled values (e.g. `802.7k`)."""
    return f"{zero_clamp(val / 1000.0, dec):.{dec}f}k"


def fmt_k_pm_tex(mean: float, std: float, dec: int = 1, bold: bool = False) -> str:
    """Format thousands-scaled `mean +/- std` inline for LaTeX."""
    m = zero_clamp(mean / 1000.0, dec)
    s = zero_clamp(std / 1000.0, dec)
    if bold:
        return f"$\\bm{{{m:.{dec}f}\\mathrm{{k}}{{\\pm}}{s:.{dec}f}\\mathrm{{k}}}}$"
    return f"${m:.{dec}f}\\mathrm{{k}}{{\\pm}}{s:.{dec}f}\\mathrm{{k}}$"


def assert_dr_q20_tree(obj: Any, context: str = "root") -> list[float]:
    """Recursively verify `dr_q20 <= 20.0 + 1e-9` across nested run dictionaries."""
    collected: list[float] = []

    def _walk(node: Any, ctx: str) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                kl = k.lower()
                if kl in ("dr_q20", "max_dr_q20", "dr_q20_max", "mean_dr_q20"):
                    if isinstance(v, (int, float)) and not math.isnan(v):
                        assert v <= 20.0 + 1e-9, f"DR_q20 violation at {ctx}.{k}={v}"
                        collected.append(float(v))
                    elif isinstance(v, dict):
                        for subk in ("mean", "max", "best", "median"):
                            sv = v.get(subk)
                            if isinstance(sv, (int, float)) and not math.isnan(sv):
                                assert sv <= 20.0 + 1e-9, f"DR_q20 violation at {ctx}.{k}.{subk}={sv}"
                                collected.append(float(sv))
                else:
                    _walk(v, f"{ctx}.{k}")
        elif isinstance(node, list):
            for idx, item in enumerate(node):
                _walk(item, f"{ctx}[{idx}]")

    _walk(obj, context)
    return collected
