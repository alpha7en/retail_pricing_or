"""Reproducibility and archive-integrity tests covering manifest SHA-256 checksums,
shipped archive invariants (DR_q20 <= 20, p_err == 0 over 246,973 bits, 0 dual-bound
violations, 0 prep-budget leakage), derived matrix finiteness, and deterministic seeded
execution of core persistence routines.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from retail_pricing_or import (
    ConstrainedBQP,
    LinearConstraint,
    exact_bruteforce_bqp,
    guarded_lagrangian_probe,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "data" / "runs"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def test_manifest_sha256_and_sizes() -> None:
    """Every shipped archive listed in data/runs/manifest.json matches its SHA-256 and size."""
    manifest = json.loads((RUNS_DIR / "manifest.json").read_text(encoding="utf-8"))
    files = manifest["files"]
    assert len(files) == int(manifest["n_files"])
    total_bytes = 0
    for rel_path, meta in files.items():
        path = REPO_ROOT / rel_path
        assert path.is_file(), f"Missing file in manifest: {rel_path}"
        n_bytes = path.stat().st_size
        assert n_bytes == int(meta["bytes"])
        assert _sha256(path) == meta["sha256"]
        total_bytes += n_bytes
    assert total_bytes == int(manifest["total_bytes"])


def test_persistence_and_track_summary_invariants() -> None:
    """Consolidated archive totals match Table 2 / Table S1 and zero-violation guarantees."""
    ps = json.loads((RUNS_DIR / "persistence_audit" / "summary.json").read_text(encoding="utf-8"))
    track = json.loads((RUNS_DIR / "summary" / "track_summary.json").read_text(encoding="utf-8"))

    suites = ps["metrics"]["suites"]
    assert sum(int(s["certified_bits"]) for s in suites) == 246_973
    assert sum(int(s["checks"]) for s in suites) == 5_840
    assert sum(int(s["errors"]) for s in suites) == 0

    pt = track["persistence_totals"]
    assert int(pt["guarded_bits_verified"]) == 246_973
    assert int(pt["guarded_checks_total"]) == 5_840
    assert int(pt["guarded_errors_total"]) == 0
    assert float(track["dr_q20_max"]["global_max_dr_q20"]) <= 20.0
    assert int(track["dr_q20_max"]["violations_count"]) == 0
    assert int(track["invariants"]["dual_bound_violations"]) == 0
    assert int(track["invariants"]["prep_budget_leakage_violations"]) == 0


def test_derived_dominicks_matrices_int64_and_finite() -> None:
    """Derived Dominick's Beer elasticity matrices preserve int64 UPCs and finite entries."""
    npz_path = REPO_ROOT / "data" / "derived" / "dominicks_matrices.npz"
    with np.load(npz_path) as z:
        for M in (50, 75, 100):
            upcs = z[f"M{M}_upcs"]
            assert upcs.dtype == np.int64 and upcs.shape == (M,)
            assert bool(np.all(upcs > 0)) and len(np.unique(upcs)) == M
            beta = z[f"M{M}_beta_ridge"]
            assert beta.shape == (M, M) and bool(np.all(np.isfinite(beta)))


def test_deterministic_seeded_persistence_reproducibility() -> None:
    """Identical seeds produce bit-for-bit identical guarded QPBO-P fixings and dual bounds."""
    def run_once() -> tuple[dict[int, int], float]:
        rng = np.random.default_rng(2026)
        n = 8
        r = rng.uniform(-1.0, 8.0, size=n)
        Q = np.triu(rng.uniform(-3.0, 3.0, size=(n, n)), k=1)
        bqp = ConstrainedBQP(r=r, Q_upper=Q, constraints=[LinearConstraint("slots", np.ones(n), 4.0, "le")])
        bf = exact_bruteforce_bqp(bqp)
        A_le, b_le = bqp.standard_le_matrix()
        out = guarded_lagrangian_probe(bqp.c_min, bqp.W_min_upper, 0.0, A_le, b_le, incumbent_x=bf["x_star"])
        return out["fixed"], float(out["dual_lb"])

    f1, lb1 = run_once()
    f2, lb2 = run_once()
    assert f1 == f2
    assert lb1 == lb2
