"""End-to-end integrity and invariant verification over the shipped benchmark archives
in data/runs/ and data/derived/ (Sec. 3.4, Sec. 4, Sec. 5-6; Table 2, Table 3,
Table 4; Online Supplement S1, S3, S4).

Verifies:
  1. SHA-256 digests, byte lengths, and JSONL record counts for every file in
     data/runs/manifest.json.
  2. Strict 20-level dynamic-range compliance (DR_q20 <= 20.0, 0 violations) across
     all shipped JSON and JSONL archives.
  3. Zero persistence error (p_err == 0.0) across all 10 guarded suites totaling
     246,973 certified binary fixings and 5,840 verification checks (Table 2, Table S1),
     plus unguarded naive baseline witness (31/352 errors across 19/30 instances).
  4. Zero valid dual-bound violations across all 150 K=8 polyhedral instances,
     all 100 dual-valid QCR / Eigen-OA instances (lambda_min(Q_c) >= 1e-7, 54/100
     iter-1 SDP tightening), and all multi-period / hardness-wall suites.
  5. Zero preprocessing budget leakage (t_total = t_prep + t_solve strictly enforced)
     and int64 / zero-NaN-Inf integrity of data/derived/dominicks_matrices.npz.

Exits 0 iff every archive invariant passes.
Usage: python -I experiments/checks/archive_invariants.py
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Iterator

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_runs_dir() -> Path:
    env_runs = os.environ.get("RUNS")
    return Path(env_runs).resolve() if env_runs else (REPO_ROOT / "data" / "runs")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _walk_scalars(obj: Any, prefix: str = "") -> Iterator[tuple[str, Any]]:
    if isinstance(obj, dict):
        for k, v in obj.items():
            nxt = f"{prefix}.{k}" if prefix else str(k)
            yield from _walk_scalars(v, nxt)
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            yield from _walk_scalars(v, f"{prefix}[{idx}]")
    else:
        yield prefix, obj


def check_manifest_integrity(runs_dir: Path) -> dict[str, int]:
    """Verify SHA-256 digests, byte sizes, and JSONL record counts in manifest.json."""
    manifest_path = runs_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest["files"]
    assert len(files) == int(manifest["n_files"])

    total_bytes = 0
    total_jsonl_records = 0
    for rel_path, meta in files.items():
        if rel_path.startswith("data/runs/"):
            full_path = runs_dir / rel_path.removeprefix("data/runs/")
        else:
            full_path = REPO_ROOT / rel_path
        assert full_path.is_file(), f"Missing manifest file: {rel_path}"
        n_bytes = full_path.stat().st_size
        assert n_bytes == int(meta["bytes"]), f"Byte mismatch for {rel_path}: {n_bytes} != {meta['bytes']}"
        digest = _sha256_file(full_path)
        assert digest == meta["sha256"], f"SHA-256 mismatch for {rel_path}"
        total_bytes += n_bytes

        if "records" in meta:
            with full_path.open("r", encoding="utf-8") as fh:
                n_rec = sum(1 for ln in fh if ln.strip())
            assert n_rec == int(meta["records"]), f"Record count mismatch for {rel_path}: {n_rec} != {meta['records']}"
            total_jsonl_records += n_rec

    assert total_bytes == int(manifest["total_bytes"])
    return {"n_files": len(files), "total_bytes": total_bytes, "jsonl_records": total_jsonl_records}


def check_dr_q20_and_finiteness(runs_dir: Path) -> dict[str, float]:
    """Verify DR_q20 <= 20.0 (0 violations) and zero NaN/Inf floats across all archives."""
    max_dr = 0.0
    n_dr_vals = 0
    n_nan_inf = 0

    for path in sorted(runs_dir.rglob("*")):
        if path.name == "manifest.json":
            continue
        if path.suffix == ".json":
            records = [json.loads(path.read_text(encoding="utf-8"))]
        elif path.suffix == ".jsonl":
            with path.open("r", encoding="utf-8") as fh:
                records = [json.loads(ln) for ln in fh if ln.strip()]
        else:
            continue

        for rec in records:
            for key_path, val in _walk_scalars(rec):
                if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
                    n_nan_inf += 1
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    leaf = key_path.split(".")[-1].lower()
                    if "dr_q20" in leaf and not leaf.endswith("_n_values"):
                        fval = float(val)
                        assert fval <= 20.0 + 1e-9, f"DR_q20 > 20.0 in {path.name}:{key_path} = {fval}"
                        max_dr = max(max_dr, fval)
                        n_dr_vals += 1

    assert n_nan_inf == 0, f"Found {n_nan_inf} NaN/Inf values in data/runs/."
    assert n_dr_vals > 0 and max_dr <= 20.0 + 1e-9

    track = json.loads((runs_dir / "summary" / "track_summary.json").read_text(encoding="utf-8"))
    dr_meta = track["dr_q20_max"]
    assert dr_meta["dr_q20_ok"] is True
    assert int(dr_meta["violations_count"]) == 0
    assert float(dr_meta["global_max_dr_q20"]) <= 20.0 + 1e-9
    return {"n_dr_vals": float(n_dr_vals), "max_dr_q20": max_dr}


def check_persistence_ledger(runs_dir: Path) -> dict[str, int]:
    """Verify p_err == 0 across 246,973 certified bits / 5,840 checks (Table 2, Table S1)."""
    ps = json.loads((runs_dir / "persistence_audit" / "summary.json").read_text(encoding="utf-8"))
    track = json.loads((runs_dir / "summary" / "track_summary.json").read_text(encoding="utf-8"))

    naive = ps["metrics"]["naive_baseline"]
    assert int(naive["certified_bits"]) == 352
    assert int(naive["errors"]) == 31
    assert int(naive["failed_instances"]) == 19
    assert int(naive["n_instances"]) == 30

    suites = ps["metrics"]["suites"]
    assert len(suites) == 10
    total_bits = sum(int(s["certified_bits"]) for s in suites)
    total_checks = sum(int(s["checks"]) for s in suites)
    total_errors = sum(int(s["errors"]) for s in suites)

    assert total_bits == 246_973, f"Expected 246,973 certified bits, got {total_bits}"
    assert total_checks == 5_840, f"Expected 5,840 checks, got {total_checks}"
    assert total_errors == 0, f"Expected 0 persistence errors, got {total_errors}"

    # Cross-check against consolidated track_summary.json totals.
    pt = track["persistence_totals"]
    assert int(pt["guarded_bits_verified"]) == total_bits
    assert int(pt["guarded_checks_total"]) == total_checks
    assert int(pt["guarded_errors_total"]) == 0
    assert float(pt["guarded_p_err"]) == 0.0

    # Independently verify zero guarded errors inside multi_encoding_bridge.jsonl (3,940 checks).
    bridge_path = runs_dir / "persistence_audit" / "multi_encoding_bridge.jsonl"
    bridge_checked = 0
    with bridge_path.open("r", encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            rec = json.loads(ln)
            for key_path, val in _walk_scalars(rec.get("res", {})):
                leaf = key_path.split(".")[-1]
                if leaf in ("p_err_count", "errors_vs_opt", "oracle_errors") and val is not None:
                    assert int(val) == 0, f"Guarded persistence error in {rec.get('key')}:{key_path} = {val}"
                    bridge_checked += 1
    assert bridge_checked > 0

    aa = json.loads((runs_dir / "windowed_tournament" / "anytime_and_ablation.json").read_text(encoding="utf-8"))
    assert aa["invariants"]["stage1_persistence_zero_errors"] is True
    assert float(aa["invariants"]["stage1_persistence_max_p_err"]) == 0.0
    assert int(aa["invariants"]["stage1_persistence_audited_count"]) == 44

    return {"certified_bits": total_bits, "checks": total_checks, "errors": total_errors}


def check_dual_bounds_and_qcr(runs_dir: Path) -> dict[str, int]:
    """Verify 0 valid dual-bound violations across K=8 polyhedral crossover (150 inst.),
    dual-valid QCR / Eigen-OA (100 inst.), and summary invariant ledgers.
    """
    runs_path = runs_dir / "polyhedral_crossover" / "k8_and_qcr_runs.jsonl"
    n_k8 = 0
    n_qcr = 0
    n_oa_broke = 0
    n_cb_potts_invalid = 0

    with runs_path.open("r", encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            rec = json.loads(ln)
            blk = rec.get("block")
            if blk == "k8_crossover":
                n_k8 += 1
                flags = rec.get("bound_viol_flags", {})
                for relax_name, flagged in flags.items():
                    assert not flagged, f"Dual-bound violation in K=8 {rec['key']} ({relax_name})"
                if rec.get("kernel") == "potts_clash" and rec.get("cb_invalid_bound"):
                    n_cb_potts_invalid += 1
            elif blk in ("qcr_track01", "qcr_track04"):
                n_qcr += 1
                assert rec["sdp_bound_violated"] is False
                assert float(rec["qcr_min_eig_Qc"]) >= 1e-7 - 1e-12
                assert float(rec["sdp_bound_profit"]) >= float(rec["best_ref"]) - 1e-4
                assert float(rec["qcr_dual_bound_profit"]) >= float(rec["best_ref"]) - 1e-4
                if rec.get("oa_broke_sdp_at_iter1"):
                    n_oa_broke += 1

    assert n_k8 == 150 and n_cb_potts_invalid == 60
    assert n_qcr == 100 and n_oa_broke == 54

    # Cross-check summary invariant blocks across polyhedral, multiperiod, and master summary.
    k8_sum = json.loads((runs_dir / "polyhedral_crossover" / "k8_and_qcr_summary.json").read_text(encoding="utf-8"))
    mp_sum = json.loads((runs_dir / "multiperiod_rlt1" / "nbb_and_rlt1_summary.json").read_text(encoding="utf-8"))
    track = json.loads((runs_dir / "summary" / "track_summary.json").read_text(encoding="utf-8"))

    assert int(k8_sum["invariants"]["k8_dual_bound_violations"]) == 0
    assert int(k8_sum["invariants"]["qcr_sdp_bound_violations"]) == 0
    assert int(k8_sum["invariants"]["wall_dual_bound_violations"]) == 0
    assert int(mp_sum["invariants_audit"]["total_dual_bound_violations"]) == 0
    assert int(track["invariants"]["dual_bound_violations"]) == 0
    assert int(track["invariants"]["qcr_sdp_bound_violations"]) == 0
    return {"n_k8": n_k8, "n_qcr": n_qcr, "n_oa_broke": n_oa_broke}


def check_budget_leakage_and_derived_matrices(runs_dir: Path) -> dict[str, int]:
    """Verify 0 preprocessing budget leakage and int64/finite integrity of derived matrices."""
    aa = json.loads((runs_dir / "windowed_tournament" / "anytime_and_ablation.json").read_text(encoding="utf-8"))
    track = json.loads((runs_dir / "summary" / "track_summary.json").read_text(encoding="utf-8"))

    assert aa["invariants"]["prep_budget_deducted_strictly"] is True
    assert int(aa["invariants"]["prep_leakage_violations"]) == 0
    assert aa["invariants"]["zero_prep_leakage"] is True
    assert int(aa["invariants"]["jsonl_nan_inf_count"]) == 0
    assert int(aa["invariants"]["jsonl_error_records"]) == 0

    inv = track["invariants"]
    assert int(inv["prep_budget_leakage_violations"]) == 0
    budget_points = int(inv["prep_budget_points_checked"])
    assert budget_points == 376

    # Verify derived Dominick's Beer elasticity matrices (int64 UPCs, zero NaN/Inf).
    npz_path = REPO_ROOT / "data" / "derived" / "dominicks_matrices.npz"
    with np.load(npz_path) as z:
        for M in (50, 75, 100):
            upcs = z[f"M{M}_upcs"]
            assert upcs.dtype == np.int64 and upcs.shape == (M,)
            assert bool(np.all(upcs > 0)) and len(np.unique(upcs)) == M
            beta = z[f"M{M}_beta_ridge"]
            assert beta.shape == (M, M) and bool(np.all(np.isfinite(beta)))
            for suffix in ("p_reg", "base_demand", "raw_margin_pct"):
                arr = z[f"M{M}_{suffix}"]
                assert arr.shape == (M,) and bool(np.all(np.isfinite(arr)))

    return {"budget_points": budget_points, "leakage_violations": 0}


def main() -> None:
    runs_dir = _resolve_runs_dir()
    m_res = check_manifest_integrity(runs_dir)
    dr_res = check_dr_q20_and_finiteness(runs_dir)
    p_res = check_persistence_ledger(runs_dir)
    d_res = check_dual_bounds_and_qcr(runs_dir)
    b_res = check_budget_leakage_and_derived_matrices(runs_dir)

    print("Archive Invariants and Integrity Verification (data/runs/ & data/derived/)")
    print("-" * 82)
    print(
        f"[PASS] Manifest SHA-256 : {m_res['n_files']} files, {m_res['total_bytes']:,} bytes, "
        f"{m_res['jsonl_records']:,} JSONL records verified"
    )
    print(
        f"[PASS] Quantization DR  : {int(dr_res['n_dr_vals']):,} DR_q20 fields checked, "
        f"max={dr_res['max_dr_q20']:.2f} <= 20.00 (0 NaN/Inf)"
    )
    print(
        f"[PASS] Persistence p_err: {p_res['certified_bits']:,} certified bits / "
        f"{p_res['checks']:,} checks, errors={p_res['errors']} (p_err=0.00%; naive 31/352)"
    )
    print(
        f"[PASS] Dual Bounds/QCR  : 0 violations across {d_res['n_k8']} K=8 + {d_res['n_qcr']} QCR "
        f"instances (Eigen-OA iter-1 tightening: {d_res['n_oa_broke']}/{d_res['n_qcr']})"
    )
    print(
        f"[PASS] Budget & Derived : {b_res['leakage_violations']}/{b_res['budget_points']} prep-budget "
        f"leakage violations; dominicks_matrices.npz int64 & finite"
    )


if __name__ == "__main__":
    main()
