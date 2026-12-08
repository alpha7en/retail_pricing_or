"""Upstream dataset catalog, download helper, and SHA-256 verifier for raw POS
and external benchmark archives (`data/raw/`, gitignored).

All paper tables, figures, and analytical checks run directly from the shipped
aggregate outputs in `data/runs/` and derived matrices in `data/derived/`
without running this script. Use this script only to fetch or verify the five
raw upstream datasets needed for full regeneration from scratch.

Usage:
    python -I experiments/fetch_data.py --help
    python -I experiments/fetch_data.py --list
    python -I experiments/fetch_data.py --verify
    python -I experiments/fetch_data.py --dataset zenodo --download
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DIR = REPO_ROOT / "data" / "raw"

DATASETS: dict[str, dict[str, Any]] = {
    "dominicks": {
        "name": "Dominick's Finer Foods (Beer, Canned Soup, Orange Juice, Canned Tuna)",
        "identifier": "Chicago Booth Kilts Center (https://www.chicagobooth.edu/research/kilts/datasets/dominicks)",
        "license": "Kilts Center academic/non-commercial; HF CSO mirror CC BY-NC 4.0; CRAN bayesm GPL (>= 2) offline export",
        "manual_instructions": (
            "Download wber.zip (extract wber.csv) and upcber.csv from the Kilts Center Dominick's page; "
            "download wcso.csv and upccso.csv from https://huggingface.co/datasets/qbz506/dreamprice-dominicks-cso; "
            "export orangeJuice.rda -> wojc_bayesm.csv and tuna.rda -> wtna_bayesm.csv from CRAN bayesm v3.1-7."
        ),
        "files": [
            {
                "relpath": "dominicks/wber.csv",
                "bytes": 271259695,
                "sha256": "d5d907c713e1de6822c88061016b60efe6c7160167dd05e5c189953f353a4c28",
                "url": None,
            },
            {
                "relpath": "dominicks/upcber.csv",
                "bytes": 40548,
                "sha256": "663057325fcdf48c0e4f6a3dc5c5d473be96287cff5030ab034de3389271ca5a",
                "url": "https://www.chicagobooth.edu/-/media/enterprise/centers/kilts/datasets/dominicks-dataset/upc_csv-files/upcber.csv",
            },
            {
                "relpath": "dominicks/wcso.csv",
                "bytes": 18266846,
                "sha256": "a7d1802fd69babcb5c446fefd7789ec171effcecba8d38128e196f181f52527e",
                "url": None,
            },
            {
                "relpath": "dominicks/upccso.csv",
                "bytes": 22668,
                "sha256": "2ceb8f8177ab18222093ea280b5eb451ded8243bbf9178162a670d1b130791df",
                "url": None,
            },
            {
                "relpath": "dominicks/wojc_bayesm.csv",
                "bytes": 17292814,
                "sha256": "f93c9f4a7dbd82b20e00f289a9c827182464f33f711307af08701d1b712cc8aa",
                "url": None,
            },
            {
                "relpath": "dominicks/wtna_bayesm.csv",
                "bytes": 94796,
                "sha256": "748d3b274c8e0d59389f4efbb0f6fc76cab92b7e59de1f239638ff639a8ab884",
                "url": None,
            },
        ],
    },
    "dunnhumby": {
        "name": "dunnhumby — Breakfast at the Frat (156-week POS panel)",
        "identifier": "https://www.dunnhumby.com/source-files/",
        "license": "dunnhumby Limited academic / non-commercial terms (no raw redistribution)",
        "manual_instructions": (
            "Obtain Breakfast_at_the_Frat.xlsx directly from https://www.dunnhumby.com/source-files/ "
            "under dunnhumby academic terms and place it at data/raw/dunnhumby_breakfast/Breakfast_at_the_Frat.xlsx."
        ),
        "files": [
            {
                "relpath": "dunnhumby_breakfast/Breakfast_at_the_Frat.xlsx",
                "bytes": 34051636,
                "sha256": "5c62464459204d6d5eea03f10cc1aca4ccaf319596a995fa54c57397b473cf1f",
                "url": None,
            },
        ],
    },
    "uci": {
        "name": "UCI Online Retail (ID #352)",
        "identifier": "https://doi.org/10.24432/C5BW33",
        "license": "CC BY 4.0",
        "manual_instructions": (
            "Download Online Retail.xlsx from https://archive.ics.uci.edu/dataset/352/online+retail "
            "and place it at data/raw/uci_online_retail/online_retail.xlsx."
        ),
        "files": [
            {
                "relpath": "uci_online_retail/online_retail.xlsx",
                "bytes": 23715344,
                "sha256": "43465a06f2ccf7c8b5bd2892bc7defb52f97487934fe93b16ae4c3936424676d",
                "url": None,
            },
        ],
    },
    "zenodo": {
        "name": "Cross-Elastic Pricing Benchmark Archive (Perez-Castillo & Lorente, CT_10 / SA_50 / MA_500)",
        "identifier": "https://doi.org/10.5281/zenodo.17204960",
        "license": "CC BY 4.0",
        "manual_instructions": (
            "Download qap_dataset.zip from https://zenodo.org/records/17204960 "
            "into data/raw/zenodo_perez2026/qap_dataset.zip (or pass --dataset zenodo --download)."
        ),
        "files": [
            {
                "relpath": "zenodo_perez2026/qap_dataset.zip",
                "bytes": 64250852,
                "sha256": "40b3a15f4178db3739edd96b2d46255659e3628d2c755d85445e324e99665331",
                "url": "https://zenodo.org/api/records/17204960/files/qap_dataset.zip/content",
            },
        ],
    },
    "durham": {
        "name": "Durham Promotion Cannibalization Archive (Mirkarimi & Chancellor 2024)",
        "identifier": "https://doi.org/10.15128/r2j6731386t",
        "license": "CC BY 4.0",
        "manual_instructions": (
            "Download the full archive from https://doi.org/10.15128/r2j6731386t "
            "and place it at data/raw/durham_mirkarimi/durham_mirkarimi_2024.zip."
        ),
        "files": [
            {
                "relpath": "durham_mirkarimi/durham_mirkarimi_2024.zip",
                "bytes": 313808063,
                "sha256": "1f1f2f5d2e07c420057e066b500edf234c02048b7563349777d4e0ed90aedcf6",
                "url": "https://collections.durham.ac.uk/downloads/r2j6731386t",
            },
        ],
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _selected_keys(dataset: str) -> list[str]:
    return list(DATASETS.keys()) if dataset == "all" else [dataset]


def list_catalog(dataset: str) -> None:
    for key in _selected_keys(dataset):
        meta = DATASETS[key]
        print(f"[{key}] {meta['name']}")
        print(f"  Source  : {meta['identifier']}")
        print(f"  License : {meta['license']}")
        print(f"  Steps   : {meta['manual_instructions']}")
        for f in meta["files"]:
            mode = "direct-url" if f["url"] else "manual"
            print(f"  File    : data/raw/{f['relpath']} ({f['bytes']:,} B, {mode})")
            print(f"            sha256={f['sha256']}")
        print()


def verify_raw(raw_dir: Path, dataset: str) -> int:
    missing = 0
    mismatched = 0
    verified = 0
    for key in _selected_keys(dataset):
        for f in DATASETS[key]["files"]:
            target = raw_dir / f["relpath"]
            if not target.is_file():
                print(f"MISSING  {target}")
                missing += 1
                continue
            got_size = target.stat().st_size
            got_sha = sha256_file(target)
            if got_size != f["bytes"] or got_sha != f["sha256"]:
                print(
                    f"MISMATCH {target}: bytes={got_size} (expected {f['bytes']}), "
                    f"sha256={got_sha} (expected {f['sha256']})"
                )
                mismatched += 1
            else:
                print(f"OK       {target} ({got_size:,} B)")
                verified += 1
    print(f"\nSummary: {verified} verified, {missing} missing, {mismatched} mismatched.")
    return 0 if (missing == 0 and mismatched == 0) else 1


def download_datasets(raw_dir: Path, dataset: str) -> int:
    rc = 0
    for key in _selected_keys(dataset):
        meta = DATASETS[key]
        manual_needed = False
        for f in meta["files"]:
            target = raw_dir / f["relpath"]
            if target.is_file() and sha256_file(target) == f["sha256"]:
                print(f"SKIP     {target} (already present and SHA-256 verified)")
                continue
            if not f["url"]:
                manual_needed = True
                print(f"MANUAL   {target} (no unauthenticated direct URL)")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            print(f"FETCH    {f['url']} -> {target}")
            req = urllib.request.Request(
                f["url"], headers={"User-Agent": "retail-pricing-or/1.0"}
            )
            tmp = target.with_suffix(target.suffix + ".part")
            with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
                while True:
                    buf = resp.read(1 << 18)
                    if not buf:
                        break
                    out.write(buf)
            got_sha = sha256_file(tmp)
            if got_sha != f["sha256"]:
                tmp.unlink(missing_ok=True)
                print(
                    f"ERROR    SHA-256 mismatch for {target}: got {got_sha}, expected {f['sha256']}",
                    file=sys.stderr,
                )
                rc = 1
                continue
            tmp.replace(target)
            print(f"OK       {target} (SHA-256 verified)")
        if manual_needed:
            print(f"NOTE [{key}]: {meta['manual_instructions']}")
    return rc


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--dataset",
        choices=["all", *DATASETS.keys()],
        default="all",
        help="Dataset family to inspect, verify, or download (default: all).",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Target directory for raw upstream archives (default: data/raw).",
    )
    ap.add_argument(
        "--list",
        action="store_true",
        help="Print upstream URLs, DOIs, licenses, and SHA-256 checksums.",
    )
    ap.add_argument(
        "--verify",
        action="store_true",
        help="Verify SHA-256 checksums of downloaded files in --out-dir.",
    )
    ap.add_argument(
        "--download",
        action="store_true",
        help="Download direct-URL archives into --out-dir and verify SHA-256.",
    )
    args = ap.parse_args()

    if not (args.list or args.verify or args.download):
        list_catalog(args.dataset)
        return
    if args.list:
        list_catalog(args.dataset)
    if args.download:
        rc = download_datasets(args.out_dir, args.dataset)
        if rc != 0:
            sys.exit(rc)
    if args.verify:
        sys.exit(verify_raw(args.out_dir, args.dataset))


if __name__ == "__main__":
    main()
