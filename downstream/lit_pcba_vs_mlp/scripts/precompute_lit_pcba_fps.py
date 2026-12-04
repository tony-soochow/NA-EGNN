#!/usr/bin/env python3
"""Precompute Morgan FP from LIT-PCBA SMILES (parallel, no 3D)."""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm.auto import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from lit_pcba_vs_dataset import (  # noqa: E402
    collect_smiles_labels,
    load_fp_cache,
    save_fp_cache,
    _fp_key,
)
from ligand_fp import morgan_from_smiles  # noqa: E402


def _one(smi: str, n_bits: int) -> tuple[str, "object"]:
    import numpy as np

    return smi, morgan_from_smiles(smi, n_bits=n_bits)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "lit_pcba_ave",
    )
    parser.add_argument(
        "--targets-file",
        type=Path,
        default=PROJECT_ROOT / "data" / "targets_all.txt",
    )
    parser.add_argument("--targets", default="")
    parser.add_argument("--split", default="full", choices=("full", "train", "val"))
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "data" / "fp_cache")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--n-bits", type=int, default=2048)
    args = parser.parse_args()

    if args.targets.strip():
        targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    else:
        targets = [
            ln.strip()
            for ln in args.targets_file.read_text().splitlines()
            if ln.strip() and not ln.startswith("#")
        ]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for target in targets:
        cache_path = args.out_dir / f"{target}_{args.split}.npz"
        cache = load_fp_cache(cache_path)
        rows = collect_smiles_labels(args.data_root, target, split=args.split, max_per_class=0)
        pending = [_fp_key(smi) for smi, _, _ in rows if _fp_key(smi) not in cache]
        pending = list(dict.fromkeys(pending))
        if not pending:
            print(f"[OK] {target}: {len(cache)} cached")
            continue

        if args.workers <= 1:
            for smi in tqdm(pending, desc=target):
                cache[smi] = morgan_from_smiles(smi, n_bits=args.n_bits)
        else:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(_one, smi, args.n_bits) for smi in pending]
                for i, fut in enumerate(
                    tqdm(as_completed(futures), total=len(futures), desc=target),
                    start=1,
                ):
                    smi, fp = fut.result()
                    cache[smi] = fp
                    if i % 500 == 0:
                        save_fp_cache(cache_path, cache)
        save_fp_cache(cache_path, cache)
        print(f"[OK] {target}: {len(cache)} fingerprints -> {cache_path.name}", flush=True)


if __name__ == "__main__":
    main()
