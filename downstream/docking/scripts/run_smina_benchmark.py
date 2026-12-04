#!/usr/bin/env python3
"""Full smina docking benchmark on public binding-site / redocking datasets."""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

DOCKING_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = DOCKING_ROOT.parents[1]
BENCH_ROOT = DOCKING_ROOT / "data" / "external" / "p2rank-datasets"

sys.path.insert(0, str(DOCKING_ROOT / "src"))

from dataset_registry import default_registry, resolve_datasets  # noqa: E402
from dock_proxy import center_distance, ligand_centroid  # noqa: E402
from dock_smina import run_smina_docking, smina_available  # noqa: E402
from metrics import summarize_all  # noqa: E402
from pocket_baselines import (  # noqa: E402
    BASELINE_NAMES,
    PRED_CSV_METHOD_NAMES,
    build_all_boxes,
    load_binding,
    load_chen_apo_manifest,
)
from pocket_box import PocketBox  # noqa: E402

def external_baseline_pred_root() -> Path:
    """Optional CSVs for published pocket baselines (not shipped with this repo)."""
    if env := os.environ.get("NA_EGNN_EXTERNAL_BASELINE_PRED_DIR"):
        return Path(env)
    return REPO_ROOT / "All_baselines" / "benchmarks" / "baselines" / "predictions"


def vn_egnn_predictions_root() -> Path | None:
    """Optional VN-EGNN pocket CSV root for ``vnegnn_vn`` method (paper comparison)."""
    if env := os.environ.get("NA_EGNN_VN_EGNN_PRED_DIR"):
        return Path(env)
    return None


def load_manifest(path: Path | None) -> dict | None:
    if path is None:
        return None
    return load_chen_apo_manifest(path)


def load_predictions(path: Path | None) -> pd.DataFrame:
    if path is None or not path.is_file():
        return pd.DataFrame()
    return pd.read_csv(path)


def load_extra_pred_tables(dataset: str) -> dict[str, pd.DataFrame]:
    """Load external baseline pocket CSVs when available (astex / chen_apo / casf2016)."""
    out: dict[str, pd.DataFrame] = {}
    if dataset not in ("astex", "chen_apo", "casf2016"):
        return out
    root = external_baseline_pred_root()
    for method in PRED_CSV_METHOD_NAMES:
        path = root / method / dataset / "predictions.csv"
        df = load_predictions(path)
        if not df.empty:
            out[method] = df
    return out


def parse_methods(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return BASELINE_NAMES + PRED_CSV_METHOD_NAMES
    return tuple(m.strip() for m in raw.split(",") if m.strip())


def _dock_one_job(job: Dict[str, Any]) -> Tuple[Optional[dict], Optional[str]]:
    """Worker: run one (protein, method) smina job."""
    try:
        conf = job.get("pocket_confidence")
        box = PocketBox(
            method=job["method"],
            protein_id=job["protein_id"],
            center=np.asarray(job["box_center"], dtype=float),
            size=tuple(float(x) for x in job["box_size"]),
            confidence=None if conf is None else float(conf),
        )
        rmsd, affinity, _ = run_smina_docking(
            protein_pdb=Path(job["protein_pdb"]),
            raw_dir=Path(job["raw_dir"]),
            protein_id=job["protein_id"],
            dataset=job["dataset"],
            box=box,
            p2rank_root=Path(job["p2rank_root"]),
            manifest=job["manifest"],
            exhaustiveness=job["exhaustiveness"],
            num_modes=job["num_modes"],
            cpu=job["cpu"],
            ligand_reference_center=np.asarray(job["gt_center"], dtype=float),
            randomize_ligand=False,
        )
        lig_cent = np.asarray(job["lig_centroid"], dtype=float)
        return (
            {
                "dataset": job["dataset"],
                "protein_id": job["protein_id"],
                "method": job["method"],
                "engine": "smina",
                "rmsd": rmsd,
                "rmsd_proxy": rmsd,
                "vina_score": affinity,
                "center_error": center_distance(box.center, job["gt_center"]),
                "box_hit": box.contains_point(lig_cent),
                "pocket_confidence": box.confidence,
            },
            None,
        )
    except Exception as exc:
        return None, f"{job['dataset']}/{job['protein_id']}/{job['method']}: {exc}"


def main() -> None:
    registry = default_registry(REPO_ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        default="public",
        help=(
            "Dataset id, comma-separated list, or alias: "
            f"public ({', '.join(registry[k].name for k in registry if k in ('astex', 'casf2016', 'coach420', 'holo4k', 'pdbbind2020'))}), "
            "both (astex+chen_apo), or one of "
            f"{sorted(registry)}"
        ),
    )
    parser.add_argument(
        "--p2rank-root",
        type=Path,
        default=BENCH_ROOT / "external" / "p2rank-datasets",
    )
    parser.add_argument("--output-dir", type=Path, default=DOCKING_ROOT / "results" / "smina")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Limit complexes per dataset (recommended for holo4k/pdbbind2020)",
    )
    parser.add_argument(
        "--methods",
        default="",
        help=(
            "Comma-separated pocket methods (default: classic + external CSV baselines if present). "
            f"Classic: {', '.join(BASELINE_NAMES)}. Extra: {', '.join(PRED_CSV_METHOD_NAMES)}"
        ),
    )
    parser.add_argument("--exhaustiveness", type=int, default=16)
    parser.add_argument("--num-modes", type=int, default=9)
    parser.add_argument(
        "--workers",
        type=int,
        default=10,
        help="Parallel smina jobs (each job uses --cpu threads)",
    )
    parser.add_argument(
        "--cpu",
        type=int,
        default=2,
        help="CPU threads per smina process",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Merge new rows into existing per-dataset docking_results.csv (replace same method rows)",
    )
    args = parser.parse_args()

    if not smina_available():
        raise SystemExit(
            "smina and/or obabel not found. Install both and ensure they are on PATH, "
            "or set SMINA_BIN / OBABEL_BIN (see downstream/README.md)."
        )

    methods = parse_methods(args.methods)
    names = [s.strip() for s in args.dataset.split(",") if s.strip()]
    datasets = resolve_datasets(names, REPO_ROOT)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []

    for ds in datasets:
        manifest = load_manifest(ds.manifest)
        naegnn_df = load_predictions(ds.naegnn_predictions)
        vn_root = vn_egnn_predictions_root()
        vn_df = (
            load_predictions(vn_root / ds.name / "predictions.csv")
            if vn_root is not None
            else pd.DataFrame()
        )
        extra_preds = load_extra_pred_tables(ds.name)
        proteins = ds.list_proteins(max_samples=args.max_samples)
        ds_manifest = manifest if ds.name == "chen_apo" else None

        jobs: List[Dict[str, Any]] = []
        for pid in proteins:
            raw_dir = ds.raw_dir / pid
            try:
                binding = load_binding(raw_dir / "binding.npz")
                gt_center = np.asarray(binding["binding_site_centers"], dtype=float)
                if gt_center.ndim == 2:
                    gt_center = gt_center[0]
                if np.isnan(gt_center).any():
                    gt_center = ligand_centroid(
                        np.asarray(binding["ligand_coords"], dtype=float)
                    )
                lig_cent = ligand_centroid(
                    np.asarray(binding["ligand_coords"], dtype=float)
                )
                boxes = build_all_boxes(
                    protein_id=pid,
                    binding=binding,
                    dataset=ds.name,
                    p2rank_root=args.p2rank_root,
                    naegnn_predictions=naegnn_df,
                    vn_egnn_predictions=vn_df if not vn_df.empty else None,
                    methods=methods,
                    manifest=ds_manifest,
                    extra_pred_tables=extra_preds,
                )
            except Exception as exc:
                print(f"[WARN] {pid} box build: {exc}")
                continue

            for method, box in boxes.items():
                jobs.append(
                    {
                        "dataset": ds.name,
                        "protein_id": pid,
                        "method": method,
                        "protein_pdb": str(raw_dir / "protein.pdb"),
                        "raw_dir": str(raw_dir),
                        "p2rank_root": str(args.p2rank_root),
                        "manifest": ds_manifest,
                        "box_center": np.asarray(box.center, dtype=float).tolist(),
                        "box_size": list(box.size),
                        "pocket_confidence": float(box.confidence),
                        "gt_center": np.asarray(gt_center, dtype=float).tolist(),
                        "lig_centroid": np.asarray(lig_cent, dtype=float).tolist(),
                        "exhaustiveness": args.exhaustiveness,
                        "num_modes": args.num_modes,
                        "cpu": args.cpu,
                    }
                )

        print(
            f"=== {ds.name}: {len(proteins)} complexes, {len(jobs)} jobs — "
            f"workers={args.workers}, cpu/job={args.cpu}, "
            f"methods={','.join(methods)}, extra_csv={list(extra_preds)} ===",
            flush=True,
        )

        ds_rows: list[dict] = []
        done = 0
        workers = max(1, int(args.workers))
        if workers == 1:
            for job in jobs:
                row, err = _dock_one_job(job)
                done += 1
                if err:
                    print(f"[WARN] {err}", flush=True)
                elif row is not None:
                    ds_rows.append(row)
                if done % 20 == 0 or done == len(jobs):
                    print(f"  {done}/{len(jobs)} jobs done", flush=True)
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futs = {pool.submit(_dock_one_job, job): job for job in jobs}
                for fut in as_completed(futs):
                    row, err = fut.result()
                    done += 1
                    if err:
                        print(f"[WARN] {err}", flush=True)
                    elif row is not None:
                        ds_rows.append(row)
                    if done % 20 == 0 or done == len(jobs):
                        print(f"  {done}/{len(jobs)} jobs done", flush=True)

        all_rows.extend(ds_rows)
        if ds_rows:
            df = pd.DataFrame(ds_rows)
            out_dir = args.output_dir / ds.name
            out_dir.mkdir(parents=True, exist_ok=True)
            out_csv = out_dir / "docking_results.csv"
            if args.append and out_csv.is_file():
                prev = pd.read_csv(out_csv)
                keys = ["protein_id", "method"]
                prev = prev[
                    ~prev[keys].apply(tuple, axis=1).isin(df[keys].apply(tuple, axis=1))
                ]
                df = pd.concat([prev, df], ignore_index=True)
            df.to_csv(out_csv, index=False)
            summary = summarize_all(df)
            summary.to_csv(out_dir / "docking_summary.csv", index=False)
            print(summary.to_string(index=False), flush=True)

    if all_rows:
        pd.DataFrame(all_rows).to_csv(args.output_dir / "docking_results_all.csv", index=False)
        summarize_all(pd.DataFrame(all_rows)).to_csv(
            args.output_dir / "docking_summary_all.csv", index=False
        )


if __name__ == "__main__":
    main()
