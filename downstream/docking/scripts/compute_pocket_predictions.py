#!/usr/bin/env python3
"""Run Fpocket / P2Rank on dataset proteins and cache pocket predictions."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

DOCKING_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = DOCKING_ROOT.parents[1]

sys.path.insert(0, str(DOCKING_ROOT / "src"))

from dataset_registry import default_registry, resolve_datasets  # noqa: E402

def _tool(env_key: str, which_name: str) -> Path | None:
    raw = os.environ.get(env_key)
    if raw and Path(raw).is_file():
        return Path(raw)
    w = shutil.which(which_name)
    return Path(w) if w else None


DEFAULT_FPOCKET = _tool("FPOCKET_BIN", "fpocket")
DEFAULT_P2RANK = _tool("P2RANK_BIN", "prank")
DEFAULT_JAVA_HOME = Path(os.environ["JAVA_HOME"]) if os.environ.get("JAVA_HOME") else None


def _run_fpocket(
    protein_pdb: Path,
    stem: str,
    fpocket_bin: Path,
    out_root: Path,
) -> Path:
    """Run fpocket; return path to top pocket atm pdb (pocket1 or pocket0)."""
    dst_out = out_root / f"{stem}_out"
    dst_pocket = dst_out / "pockets" / "pocket1_atm.pdb"
    alt_pocket = dst_out / "pockets" / "pocket0_atm.pdb"
    if dst_pocket.is_file() or alt_pocket.is_file():
        return dst_pocket if dst_pocket.is_file() else alt_pocket

    work = out_root / "_work" / stem
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    staged = work / f"{stem}.pdb"
    shutil.copy2(protein_pdb, staged)

    proc = subprocess.run(
        [str(fpocket_bin), "-f", staged.name],
        cwd=work,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"fpocket failed for {protein_pdb}:\n{proc.stderr[-500:]}")

    src_out = work / f"{stem}_out"
    if not src_out.is_dir():
        raise FileNotFoundError(f"fpocket output missing: {src_out}")

    if dst_out.exists():
        shutil.rmtree(dst_out)
    shutil.move(str(src_out), str(dst_out))
    shutil.rmtree(work, ignore_errors=True)

    if dst_pocket.is_file():
        return dst_pocket
    if alt_pocket.is_file():
        return alt_pocket
    raise FileNotFoundError(f"No pocket0/1 in {dst_out / 'pockets'}")


def _fpocket_worker(args: tuple) -> tuple[str, str]:
    pid, protein_pdb, fpocket_bin, out_root = args
    try:
        pocket = _run_fpocket(
            Path(protein_pdb), pid.lower(), Path(fpocket_bin), Path(out_root)
        )
        return pid, f"ok:{pocket}"
    except Exception as exc:
        return pid, f"err:{exc}"


def _fpocket_done(out_root: Path, pid: str) -> bool:
    stem = pid.lower()
    out_dir = out_root / f"{stem}_out" / "pockets"
    return (out_dir / "pocket1_atm.pdb").is_file() or (out_dir / "pocket0_atm.pdb").is_file()


def _p2rank_done(out_root: Path, pid: str) -> bool:
    stem = pid.lower() if len(pid) == 4 else pid
    return (out_root / f"{stem}.pdb_predictions.csv").is_file()


def run_fpocket_batch(
    proteins: list[tuple[str, Path]],
    out_root: Path,
    fpocket_bin: Path,
    workers: int,
    skip_existing: bool = False,
) -> None:
    out_root.mkdir(parents=True, exist_ok=True)
    if skip_existing:
        proteins = [(pid, pdb) for pid, pdb in proteins if not _fpocket_done(out_root, pid)]
        print(f"  fpocket pending: {len(proteins)}")
    if not proteins:
        print("Fpocket: all cached")
        return
    tasks = [(pid, str(pdb), str(fpocket_bin), str(out_root)) for pid, pdb in proteins]
    ok = err = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_fpocket_worker, t) for t in tasks]
        for i, fut in enumerate(as_completed(futures), 1):
            pid, status = fut.result()
            if status.startswith("ok:"):
                ok += 1
            else:
                err += 1
                print(f"[fpocket ERR] {pid}: {status[4:]}")
            if i % 20 == 0 or i == len(futures):
                print(f"  fpocket {i}/{len(futures)} (ok={ok}, err={err})")
    print(f"Fpocket done: {ok} ok, {err} failed -> {out_root}")


def run_p2rank_batch(
    proteins: list[tuple[str, Path]],
    struct_dir: Path,
    out_root: Path,
    prank_bin: Path,
    java_home: Path,
    dataset_name: str,
    skip_existing: bool = False,
) -> None:
    struct_dir.mkdir(parents=True, exist_ok=True)
    out_root.mkdir(parents=True, exist_ok=True)

    if skip_existing:
        proteins = [(pid, pdb) for pid, pdb in proteins if not _p2rank_done(out_root, pid)]
        print(f"  p2rank pending: {len(proteins)}")
    if not proteins:
        print("P2Rank: all cached")
        return

    for pid, pdb in proteins:
        # Use lowercase PDB code for CASF; keep chain suffix for pdbbind/holo4k ids.
        stem = pid.lower() if len(pid) == 4 else pid
        link = struct_dir / f"{stem}.pdb"
        if not link.is_file():
            shutil.copy2(pdb, link)

    ds_path = struct_dir.parent / f"{dataset_name}.ds"
    ds_lines = [f"structures/{p.name}" for p in sorted(struct_dir.glob("*.pdb"))]
    ds_path.write_text("\n".join(ds_lines) + "\n")

    pred_dir = out_root / "_batch"
    if pred_dir.exists():
        shutil.rmtree(pred_dir)

    env = os.environ.copy()
    env["JAVA_HOME"] = str(java_home)

    # Positional dataset arg (NOT -f, which forces single-PDB mode).
    cmd = [
        str(prank_bin),
        "predict",
        ds_path.name,
        "-o",
        str(pred_dir),
        "-threads",
        str(min(4, os.cpu_count() or 2)),
    ]
    proc = subprocess.run(cmd, cwd=str(ds_path.parent), env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"P2Rank batch failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")

    # P2Rank writes {stem}.pdb_predictions.csv under pred_dir
    n_copy = 0
    for csv in pred_dir.glob("*.pdb_predictions.csv"):
        shutil.copy2(csv, out_root / csv.name)
        n_copy += 1
    # Some versions nest under predict_* subdirs
    for csv in pred_dir.rglob("*.pdb_predictions.csv"):
        dest = out_root / csv.name
        if not dest.is_file():
            shutil.copy2(csv, dest)
            n_copy += 1
    print(f"P2Rank done: {n_copy} prediction CSV files -> {out_root}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="e.g. casf2016,pdbbind2020")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DOCKING_ROOT / "pocket_predictions",
    )
    parser.add_argument("--tools", default="fpocket,p2rank", help="fpocket,p2rank")
    parser.add_argument("--fpocket-bin", type=Path, default=DEFAULT_FPOCKET)
    parser.add_argument("--prank-bin", type=Path, default=DEFAULT_P2RANK)
    parser.add_argument("--java-home", type=Path, default=DEFAULT_JAVA_HOME)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip proteins that already have cached pocket outputs",
    )
    args = parser.parse_args()

    tools = {t.strip() for t in args.tools.split(",") if t.strip()}
    if "fpocket" in tools and args.fpocket_bin is None:
        raise SystemExit(
            "fpocket 未找到：请安装 fpocket 或设置环境变量 FPOCKET_BIN / --fpocket-bin"
        )
    if "p2rank" in tools:
        if args.prank_bin is None:
            raise SystemExit(
                "P2Rank 未找到：请安装 prank 或设置 P2RANK_BIN / --prank-bin"
            )
        if args.java_home is None or not args.java_home.is_dir():
            raise SystemExit("P2Rank 需要 JAVA_HOME 或 --java-home 指向有效 JDK 目录")
    registry = default_registry(REPO_ROOT)

    for ds in resolve_datasets(args.dataset.split(","), REPO_ROOT):
        proteins_ids = ds.list_proteins(max_samples=args.max_samples)
        proteins = [(pid, ds.raw_dir / pid / "protein.pdb") for pid in proteins_ids]
        proteins = [(pid, pdb) for pid, pdb in proteins if pdb.is_file()]
        print(f"=== {ds.name}: {len(proteins)} proteins ===")

        ds_root = args.output_root / ds.name
        struct_dir = ds_root / "structures"

        if "fpocket" in tools:
            run_fpocket_batch(
                proteins,
                ds_root / "fpocket",
                args.fpocket_bin,
                workers=args.workers,
                skip_existing=args.skip_existing,
            )

        if "p2rank" in tools:
            run_p2rank_batch(
                proteins,
                struct_dir,
                ds_root / "p2rank",
                args.prank_bin,
                args.java_home,
                ds.name,
                skip_existing=args.skip_existing,
            )


if __name__ == "__main__":
    main()
