"""Pocket-center baselines for Stage-1 localization + Smina redocking.

``gt_oracle`` uses the crystal binding-site center (localization upper bound;
not a blind pocket predictor). ``naegnn_vn`` is NA-EGNN top-1 virtual node.
``vnegnn_vn`` expects external VN-EGNN predictions (see ``NA_EGNN_VN_EGNN_PRED_DIR``).
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from pocket_box import PocketBox

_MANIFEST_CACHE: Optional[Dict[str, str]] = None

DOCKING_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POCKET_PRED_ROOT = DOCKING_ROOT / "pocket_predictions"

DEFAULT_BOX_SIZE = (20.0, 20.0, 20.0)
GLOBAL_BLIND_BOX_SIZE = (60.0, 60.0, 60.0)

# Matches Figure 7 / pocket-guided redocking in the NA-EGNN paper (main text).
PAPER_DOCKING_METHODS = (
    "gt_oracle",
    "naegnn_vn",
    "fpocket",
    "p2rank",
    "blind_centroid",
)

BASELINE_NAMES = (
    "gt_oracle",
    "naegnn_vn",
    "vnegnn_vn",
    "fpocket",
    "p2rank",
    "deepsite",
    "sitehound",
    "blind_centroid",
    "cavity_density",
    "global_blind",
)

# Extra pocket methods that use the same CSV schema as NA-EGNN (protein_name,x,y,z,confidence*).
PRED_CSV_METHOD_NAMES = (
    "deepsurf",
    "deeppocket",
    "kalasanty",
    "labind",
    "swinsite",
    "yuelpocket",
)


def load_binding(path: Path) -> dict:
    return dict(np.load(path, allow_pickle=True))


def load_chen_apo_manifest(manifest_path: Path) -> Dict[str, str]:
    """Map ``sample_id`` → holo PDB stem (for fpocket / NA-EGNN alias lookup)."""
    global _MANIFEST_CACHE
    if _MANIFEST_CACHE is not None:
        return _MANIFEST_CACHE
    mapping: Dict[str, str] = {}
    if not manifest_path.is_file():
        _MANIFEST_CACHE = mapping
        return mapping
    with manifest_path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            sample_id = row.get("sample_id", "").strip()
            holo = row.get("holo_pdb", "").strip()
            if sample_id and holo:
                mapping[sample_id] = Path(holo).stem
    _MANIFEST_CACHE = mapping
    return mapping


def resolve_naegnn_protein_id(
    protein_id: str,
    predictions: pd.DataFrame,
    manifest: Optional[Dict[str, str]] = None,
) -> Optional[str]:
    """Return the ``protein_name`` key present in ``predictions``."""
    candidates = [protein_id]
    if manifest and protein_id in manifest:
        candidates.append(manifest[protein_id])
    if "_to_" in protein_id:
        candidates.append(protein_id.split("_to_")[-1])
    pred_ids = set(predictions["protein_name"].unique())
    for cand in candidates:
        if cand in pred_ids:
            return cand
    low = protein_id.lower()
    if len(low) == 4:
        prefix_matches = sorted(p for p in pred_ids if p.lower().startswith(low))
        if prefix_matches:
            return prefix_matches[0]
    return None


def _pdb4_stem(protein_id: str) -> str:
    """Lowercase 4-char PDB code stem (``121pA`` → ``121p``)."""
    low = protein_id.lower()
    return low[:4]


def _local_pocket_root(
    dataset: str,
    pocket_pred_root: Optional[Path] = None,
) -> Path:
    root = pocket_pred_root or DEFAULT_POCKET_PRED_ROOT
    return root / dataset


def _p2rank_csv_candidates(
    protein_id: str,
    dataset: str,
    p2rank_root: Path,
    pocket_pred_root: Optional[Path] = None,
) -> List[Path]:
    local_base = _local_pocket_root(dataset, pocket_pred_root) / "p2rank"
    subdir = {"coach420": "coach420", "holo4k": "holo4k"}.get(dataset)
    bases = [local_base]
    if subdir:
        bases.append(p2rank_root / subdir / "p2rank")
    candidates: List[Path] = []
    for base in bases:
        if not base.is_dir():
            continue
        stems = [
            protein_id,
            protein_id.lower(),
            f"{protein_id.lower()}.pdb",
            f"{_pdb4_stem(protein_id)}.pdb",
        ]
        seen: set[str] = set()
        for stem in stems:
            stem = stem.replace(".pdb", "")
            for name in (
                f"{stem}.pdb_predictions.csv",
                f"{stem.lower()}.pdb_predictions.csv",
            ):
                if name in seen:
                    continue
                seen.add(name)
                candidates.append(base / name)
    return candidates


def resolve_p2rank_predictions_csv(
    protein_id: str,
    dataset: str,
    p2rank_root: Path,
    pocket_pred_root: Optional[Path] = None,
) -> Optional[Path]:
    for path in _p2rank_csv_candidates(
        protein_id, dataset, p2rank_root, pocket_pred_root=pocket_pred_root
    ):
        if path.is_file():
            return path
    return None


def _deepsite_pdb_candidates(
    protein_id: str,
    dataset: str,
    p2rank_root: Path,
) -> List[Path]:
    subdir = {"coach420": "coach420", "holo4k": "holo4k"}.get(dataset)
    if subdir is None:
        return []
    base = p2rank_root / subdir / "deepsite"
    stems = [protein_id, protein_id.lower(), _pdb4_stem(protein_id)]
    out: List[Path] = []
    seen: set[str] = set()
    for stem in stems:
        for name in (f"{stem}.pdb_results.pdb", f"{stem.lower()}.pdb_results.pdb"):
            if name in seen:
                continue
            seen.add(name)
            out.append(base / name)
    return out


def resolve_deepsite_pdb(
    protein_id: str,
    dataset: str,
    p2rank_root: Path,
) -> Optional[Path]:
    for path in _deepsite_pdb_candidates(protein_id, dataset, p2rank_root):
        if path.is_file():
            return path
    return None


def _sitehound_summary_candidates(
    protein_id: str,
    dataset: str,
    p2rank_root: Path,
) -> List[Path]:
    if dataset != "astex":
        return []
    base = p2rank_root / "joined" / "astex" / "sitehound"
    code = _pdb4_stem(protein_id)
    return list(base.glob(f"{code}*_summary.dat"))


def _pocket_centroid_from_fpocket_pdb(pocket_pdb: Path) -> Tuple[np.ndarray, float]:
    coords: List[List[float]] = []
    score = 0.0
    with pocket_pdb.open() as fh:
        for line in fh:
            if line.startswith("HEADER") and "Pocket Score" in line:
                try:
                    score = float(line.split(":")[-1].strip())
                except ValueError:
                    pass
            if line.startswith("ATOM") or line.startswith("HETATM"):
                coords.append(
                    [float(line[30:38]), float(line[38:46]), float(line[46:54])]
                )
    if not coords:
        raise FileNotFoundError(f"No atoms in fpocket pocket file: {pocket_pdb}")
    arr = np.asarray(coords, dtype=float)
    return arr.mean(axis=0), score


def _centroid_from_deepsite_pdb(pdb_path: Path, percentile: float = 90.0) -> Tuple[np.ndarray, float]:
    coords: List[List[float]] = []
    bfactors: List[float] = []
    with pdb_path.open() as fh:
        for line in fh:
            if not line.startswith("ATOM"):
                continue
            coords.append(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            )
            bfactors.append(float(line[60:66]))
    if not coords:
        raise ValueError(f"No ATOM records in DeepSite file {pdb_path}")
    arr = np.asarray(coords, dtype=float)
    b = np.asarray(bfactors, dtype=float)
    thr = np.percentile(b, percentile)
    mask = b >= thr
    if not mask.any():
        mask = np.ones(len(b), dtype=bool)
    center = arr[mask].mean(axis=0)
    return center, float(b.max())


def _top_sitehound_site(summary_path: Path) -> Tuple[np.ndarray, float]:
    best_score = -np.inf
    best_xyz = None
    with summary_path.open() as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 6:
                continue
            try:
                score = float(parts[1])
                xyz = np.array([float(parts[3]), float(parts[4]), float(parts[5])])
            except ValueError:
                continue
            if score > best_score:
                best_score = score
                best_xyz = xyz
    if best_xyz is None:
        raise ValueError(f"No sites parsed from {summary_path}")
    return best_xyz, float(best_score)


def _fpocket_top_pocket_paths(out_dir: Path) -> List[Path]:
    pockets = out_dir / "pockets"
    return [
        pockets / "pocket0_atm.pdb",
        pockets / "pocket1_atm.pdb",
    ]


def resolve_fpocket_pocket0(
    protein_id: str,
    dataset: str,
    p2rank_root: Path,
    manifest: Optional[Dict[str, str]] = None,
    pocket_pred_root: Optional[Path] = None,
) -> Optional[Path]:
    """Locate fpocket top pocket ``pocket0/1_atm.pdb``."""
    pid = protein_id.lower()
    candidates: List[Path] = []

    local_fp = _local_pocket_root(dataset, pocket_pred_root) / "fpocket"
    for stem in (protein_id, protein_id.lower(), _pdb4_stem(protein_id)):
        out_dir = local_fp / f"{stem}_out"
        candidates.extend(_fpocket_top_pocket_paths(out_dir))

    if dataset == "astex":
        candidates.append(
            p2rank_root / "joined" / "astex" / "fpocket" / f"{pid}_out" / "pockets" / "pocket0_atm.pdb"
        )
    elif dataset == "coach420":
        fpocket_dir = p2rank_root / "coach420" / "fpocket"
        for stem in (protein_id, protein_id.lower(), protein_id.upper()):
            candidates.append(
                fpocket_dir / f"{stem}_out" / "pockets" / "pocket0_atm.pdb"
            )
    elif dataset == "holo4k":
        fpocket_dir = p2rank_root / "holo4k" / "fpocket"
        for stem in (_pdb4_stem(protein_id), protein_id.lower(), protein_id.lower()[:4]):
            candidates.append(
                fpocket_dir / f"{stem}_out" / "pockets" / "pocket0_atm.pdb"
            )
    elif dataset == "chen_apo":
        holo_stems: List[str] = []
        if manifest and protein_id in manifest:
            holo_stems.append(manifest[protein_id])
        holo_stems.extend([protein_id, protein_id.lower()])
        if "_to_" in protein_id:
            holo_stems.append(protein_id.split("_to_")[-1].lower())

        fpocket_dir = p2rank_root / "chen11" / "fpocket"
        for stem in holo_stems:
            candidates.append(
                fpocket_dir / f"{stem}_out" / "pockets" / "pocket0_atm.pdb"
            )
        holo_match = re.search(r"_([0-9][a-z0-9]{3}[a-z])$", protein_id.lower())
        if holo_match and fpocket_dir.is_dir():
            code = holo_match.group(1)
            for d in fpocket_dir.glob(f"*_{code}_out"):
                candidates.append(d / "pockets" / "pocket0_atm.pdb")

    for path in candidates:
        if path.is_file():
            return path
    return None


def gt_oracle_box(protein_id: str, binding: dict, size=DEFAULT_BOX_SIZE) -> PocketBox:
    """Crystal binding-site center (localization oracle; not a learned pocket model)."""
    centers = np.asarray(binding["binding_site_centers"], dtype=float)
    if centers.ndim == 1:
        centers = centers.reshape(1, -1)
    valid = centers[~np.isnan(centers).any(axis=1)] if centers.size else centers
    if valid.size:
        center = valid[0]
    else:
        lig = np.asarray(binding["ligand_coords"], dtype=float)
        if lig.size == 0:
            raise ValueError(f"No valid GT pocket center for {protein_id}")
        center = lig.mean(axis=0)
    return PocketBox(
        method="gt_oracle",
        protein_id=protein_id,
        center=center,
        size=size,
        confidence=1.0,
        meta="binding_site_centers[0]",
    )


def blind_centroid_box(
    protein_id: str, binding: dict, size=DEFAULT_BOX_SIZE
) -> PocketBox:
    coords = np.asarray(binding["res_coords"], dtype=float)
    center = coords.mean(axis=0)
    return PocketBox(
        method="blind_centroid",
        protein_id=protein_id,
        center=center,
        size=size,
        confidence=0.0,
        meta="Ca geometric mean",
    )


def global_blind_box(protein_id: str, binding: dict) -> PocketBox:
    """Whole-protein blind docking: large box centered on Cα centroid."""
    coords = np.asarray(binding["res_coords"], dtype=float)
    center = coords.mean(axis=0)
    return PocketBox(
        method="global_blind",
        protein_id=protein_id,
        center=center,
        size=GLOBAL_BLIND_BOX_SIZE,
        confidence=0.0,
        meta=f"Ca centroid + {GLOBAL_BLIND_BOX_SIZE[0]}Å box",
    )


def cavity_density_box(
    protein_id: str, binding: dict, size=DEFAULT_BOX_SIZE, radius: float = 10.0
) -> PocketBox:
    coords = np.asarray(binding["res_coords"], dtype=float)
    tree = cKDTree(coords)
    counts = tree.query_ball_point(coords, radius, return_length=True)
    idx = int(np.argmax(counts))
    return PocketBox(
        method="cavity_density",
        protein_id=protein_id,
        center=coords[idx],
        size=size,
        confidence=float(counts[idx]),
        meta=f"max Ca density r={radius}",
    )


def fpocket_box(
    protein_id: str,
    dataset: str,
    p2rank_root: Path,
    size=DEFAULT_BOX_SIZE,
    manifest: Optional[Dict[str, str]] = None,
    pocket_pred_root: Optional[Path] = None,
) -> Optional[PocketBox]:
    pocket_path = resolve_fpocket_pocket0(
        protein_id,
        dataset,
        p2rank_root,
        manifest=manifest,
        pocket_pred_root=pocket_pred_root,
    )
    if pocket_path is None:
        return None
    center, score = _pocket_centroid_from_fpocket_pdb(pocket_path)
    try:
        meta = str(pocket_path.relative_to(p2rank_root))
    except ValueError:
        meta = str(pocket_path)
    return PocketBox(
        method="fpocket",
        protein_id=protein_id,
        center=center,
        size=size,
        confidence=score,
        meta=meta,
    )


def p2rank_box(
    protein_id: str,
    dataset: str,
    p2rank_root: Path,
    size=DEFAULT_BOX_SIZE,
    pocket_pred_root: Optional[Path] = None,
) -> Optional[PocketBox]:
    csv_path = resolve_p2rank_predictions_csv(
        protein_id, dataset, p2rank_root, pocket_pred_root=pocket_pred_root
    )
    if csv_path is None:
        return None
    try:
        df = pd.read_csv(csv_path)
        df.columns = df.columns.str.strip()
        if df.empty:
            return None
        row = df.sort_values("rank" if "rank" in df.columns else "score", ascending=True).iloc[0]
        center = np.array([row["center_x"], row["center_y"], row["center_z"]], dtype=float)
        score = float(row["score"])
    except (ValueError, KeyError, OSError):
        return None
    try:
        meta = str(csv_path.relative_to(p2rank_root))
    except ValueError:
        meta = str(csv_path)
    return PocketBox(
        method="p2rank",
        protein_id=protein_id,
        center=center,
        size=size,
        confidence=score,
        meta=meta,
    )


def deepsite_box(
    protein_id: str,
    dataset: str,
    p2rank_root: Path,
    size=DEFAULT_BOX_SIZE,
) -> Optional[PocketBox]:
    pdb_path = resolve_deepsite_pdb(protein_id, dataset, p2rank_root)
    if pdb_path is None:
        return None
    try:
        center, score = _centroid_from_deepsite_pdb(pdb_path)
    except (ValueError, OSError):
        return None
    return PocketBox(
        method="deepsite",
        protein_id=protein_id,
        center=center,
        size=size,
        confidence=score,
        meta=str(pdb_path.relative_to(p2rank_root)),
    )


def sitehound_box(
    protein_id: str,
    dataset: str,
    p2rank_root: Path,
    size=DEFAULT_BOX_SIZE,
) -> Optional[PocketBox]:
    paths = _sitehound_summary_candidates(protein_id, dataset, p2rank_root)
    if not paths:
        return None
    center, score = _top_sitehound_site(paths[0])
    return PocketBox(
        method="sitehound",
        protein_id=protein_id,
        center=center,
        size=size,
        confidence=score,
        meta=str(paths[0].relative_to(p2rank_root)),
    )


def _top_prediction_box(
    df: pd.DataFrame,
    protein_id: str,
    method: str,
    manifest: Optional[Dict[str, str]] = None,
    size=DEFAULT_BOX_SIZE,
) -> PocketBox:
    lookup = resolve_naegnn_protein_id(protein_id, df, manifest)
    if lookup is None:
        raise KeyError(f"No predictions for {protein_id}")
    sub = df.loc[df["protein_name"] == lookup]
    if sub.empty:
        raise KeyError(f"No predictions for {protein_id}")
    conf_col = "confidence_0" if "confidence_0" in sub.columns else "confidence"
    sub = sub.sort_values(conf_col, ascending=False)
    row = sub.iloc[0]
    center = np.array([row["x"], row["y"], row["z"]], dtype=float)
    conf = float(row[conf_col])
    return PocketBox(
        method=method,
        protein_id=protein_id,
        center=center,
        size=size,
        confidence=conf,
        meta="top-1 VN by confidence",
    )


def naegnn_vn_box(
    protein_id: str,
    naegnn_predictions: pd.DataFrame,
    size=DEFAULT_BOX_SIZE,
    manifest: Optional[Dict[str, str]] = None,
) -> PocketBox:
    return _top_prediction_box(
        naegnn_predictions, protein_id, "naegnn_vn", manifest=manifest, size=size
    )


def vn_egnn_vn_box(
    protein_id: str,
    vn_egnn_predictions: pd.DataFrame,
    size=DEFAULT_BOX_SIZE,
    manifest: Optional[Dict[str, str]] = None,
) -> PocketBox:
    return _top_prediction_box(
        vn_egnn_predictions, protein_id, "vnegnn_vn", manifest=manifest, size=size
    )


def build_all_boxes(
    protein_id: str,
    binding: dict,
    dataset: str,
    p2rank_root: Path,
    naegnn_predictions: Optional[pd.DataFrame] = None,
    vn_egnn_predictions: Optional[pd.DataFrame] = None,
    methods: Iterable[str] = BASELINE_NAMES,
    size=DEFAULT_BOX_SIZE,
    manifest: Optional[Dict[str, str]] = None,
    pocket_pred_root: Optional[Path] = None,
    extra_pred_tables: Optional[Dict[str, pd.DataFrame]] = None,
) -> Dict[str, PocketBox]:
    boxes: Dict[str, PocketBox] = {}
    extra_pred_tables = extra_pred_tables or {}

    for method in methods:
        if method == "gt_oracle":
            boxes[method] = gt_oracle_box(protein_id, binding, size=size)
        elif method == "blind_centroid":
            boxes[method] = blind_centroid_box(protein_id, binding, size=size)
        elif method == "global_blind":
            boxes[method] = global_blind_box(protein_id, binding)
        elif method == "cavity_density":
            boxes[method] = cavity_density_box(protein_id, binding, size=size)
        elif method == "fpocket":
            box = fpocket_box(
                protein_id,
                dataset,
                p2rank_root,
                size=size,
                manifest=manifest,
                pocket_pred_root=pocket_pred_root,
            )
            if box is not None:
                boxes[method] = box
        elif method == "p2rank":
            box = p2rank_box(
                protein_id,
                dataset,
                p2rank_root,
                size=size,
                pocket_pred_root=pocket_pred_root,
            )
            if box is not None:
                boxes[method] = box
        elif method == "deepsite":
            box = deepsite_box(protein_id, dataset, p2rank_root, size=size)
            if box is not None:
                boxes[method] = box
        elif method == "sitehound":
            box = sitehound_box(protein_id, dataset, p2rank_root, size=size)
            if box is not None:
                boxes[method] = box
        elif method == "naegnn_vn":
            if naegnn_predictions is None or naegnn_predictions.empty:
                continue
            try:
                boxes[method] = naegnn_vn_box(
                    protein_id,
                    naegnn_predictions,
                    size=size,
                    manifest=manifest,
                )
            except KeyError:
                continue
        elif method == "vnegnn_vn":
            if vn_egnn_predictions is None or vn_egnn_predictions.empty:
                continue
            try:
                boxes[method] = vn_egnn_vn_box(
                    protein_id,
                    vn_egnn_predictions,
                    size=size,
                    manifest=manifest,
                )
            except KeyError:
                continue
        elif method in PRED_CSV_METHOD_NAMES or method in extra_pred_tables:
            pred_df = extra_pred_tables.get(method)
            if pred_df is None or pred_df.empty:
                continue
            try:
                boxes[method] = _top_prediction_box(
                    pred_df, protein_id, method, manifest=manifest, size=size
                )
            except KeyError:
                continue
        else:
            raise ValueError(f"Unknown baseline method: {method}")

    return boxes
