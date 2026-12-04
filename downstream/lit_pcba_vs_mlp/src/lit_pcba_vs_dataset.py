"""LIT-PCBA actives/inactives from SMILES (route-B VS, no docking)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from vs_common import VSSample, load_protein_npz
from ligand_fp import morgan_from_smiles
from vs_mlp_model import protein_vector

SPLIT_FILES = {
    "full": (("actives.smi", 1), ("inactives.smi", 0)),
    "train": (("active_T.smi", 1), ("inactive_T.smi", 0)),
    "val": (("active_V.smi", 1), ("inactive_V.smi", 0)),
}


def read_smi_labeled(smi_path: Path) -> List[Tuple[str, str]]:
    rows: List[Tuple[str, str]] = []
    if not smi_path.is_file():
        return rows
    for line in smi_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if not parts:
            continue
        smi = parts[0]
        mol_id = parts[1] if len(parts) > 1 else str(len(rows))
        rows.append((smi, mol_id))
    return rows


def collect_smiles_labels(
    data_root: Path,
    target: str,
    split: str = "full",
    max_per_class: int = 0,
    seed: int = 42,
) -> List[Tuple[str, str, int]]:
    """Return (smiles, mol_id, label) for one target."""
    tdir = data_root / target
    spec = SPLIT_FILES.get(split, SPLIT_FILES["full"])
    items: List[Tuple[str, str, int]] = []
    for fname, label in spec:
        for smi, mol_id in read_smi_labeled(tdir / fname):
            items.append((smi, mol_id, label))

    if max_per_class > 0:
        rng = np.random.default_rng(seed)
        act = [x for x in items if x[2] == 1]
        dec = [x for x in items if x[2] == 0]
        rng.shuffle(act)
        rng.shuffle(dec)
        items = act[:max_per_class] + dec[:max_per_class]
    return items


def load_fp_cache(cache_path: Path) -> Dict[str, np.ndarray]:
    if not cache_path.is_file():
        return {}
    data = np.load(cache_path, allow_pickle=True)
    return {str(k): np.asarray(v, dtype=np.float32) for k, v in zip(data["keys"], data["fps"])}


def save_fp_cache(cache_path: Path, mapping: Dict[str, np.ndarray]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(mapping.keys())
    fps = np.stack([mapping[k] for k in keys], axis=0)
    np.savez(cache_path, keys=np.array(keys, dtype=object), fps=fps)


def _fp_key(smi: str) -> str:
    return smi.strip()


def build_lit_pcba_samples(
    data_root: Path,
    features_root: Path,
    targets: Sequence[str],
    protein_mode: str = "combined",
    split: str = "full",
    max_per_class: int = 0,
    fp_cache_dir: Path | None = None,
    n_bits: int = 2048,
    seed: int = 42,
) -> List[VSSample]:
    samples: List[VSSample] = []
    for target in targets:
        prot_npz = load_protein_npz(features_root, target)
        pvec = protein_vector(prot_npz, protein_mode)
        cache: Dict[str, np.ndarray] = {}
        cache_path = None
        if fp_cache_dir is not None:
            cache_path = fp_cache_dir / f"{target}_{split}.npz"
            cache = load_fp_cache(cache_path)

        rows = collect_smiles_labels(
            data_root, target, split=split, max_per_class=max_per_class, seed=seed
        )
        dirty = False
        for smi, mol_id, label in rows:
            key = _fp_key(smi)
            if key not in cache:
                cache[key] = morgan_from_smiles(smi, n_bits=n_bits)
                dirty = True
            lig_id = f"{target}:{mol_id}"
            samples.append(
                VSSample(
                    target=target,
                    ligand_path=lig_id,
                    label=label,
                    ligand_fp=cache[key],
                    protein_vec=pvec,
                )
            )
        if dirty and cache_path is not None:
            save_fp_cache(cache_path, cache)
    return samples


def save_manifest(samples: List[VSSample], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"target": s.target, "ligand_path": s.ligand_path, "label": s.label} for s in samples]
    path.write_text(json.dumps(rows, indent=2))
