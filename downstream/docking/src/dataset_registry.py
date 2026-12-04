"""Public docking / binding-site benchmark datasets."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional


_PDBBIND_RAW_CACHE: dict[Path, dict[str, str]] = {}


def docking_data_root(repo_root: Path) -> Path:
    """Downloaded redocking structures (layout in ``downstream/DATA.md``)."""
    if env := os.environ.get("NA_EGNN_DOCKING_DATA_ROOT"):
        return Path(env)
    return repo_root / "downstream" / "docking" / "data"


def docking_splits_root(repo_root: Path) -> Path:
    return repo_root / "downstream" / "docking" / "splits"


def _split_prefix_to_raw(raw_dir: Path) -> dict[str, str]:
    """Map split PDB id → raw folder (e.g. ``4k7i`` → ``4k7iA``)."""
    if raw_dir in _PDBBIND_RAW_CACHE:
        return _PDBBIND_RAW_CACHE[raw_dir]
    by_prefix: dict[str, list[str]] = {}
    mapping: dict[str, str] = {}
    for d in raw_dir.iterdir():
        if not d.is_dir() or not (d / "binding.npz").is_file():
            continue
        name = d.name
        mapping[name] = name
        mapping[name.lower()] = name
        by_prefix.setdefault(name.lower()[:4], []).append(name)
    for prefix, names in by_prefix.items():
        if len(names) == 1:
            mapping[prefix] = names[0]
        else:
            mapping[prefix] = sorted(names)[0]
    _PDBBIND_RAW_CACHE[raw_dir] = mapping
    return mapping


def resolve_raw_protein_id(dataset_name: str, protein_id: str, raw_dir: Path) -> Optional[str]:
    direct = raw_dir / protein_id
    if (direct / "binding.npz").is_file() and (direct / "protein.pdb").is_file():
        return protein_id
    if dataset_name in ("pdbbind2020", "holo4k"):
        table = _split_prefix_to_raw(raw_dir)
        resolved = table.get(protein_id) or table.get(protein_id.lower())
        if resolved:
            p = raw_dir / resolved
            if (p / "binding.npz").is_file() and (p / "protein.pdb").is_file():
                return resolved
        low = protein_id.lower()
        matches = sorted(
            d.name
            for d in raw_dir.iterdir()
            if d.is_dir()
            and d.name.lower().startswith(low)
            and (d / "binding.npz").is_file()
        )
        if matches:
            return matches[0]
    return None


@dataclass(frozen=True)
class DockingDataset:
    """Configuration for one redocking benchmark split."""

    name: str
    raw_dir: Path
    split_file: Optional[Path]
    naegnn_predictions: Path
    description: str
    manifest: Optional[Path] = None
    use_p2rank_holo: bool = True
    fpocket_dataset_key: Optional[str] = None

    def list_proteins(self, max_samples: int = 0) -> List[str]:
        if self.split_file and self.split_file.is_file():
            ids = [
                line.strip()
                for line in self.split_file.read_text().splitlines()
                if line.strip() and not line.startswith("#")
            ]
        else:
            ids = sorted(
                d.name
                for d in self.raw_dir.iterdir()
                if d.is_dir()
                and (d / "binding.npz").is_file()
                and (d / "protein.pdb").is_file()
            )
        valid: List[str] = []
        for pid in ids:
            resolved = resolve_raw_protein_id(self.name, pid, self.raw_dir)
            if resolved is not None:
                valid.append(resolved)
        if max_samples > 0:
            return valid[:max_samples]
        return valid


def _pred_dir(repo_root: Path) -> Path:
    if env := os.environ.get("NA_EGNN_DOCKING_PRED_DIR"):
        return Path(env)
    return repo_root / "downstream" / "docking" / "pocket_predictions" / "na_egnn"


def default_registry(repo_root: Path) -> Dict[str, DockingDataset]:
    """Benchmarks used in the NA-EGNN paper downstream section."""
    data = repo_root / "data" / "data"
    dock_data = docking_data_root(repo_root)
    dock_splits = docking_splits_root(repo_root)
    pred = _pred_dir(repo_root)

    return {
        "astex": DockingDataset(
            name="astex",
            raw_dir=dock_data / "astex" / "raw",
            split_file=dock_splits / "astex" / "astex_ids.txt",
            naegnn_predictions=pred / "predictions_astex.csv",
            description="ASTEX Diverse (pocket-guided redocking)",
            fpocket_dataset_key="astex",
        ),
        "casf2016": DockingDataset(
            name="casf2016",
            raw_dir=dock_data / "casf2016" / "raw",
            split_file=dock_splits / "casf2016" / "coreset_ids.txt",
            naegnn_predictions=pred / "predictions_casf2016.csv",
            description="CASF-2016 core (pocket-guided redocking)",
            use_p2rank_holo=False,
        ),
        "chen_apo": DockingDataset(
            name="chen_apo",
            raw_dir=dock_data / "chen_apo" / "raw",
            split_file=None,
            naegnn_predictions=pred / "predictions_chen_apo.csv",
            description="Chen apo→holo (pocket-guided redocking on apo receptors)",
            manifest=dock_data / "chen_apo" / "manifests" / "chen_apo_pairs.csv",
            fpocket_dataset_key="chen_apo",
        ),
        "pdbbind2020": DockingDataset(
            name="pdbbind2020",
            raw_dir=data / "pdbbind2020" / "raw",
            split_file=data / "pdbbind2020" / "splits" / "equibind_timesplit_test_ids",
            naegnn_predictions=pred / "predictions_pdbbind2020.csv",
            description="PDBbind2020 EquiBind time-split test (blind docking e2e)",
            use_p2rank_holo=False,
        ),
    }


PAPER_REDOCKING = ("astex", "casf2016", "chen_apo")


def resolve_datasets(names: Iterable[str], repo_root: Path) -> List[DockingDataset]:
    registry = default_registry(repo_root)
    out: List[DockingDataset] = []
    for name in names:
        if name in ("public", "paper_redocking"):
            out.extend(registry[n] for n in PAPER_REDOCKING)
            continue
        if name == "both":
            out.extend(registry[n] for n in ("astex", "chen_apo"))
            continue
        if name not in registry:
            raise KeyError(f"Unknown dataset {name!r}. Choices: {sorted(registry)}")
        out.append(registry[name])
    return out
