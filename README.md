# NA-EGNN: Neighborhood-Adaptive Equivariant GNN for Ligand-Binding Site Prediction

[![](https://img.shields.io/badge/dataset-zenodo-orange?style=plastic&logo=zenodo)](https://zenodo.org/records/17365855)

Accompanying code for **NA-EGNN** (manuscript under review): a lightweight **neighborhood-adaptive equivariant graph neural network with virtual nodes** (core attention module: **NaAtt**).

![](visualizations/overview.png)

## What this repository contains

| Part | Path | Manuscript |
|------|------|------------|
| Binding-site training & evaluation | `src/`, `configs/` | sc-PDB training; test on COACH420, HOLO4K, PDBbind2020 |
| Downstream tasks | `downstream/` | Docking, affinity, virtual screening, blind docking |

This repository ships **NA-EGNN** training and evaluation code only. Other methods compared in the manuscript are cited from their original publications.

## Reproducibility notes

- Entry scripts resolve the repository root from their own path (no machine-specific absolute paths).
- External tools: `SMINA_BIN`, `OBABEL_BIN`, etc. — see [`downstream/README.md`](downstream/README.md).
- Older checkpoints may use legacy parameter names; loading is handled in `src/utils/checkpoint_compat.py`.

## Installation

```bash
conda env create -f environment.yaml
conda activate na_egnn
# Install PyTorch + PyTorch Geometric for your CUDA version (see https://pytorch.org)
export PROJECT_ROOT="$(pwd)"
```

## Data (binding-site task)

1. Download datasets from [Zenodo](https://zenodo.org/records/17365855) into `data/data/`.
2. Preprocess embeddings and labels:

```bash
./process_data.sh
```

Processed PyG caches are written under **`data/vnegnn/`** — this is the **folder name on the Zenodo archive**, not third-party model code. You may symlink or rename locally; set Hydra `data.root` if needed.

Test split lists ship with Zenodo (e.g. `data/data/coach420/splits/test_ids_coach420`).

## Main experiments (binding-site identification)

Training follows the manuscript: **sc-PDB** train/validation split, evaluation on **COACH420**, **HOLO4K**, and **PDBbind2020** test sets.

```bash
python src/train.py experiment=na_egnn

# Evaluation (supplementary metric protocol)
python src/eval.py experiment=na_egnn ckpt_path=/path/to/checkpoint.ckpt eval.paper_aligned=true
```

Model hyperparameters: `configs/model/na_egnn.yaml` (three-stage message passing with `naatt` on R→R, R→V, V→R).

## Downstream tasks

See [`downstream/README.md`](downstream/README.md) and [`downstream/DATA.md`](downstream/DATA.md).

## Project structure

Training and evaluation use [Hydra](https://hydra.cc/) configs and a [PyTorch Lightning](https://lightning.ai/docs/pytorch/stable/) pipeline. Downstream tasks live under `downstream/` and reuse a frozen binding-site checkpoint.

### Configuration (`configs/`)

```
configs/
├── callbacks/           # Checkpointing, early stopping, LR monitor, …
├── data/                # BindingDataModule (Zenodo layout; ep.yaml for test-only eval)
├── debug/               # Fast local debugging overrides
├── experiment/          # na_egnn.yaml — main manuscript experiment (sc-PDB split)
├── extras/              # Optional behavior (warnings, tags, …)
├── hydra/               # Hydra runtime (output dirs, logging)
├── logger/              # CSV / W&B loggers
├── model/               # na_egnn.yaml — NAEGNN backbone + NaAtt hyperparameters
├── paths/               # data_dir, log paths
├── trainer/             # Lightning Trainer (GPU, precision, …)
├── train.yaml           # Training entry defaults
└── eval.yaml            # Evaluation entry (paper_aligned metrics, ckpt merge)
```

### Source code (`src/`)

```
src/
├── datasets/
│   ├── binding_dataset.py    # sc-PDB / COACH420 / HOLO4K / PDBbind2020 PyG datasets
│   └── utils.py
├── models/na_egnn/
│   ├── attention.py          # NaAtt (NeighborhoodAdaptiveAttention)
│   ├── layers.py             # Equivariant message-passing layers
│   ├── na_egnn.py            # NAEGNN backbone (R→R, R→V, V→R + virtual nodes)
│   └── utils.py
├── modules/
│   ├── callbacks.py          # Lightning callbacks
│   ├── cluster.py            # MeanShift clustering (eval / pocket export)
│   ├── ema.py
│   ├── losses.py
│   ├── metrics.py            # DCC / DCA-style binding-site metrics
│   └── schedulers.py
├── utils/
│   ├── checkpoint_compat.py  # Load older checkpoint key names → NaAtt
│   ├── graph.py, protein.py, misc.py, …
│   └── …
├── wrappers/
│   ├── base.py
│   └── bindingsites.py       # Lightning module: backbone + segmentation / VN head
├── train.py                  # Hydra training entry
└── eval.py                   # Hydra evaluation + prediction export
```

### Data preprocessing (`scripts/`)

```
scripts/
├── generate_esm_embeddings.py   # ESM-2 residue embeddings
├── extract_binding_info.py      # Labels and Cα graph inputs
├── extract_binding_atoms.py
├── protein_feature.py           # MSMS / surface-aware graph features (Zenodo pipeline)
├── audit_data_readiness.py      # Check Zenodo layout before training
└── process_data.sh              # Wrapper (also ./process_data.sh at repo root)
```

### Downstream (`downstream/`)

```
downstream/
├── DATA.md                      # Where to download / place ASTEX, CASF, LIT-PCBA, …
├── README.md                    # Task entry points and environment variables
├── tool_paths.py                # Resolve Smina, obabel, fpocket, … from env / PATH
├── docking/                     # Pocket-guided Smina redocking (Fig. 7)
│   ├── splits/casf2016/         # CASF core ID lists (shipped)
│   ├── data/                    # User-prepared raw structures (see DATA.md)
│   ├── src/                     # Pocket boxes, Smina backend, baselines
│   └── scripts/                 # run_smina_benchmark.py, run_three_datasets_full.sh
├── docking_e2e/                 # Blind docking + pose head (PDBbind EquiBind split)
│   ├── src/                     # Dock head, losses, Lightning training module
│   └── scripts/                 # train.py, eval.py, run_pdbbind_equibind_protocol.sh
├── affinity/                    # Frozen NA-EGNN + PLEC + HGBR (Table 3)
│   ├── data/splits/             # Train/valid without CASF; CASF external test
│   ├── scripts/                 # build_splits, extract_features, train_affinity_paper.py
│   └── src/                     # Feature builder, encoder, regressors
└── lit_pcba_vs_mlp/             # LIT-PCBA virtual screening (NA-EGNN + MLP)
    ├── scripts/run.sh
    └── src/
```

Root helpers: `environment.yaml`, `Makefile` (`train-na-egnn`, `eval-na-egnn`), `data/README.md`, `visualizations/` (Figure 1).

## Citation

If you use this code, please cite the manuscript when available:

```bibtex
@misc{shu2026naegnn,
  title={NA-EGNN: a lightweight neighborhood-adaptive equivariant graph neural network with virtual nodes for ligand-binding site prediction},
  author={Renyi Shu and Fei Zhu},
  year={2026},
  note={Manuscript under review},
}
```

## License

MIT — see [LICENSE](LICENSE).