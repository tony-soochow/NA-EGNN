# 下游数据说明

主任务数据在 **`data/data/`**（[Zenodo](https://zenodo.org/records/17365855)）。下游各自准备，**不设顶层 `benchmarks/`**；按下列布局即可复现论文实验。

## 对接（`docking/`）

### 仓库自带（仅 ID 列表）

| 文件 | 用途 |
|------|------|
| `docking/splits/casf2016/coreset_ids.txt` | CASF-2016 core PDB 码（Fig. 7 与亲和力外部测试） |
| `docking/splits/casf2016/linked_ids.txt` 等 | 可选：命名对照、缺失例 |

### 需自行下载的结构（默认路径）

放到 **`downstream/docking/data/`**，或设置 **`NA_EGNN_DOCKING_DATA_ROOT`**：

```
downstream/docking/data/
  astex/raw/<sample_id>/protein.pdb, binding.npz, ...
  casf2016/raw/<sample_id>/...
  chen_apo/raw/<sample_id>/...
  chen_apo/manifests/chen_apo_pairs.csv
  external/p2rank-datasets/          # 可选，P2Rank 基线
```

每例至少 **`protein.pdb`** + **`binding.npz`**（与 Zenodo raw 约定一致）。

**CASF 准备（二选一）：**

1. PDBbind CASF 官方包解压到 `docking/data/casf2016/raw/`
2. 仅有 PDBbind2020：`python downstream/docking/scripts/build_casf_raw_from_pdbbind.py`

NA-EGNN 口袋 CSV：`downstream/docking/pocket_predictions/na_egnn/`，或 **`NA_EGNN_DOCKING_PRED_DIR`**。

## 盲对接（`docking_e2e/`）

- Zenodo：`data/data/pdbbind2020/raw/`
- 划分：`data/data/pdbbind2020/splits/equibind_timesplit_*_ids`
- ASTEX/CASF 评测 raw 同上 `docking/data/`

## 亲和力（`affinity/`）

- 标签：`affinity/data/pdbbind_labels.csv`
- Morgan 指纹缓存（**勿提交 Git**，>100MB）：运行  
  `python downstream/affinity/scripts/precompute_ligand_fps.py`  
  生成 `affinity/data/ligand_morgan2048.json`（`run_benchmark.sh` 也会自动调用）
- 划分：`affinity/data/splits/`（`build_splits.py`；CASF 不进 train/valid）
- 特征来源：`data/data/pdbbind2020/raw/`；CASF ID 见 `casf2016_core` 或 `docking/splits/casf2016/coreset_ids.txt`

## 虚拟筛选（`lit_pcba_vs_mlp/`）

[LIT-PCBA](https://drugdesign.unistra.fr/LIT-PCBA/) → `lit_pcba_vs_mlp/data/lit_pcba_ave/`；靶点 `data/targets_all.txt`。

## 环境变量

| 变量 | 含义 |
|------|------|
| `NA_EGNN_DOCKING_DATA_ROOT` | 对接结构根目录（默认 `downstream/docking/data`） |
| `NA_EGNN_DOCKING_PRED_DIR` | NA-EGNN 口袋预测 CSV |

工具变量见 [`README.md`](README.md)。
