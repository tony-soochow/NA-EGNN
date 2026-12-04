# 下游实验

主任务 checkpoint（`src/train.py experiment=na_egnn`）在下游中默认冻结使用。  
**下游数据怎么下、放哪**：见 [`DATA.md`](DATA.md)（不单独维护顶层 `benchmarks/`）。

## 对接（`docking/`）

- **数据**：ASTEX、CASF-2016、Chen apo–holo；结构默认 `docking/data/`；CASF ID 列表在 `docking/splits/casf2016/coreset_ids.txt`。
- **处理**：每例含 `protein.pdb`、`binding.npz`。`src/eval.py` 导出预测中心 CSV → `docking/pocket_predictions/na_egnn/`（或环境变量 `NA_EGNN_DOCKING_PRED_DIR`）。
- **流程**：最高置信度虚拟节点定 20 Å 立方搜索盒，Smina 重对接（与正文 Fig. 7 一致）→ `run_smina_benchmark.py`；一键三数据集：`scripts/run_three_datasets_full.sh`（默认 `METHODS_PRESET=paper`：Crystal / NA-EGNN / Fpocket / P2Rank / 蛋白质心）。

## 盲对接（`docking_e2e/`）

- **数据**：Zenodo 中 PDBbind2020 + `data/data/pdbbind2020/splits/equibind_timesplit_*_ids`。
- **流程**：预训练 NA-EGNN + 对接头微调 → `docking_e2e/scripts/run_pdbbind_equibind_protocol.sh <binding_site.ckpt>`。

## 亲和力（`affinity/`）

- **数据**：`affinity/data/pdbbind_labels.csv`；划分见 `affinity/data/splits/`（`train_no_casf`、`valid_no_casf`、`casf2016_core`）。
- **流程**（与正文 Table 3 一致）：`build_splits.py` → Morgan 指纹 → `extract_features.py --ckpt-path ...` → `train_affinity_paper.py`（冻结 NA-EGNN + PLEC + HistGradientBoosting，CASF 外部测试）；或 `scripts/run_benchmark.sh <ckpt>` 一键跑通。`train_affinity.py` 仅用于 MLP 消融。

## 虚拟筛选（`lit_pcba_vs_mlp/`）

- **数据**：[LIT-PCBA](https://drugdesign.unistra.fr/LIT-PCBA/) 下载后放 `lit_pcba_vs_mlp/data/lit_pcba_ave/`；靶点列表 `data/targets_all.txt`。
- **流程**：`lit_pcba_vs_mlp/scripts/run.sh`。

## 数据来源

| 内容 | 获取 |
|------|------|
| 主任务 / PDBbind 划分 | [Zenodo 17365855](https://zenodo.org/records/17365855) |
| 对接用 ASTEX / CASF / Chen apo 结构 | 见 [`DATA.md`](DATA.md) → `docking/data/` |

脚本通过 **仓库相对路径** 定位工程根目录；外部程序优先读环境变量，否则在 `PATH` 中查找（勿再写死本机绝对路径）。

| 环境变量 | 工具 |
|----------|------|
| `SMINA_BIN` | Smina |
| `OBABEL_BIN` | Open Babel `obabel` |
| `FPOCKET_BIN` | fpocket |
| `P2RANK_BIN` | P2Rank `prank` |
| `JAVA_HOME` | P2Rank 所需 JDK |
| `EQUIBIND_ROOT` | 可选外部基线 EquiBind 克隆目录（仅 `docking_e2e`） |
| `PYTHON` | 各 `.sh` 使用的 Python 解释器（默认 `python`） |
| `CKPT` | LIT-PCBA 流程必填的主任务 checkpoint |
| `NA_EGNN_EXTERNAL_BASELINE_PRED_DIR` | 可选：第三方 pocket CSV 根目录（对接对比方法） |
| `NA_EGNN_DOCKING_PRED_DIR` | NA-EGNN pocket 预测 CSV 目录（默认 `docking/pocket_predictions/na_egnn`） |
| `NA_EGNN_DOCKING_DATA_ROOT` | 对接 raw 结构根目录（默认 `downstream/docking/data`） |
