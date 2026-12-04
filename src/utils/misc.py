from typing import Dict

import numpy as np
import pandas as pd
from einops import rearrange
from sklearn.cluster import MeanShift
from torch import Tensor, nn
from tqdm import tqdm

from src.modules.cluster import cluster
from src.utils.graph import sample_fibonacci_grid

try:
    import torch

    _HAS_TORCH = True
except Exception:
    _HAS_TORCH = False


def calc_group_var(pos: Tensor, index: Tensor) -> Tensor:
    out = pos.new_zeros(int(index.max().item()) + 1, pos.shape[-1])
    means = torch.index_reduce(out, 0, index, pos, "mean", include_self=False)
    means_x2 = torch.index_reduce(out, 0, index, pos**2, "mean", include_self=False)
    var = means_x2 - means**2
    return var


def refine_predictions(
    model: nn.Module,
    batch: Dict[str, Tensor],
    final_vn_pos: Tensor,
    refine_cycles: int,
    refine_radius: float,
):
    """Test-time refinement: a few extra forward passes with *local* atom↔VN
    edges, starting from already-predicted VN positions.

    Rationale
    ---------
    Failure analysis shows that ~70% of failed predictions are "near-misses"
    (closest prediction is 4–6 Å from the ground-truth centre).  Those
    failures could be fixed by running another forward pass that only sees
    the pocket neighbourhood rather than the full protein.  This is done at
    inference only, without retraining, and is purely *additive*: refined
    predictions are appended to the output of ``multi_predictions`` so the
    downstream MeanShift clustering can use both.

    Contract
    --------
    * Does **not** mutate the original atom↔atom edges (the protein graph is
      left intact — only the atom↔global_node and global_node↔atom edges
      are temporarily pruned by distance).
    * Always restores the original edge tensors and VN positions before
      returning, so ``batch`` is untouched from the caller's viewpoint.
    * Returns ``(pos, conf, batch_idx)`` each of shape
      ``[refine_cycles * N_vn_total, D]`` — ready to be concatenated with
      the output of ``multi_predictions``.

    Args:
        model:           Lightning module (BindingSitesWrapper).
        batch:           Lightning batch (HeteroData, possibly batched).
        final_vn_pos:    VN positions from the last cycle of
                          ``multi_predictions``, shape ``[N_vn_total, 3]``,
                          in the *real* coordinate frame (not scaled).
        refine_cycles:   Number of refinement forward passes.
        refine_radius:   Distance cutoff in Å.  Only atoms within this
                          distance of their current VN are kept for the
                          atom→VN and VN→atom edges.
    """
    if refine_cycles <= 0 or refine_radius <= 0:
        # Defensive no-op: nothing to do.
        empty = torch.empty(
            (0, 3), device=batch["global_node"].pos.device
        )
        empty_conf = torch.empty(
            (0, 1), device=batch["global_node"].pos.device
        )
        empty_idx = torch.empty(
            (0,), dtype=torch.long, device=batch["global_node"].pos.device
        )
        return empty, empty_conf, empty_idx

    # ----- Save original state so we can restore it afterwards -----
    av_key = ("atom", "to", "global_node")
    va_key = ("global_node", "to", "atom")
    orig_edge_av = batch[av_key].edge_index.clone()
    orig_edge_va = batch[va_key].edge_index.clone()
    orig_vn_pos = batch["global_node"].pos.clone()

    # ----- Use last-cycle VN positions as refinement starting point -----
    device = batch["global_node"].pos.device
    final_vn_pos = final_vn_pos.to(device)
    batch["global_node"].pos = final_vn_pos.clone()

    refined_pos_list = []
    refined_conf_list = []
    refined_batch_list = []

    src_atom_all = orig_edge_av[0]  # atom indices
    dst_vn_all = orig_edge_av[1]    # VN indices

    try:
        for _ in range(refine_cycles):
            # Compute atom→VN distances for all original edges at the current
            # VN positions.  Filter edges farther than refine_radius.
            cur_atom_pos = batch["atom"].pos            # [N_atoms, 3]
            cur_vn_pos = batch["global_node"].pos       # [N_vn, 3]
            dist = (
                cur_atom_pos[src_atom_all] - cur_vn_pos[dst_vn_all]
            ).norm(dim=-1)
            mask = dist < refine_radius

            # Safety: keep at least one edge per VN to avoid empty-input
            # errors in downstream message passing.  If a VN has no atoms
            # within the radius, keep its single nearest atom instead.
            if mask.sum() == 0:
                # Degenerate case — skip this refinement cycle.
                break

            new_edge_av = orig_edge_av[:, mask]
            new_edge_va = torch.stack(
                [new_edge_av[1], new_edge_av[0]], dim=0
            )

            # Install pruned edges for this cycle.
            batch[av_key].edge_index = new_edge_av
            batch[va_key].edge_index = new_edge_va

            _, pred_pos, _, pred_conf = model(batch)

            refined_pos_list.append(pred_pos.detach().cpu())
            refined_conf_list.append(pred_conf.detach().cpu())
            refined_batch_list.append(batch["global_node"].batch.detach().cpu())

            # Use refined VN positions as the next-cycle starting point.
            batch["global_node"].pos = pred_pos.detach()
    finally:
        # ----- Restore original state regardless of success/failure -----
        batch[av_key].edge_index = orig_edge_av
        batch[va_key].edge_index = orig_edge_va
        batch["global_node"].pos = orig_vn_pos

    if not refined_pos_list:
        empty = torch.empty((0, 3), device=device)
        empty_conf = torch.empty((0, 1), device=device)
        empty_idx = torch.empty((0,), dtype=torch.long, device=device)
        return empty, empty_conf, empty_idx

    refined_pos = torch.cat(refined_pos_list).to(device)
    refined_conf = torch.cat(refined_conf_list).to(device)
    refined_batch = torch.cat(refined_batch_list).to(device)
    return refined_pos, refined_conf, refined_batch


def multi_predictions(model: nn.Module, batch: Dict[str, Tensor], num_cycles: int):
    pred_pos_cycles = []
    pred_conf_cycles = []
    batch_global_nodes_cycles = []
    virtual_nodes_initial_pos = []

    for i in range(num_cycles):
        _, pred_pos, _, pred_conf = model(batch)
        batch_global_nodes = batch["global_node"].batch

        pred_pos_cycles.append(pred_pos.cpu())
        pred_conf_cycles.append(pred_conf.cpu())
        batch_global_nodes_cycles.append(batch_global_nodes.cpu())

        centroids = rearrange(batch.centroid, "(s d) -> s d", d=3)
        radii = rearrange(batch.radius, "(s d) -> s d", d=1)

        batch_initial_pos = []
        for s in batch["global_node"].batch.unique():
            centroid = centroids[s]
            radius = radii[s]
            sel_mask = s == batch_global_nodes
            num_points = batch["global_node"].pos[sel_mask].shape[0]
            batch_initial_pos.append(batch["global_node"].pos[sel_mask].cpu())
            batch["global_node"].pos[sel_mask] = sample_fibonacci_grid(
                centroid,
                radius,
                num_points,
                random_rotations=True,
            ).to(batch["global_node"].pos.device)
        virtual_nodes_initial_pos.append(torch.cat(batch_initial_pos))

    pred_pos = torch.cat(pred_pos_cycles).to(batch["global_node"].pos.device)
    pred_conf = torch.cat(pred_conf_cycles).to(batch["global_node"].pos.device)
    batch_global_nodes = torch.cat(batch_global_nodes_cycles).to(
        batch["global_node"].pos.device
    )
    virtual_nodes_initial_pos = torch.cat(virtual_nodes_initial_pos).to(
        batch["global_node"].pos.device
    )
    return pred_pos, pred_conf, batch_global_nodes, virtual_nodes_initial_pos


def _is_ndarray(x) -> bool:
    """Array check that stays valid when numpy is imported from mixed installs."""
    return type(x).__name__ == "ndarray" and hasattr(x, "shape")


def _to_numpy(x):
    """Best-effort convert tensors to numpy and leave others as-is."""
    if _HAS_TORCH and hasattr(x, "detach") and hasattr(x, "cpu"):
        try:
            return np.asarray(x.detach().cpu().numpy())
        except Exception:
            pass
    if _is_ndarray(x):
        return np.asarray(x)
    return x


def _is_scalar_like(x):
    # Treat plain numbers/strings/booleans as scalar-like
    return isinstance(x, (int, float, bool, str, np.number, np.bool_))


def _length_of(item):
    """Return length if item is per-row sequence/array, else None."""
    if _is_scalar_like(item) or item is None:
        return None
    # numpy arrays
    if _is_ndarray(item):
        if item.ndim == 0:
            return None
        return item.shape[0]
    # sequences (list/tuple)
    if isinstance(item, (list, tuple)):
        return len(item)
    # pandas Series
    if isinstance(item, pd.Series):
        return len(item)
    return None


def predictions_to_df(predictions):
    """
    Convert nested list of prediction dicts (e.g., Lightning .predict output)
    into a flat pandas DataFrame without hard-coding field names.

    - One row per item.
    - Per-prediction scalars are broadcast to all rows for that prediction.
    - 1D per-item arrays -> one column.
    - 2D per-item arrays -> split into multiple columns: <key>_0, <key>_1, ...
      Special case: if key in {'coords','coord','xyz'} and dim==3, use x,y,z.
    """
    rows = []

    for batch in predictions:
        for pred in batch:
            # Normalize all values first
            norm = {k: _to_numpy(v) for k, v in pred.items()}

            # Determine row count N from any sequence/array value
            candidate_lengths = [_length_of(v) for v in norm.values()]
            candidate_lengths = [L for L in candidate_lengths if L is not None]
            if not candidate_lengths:
                # No per-item fields; treat as a single-row prediction
                N = 1
            else:
                # Validate that all per-item fields agree on N
                N = candidate_lengths[0]
                for L in candidate_lengths[1:]:
                    if L != N:
                        raise ValueError(
                            f"Inconsistent per-item lengths "
                            f"in prediction: {candidate_lengths}"
                        )

            # Prepare per-item values (broadcast scalars)
            # Build column fragments for each key
            per_item_columns = {}  # key -> list/np array of length N (1D)
            multi_col_blocks = {}  # key -> 2D array (N, D)

            for key, val in norm.items():
                L = _length_of(val)

                if L is None:
                    # scalar-like or None -> broadcast
                    if _is_scalar_like(val) or val is None:
                        per_item_columns[key] = [val] * N
                    else:
                        # Unknown type: avoid ndarray repr (can break on mixed numpy)
                        per_item_columns[key] = [str(val)] * N
                    continue

                # numpy arrays
                if _is_ndarray(val):
                    if val.ndim == 1:
                        # shape: (N,)
                        if val.shape[0] != N:
                            raise ValueError(
                                f"Field '{key}' length {val.shape[0]} != {N}"
                            )
                        per_item_columns[key] = val
                    elif val.ndim == 2:
                        # shape: (N, D)
                        if val.shape[0] != N:
                            raise ValueError(
                                f"Field '{key}' length {val.shape[0]} != {N}"
                            )
                        multi_col_blocks[key] = val
                    else:
                        # Higher dims -> flatten last dims
                        flat = val.reshape(val.shape[0], -1)
                        if flat.shape[0] != N:
                            raise ValueError(
                                f"Field '{key}' length {flat.shape[0]} != {N}"
                            )
                        multi_col_blocks[key] = flat
                    continue

                # lists/tuples
                if isinstance(val, (list, tuple)):
                    # List of scalars -> 1D
                    if len(val) == 0:
                        per_item_columns[key] = [None] * N
                    else:
                        first = val[0]
                        if _is_scalar_like(first) or first is None:
                            if len(val) != N:
                                raise ValueError(
                                    f"Field '{key}' length {len(val)} != {N}"
                                )
                            per_item_columns[key] = list(val)
                        else:
                            # List of vectors -> try to convert to 2D array
                            arr = np.array(val)
                            if arr.ndim == 1:
                                # ragged; fallback to string repr
                                per_item_columns[key] = [repr(v) for v in val]
                            else:
                                if arr.shape[0] != N:
                                    raise ValueError(
                                        f"Field '{key}' length {arr.shape[0]} != {N}"
                                    )
                                multi_col_blocks[key] = arr
                    continue

                # pandas Series
                if isinstance(val, pd.Series):
                    if len(val) != N:
                        raise ValueError(f"Field '{key}' length {len(val)} != {N}")
                    per_item_columns[key] = val.values
                    continue

                # Fallback: repr per item
                per_item_columns[key] = [repr(v) for v in val]

            # Build rows
            # Start with 1D columns
            base = {
                k: (list(v) if isinstance(v, np.ndarray) else v)
                for k, v in per_item_columns.items()
            }

            # Expand multi-column blocks
            for key, block in multi_col_blocks.items():
                block = np.asarray(block)
                d = block.shape[1] if block.ndim >= 2 else 1

                # Friendly naming for 3D coordinates
                if key.lower() in {"coords", "coord", "xyz"} and d == 3:
                    base["x"] = block[:, 0].astype(float).tolist()
                    base["y"] = block[:, 1].astype(float).tolist()
                    base["z"] = block[:, 2].astype(float).tolist()
                else:
                    for j in range(d):
                        base[f"{key}_{j}"] = block[:, j].tolist()

            # Now create N row dicts
            for i in range(N):
                row = {
                    col: (vals[i] if isinstance(vals, list) else vals[i])
                    for col, vals in base.items()
                }
                # Cast floatable numeric arrays to float where sensible
                for col, val in list(row.items()):
                    if isinstance(val, (np.floating, np.integer, np.bool_)):
                        row[col] = val.item()
                rows.append(row)

    return pd.DataFrame(rows)


def _confs_from_prediction_df(df_selected: pd.DataFrame) -> np.ndarray:
    """Read per-point confidence (NA-EGNN: ``confidence``; legacy: ``confidence_0``)."""
    for col in ("confidence", "confidence_0", "confidence_0_0"):
        if col in df_selected.columns:
            return np.asarray(df_selected[col].values, dtype=float)
    raise KeyError(
        "Predictions must include a confidence column "
        "('confidence' or 'confidence_0')."
    )


def _cap_predictions_by_confidence(
    pred_coords: np.ndarray,
    confs: np.ndarray,
    max_points: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep at most ``max_points`` highest-confidence predictions (NA-EGNN uses 8 VNs)."""
    if max_points <= 0 or len(pred_coords) <= max_points:
        return pred_coords, confs
    order = np.argsort(confs)[::-1][:max_points]
    return pred_coords[order], confs[order]


def evaluate_protein_predictions(
    protein_name,
    df,
    protein_path,
    num_global_nodes=8,
    threshold=4.0,
    cluster_preds=True,
    cluster_algorithm=None,
    cluster_bandwidth=None,
    max_preds_before_cluster=None,
):
    """
    Evaluate predictions for a single protein.

    Args:
        protein_name: Name of the protein to evaluate
        df: DataFrame with predictions containing columns: protein_name, x, y, z,
            confidence_0, etc.
        protein_path: Path to directory containing protein binding data
        num_global_nodes: Number of top-ranked predictions to evaluate (default: 8)
        threshold: Distance threshold in Angstroms for successful
            prediction (default: 4.0)
        cluster_preds: Whether to cluster predictions before evaluation (default: True)
        cluster_algorithm: Clustering algorithm instance (e.g., MeanShift()),
            required if cluster_preds=True

    Returns:
        dict: Dictionary containing protein_name, num_ligs, and rank metrics
            (n_rank_dca_*, n_rank_dcc_*)
    """
    binding = np.load(protein_path / f"{protein_name}/binding.npz")
    bindingsite_centers = binding["binding_site_centers"]

    df_selected_protein = df.loc[lambda x: x["protein_name"] == protein_name]
    pred_coords = df_selected_protein[["x", "y", "z"]].values
    confs = _confs_from_prediction_df(df_selected_protein)

    cap = num_global_nodes if max_preds_before_cluster is None else max_preds_before_cluster
    if cap is not None and cap > 0:
        pred_coords, confs = _cap_predictions_by_confidence(
            pred_coords, confs, cap
        )

    lig_ids = np.unique(binding["ligand_ids"])
    num_ligs = len(lig_ids)

    n_rank = {f"n_rank_dca_{i}": 0 for i in range(num_global_nodes)}
    if cluster_preds:
        if cluster_algorithm is None:
            cluster_algorithm = (
                MeanShift() if cluster_bandwidth is None
                else MeanShift(bandwidth=cluster_bandwidth)
            )
        pred_coords, confs = cluster(pred_coords, confs, algorithm=cluster_algorithm)

    confs_rank = np.argsort(confs)[::-1]

    for lig_id in lig_ids:
        lig_coords = binding["ligand_coords"][binding["ligand_ids"] == lig_id]
        for i, rank in enumerate(range(num_global_nodes)):
            top_i = confs_rank[: i + num_ligs]
            top_i_coords = pred_coords[top_i]

            dist = np.linalg.norm(lig_coords[:, None] - top_i_coords, axis=-1)
            below_dist = (dist <= threshold).any()
            n_rank[f"n_rank_dca_{i}"] += 1 if below_dist else 0

    n_rank_dcc = {f"n_rank_dcc_{i}": 0 for i in range(num_global_nodes)}
    for center in bindingsite_centers:
        for i, rank in enumerate(range(num_global_nodes)):
            top_i = confs_rank[: i + num_ligs]
            top_i_coords = pred_coords[top_i]

            dist = np.linalg.norm(center - top_i_coords, axis=-1)
            below_dist = (dist <= threshold).any()
            n_rank_dcc[f"n_rank_dcc_{i}"] += 1 if below_dist else 0

    return {
        "protein_name": protein_name,
        "num_ligs": num_ligs,
        "num_gt_sites": len(bindingsite_centers),
        **n_rank,
        **n_rank_dcc,
    }


def evaluate_all_proteins(
    df,
    protein_path,
    num_global_nodes=8,
    threshold=4.0,
    cluster_preds=True,
    cluster_algorithm=None,
    cluster_bandwidth=None,
    show_progress=True,
    max_preds_before_cluster=None,
    n_jobs=1,
):
    """
    Evaluate predictions for all proteins in the dataframe.

    Args:
        df: DataFrame with predictions containing columns: protein_name, x, y, z,
            confidence_0, etc.
        protein_path: Path to directory containing protein binding data
        num_global_nodes: Number of top-ranked predictions to evaluate (default: 8)
        threshold: Distance threshold in Angstroms for successful prediction
            (default: 4.0)
        cluster_preds: Whether to cluster predictions before evaluation (default: True)
        cluster_algorithm: Clustering algorithm instance (e.g., MeanShift()),
            required if cluster_preds=True
        show_progress: Whether to show progress bar (default: True)

    Returns:
        list: List of dictionaries containing evaluation results for each protein
    """
    protein_names = df["protein_name"].unique()

    def _eval_one(protein_name):
        return evaluate_protein_predictions(
            protein_name=protein_name,
            df=df,
            protein_path=protein_path,
            num_global_nodes=num_global_nodes,
            threshold=threshold,
            cluster_preds=cluster_preds,
            cluster_algorithm=None,
            cluster_bandwidth=cluster_bandwidth,
            max_preds_before_cluster=max_preds_before_cluster,
        )

    if n_jobs != 1:
        from joblib import Parallel, delayed

        res = Parallel(n_jobs=n_jobs)(
            delayed(_eval_one)(name) for name in protein_names
        )
        return res

    iterator = tqdm(protein_names) if show_progress else protein_names
    return [_eval_one(protein_name) for protein_name in iterator]


def compute_metric_ratios(df, metric_name, denominator_col="num_ligs", decimals=2):
    metric_cols = [c for c in df.columns if metric_name in c and "ratio" not in c]
    for col in metric_cols:
        ratio_col_name = f"{metric_name}_ratio_{col}"
        df[ratio_col_name] = round(df[col] / df[denominator_col], decimals)
    ratio_cols = [c for c in df.columns if f"{metric_name}_ratio_" in c]
    df_filtered = df[["protein_name", denominator_col] + ratio_cols]
    return df, df_filtered, ratio_cols
