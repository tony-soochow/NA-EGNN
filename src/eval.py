from pathlib import Path
from typing import Any, Dict, List, Tuple

import hydra
import lightning as pl
import pandas as pd
import rootutils
import torch
from einops._torch_specific import allow_ops_in_compiled_graph
from lightning import LightningDataModule, LightningModule, Trainer
from lightning.pytorch.loggers import Logger
from omegaconf import DictConfig, OmegaConf
from tqdm.auto import tqdm

allow_ops_in_compiled_graph()

torch.set_float32_matmul_precision("high")

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)


from src.utils import (  # noqa: E402
    RankedLogger,
    extras,
    instantiate_loggers,
    load_ckpt_path,
    load_run_config_from_wb,
    log_hyperparameters,
    merge_config_section,
    task_wrapper,
)
from src.utils.misc import (  # noqa: E402
    compute_metric_ratios,
    evaluate_all_proteins,
    predictions_to_df,
)

log = RankedLogger(__name__, rank_zero_only=True)


def _sanitize_backbone_hparams(backbone: DictConfig) -> DictConfig:
    """Map legacy checkpoint backbone keys to the current ``NAEGNN`` / NaAtt API."""
    from src.utils.checkpoint_compat import sanitize_backbone_hparams

    bb = OmegaConf.to_container(backbone, resolve=True)
    if not isinstance(bb, dict):
        return backbone
    sanitize_backbone_hparams(bb)
    return OmegaConf.create(bb)


def _family(target: str) -> str:
    t = target.lower()
    # Accept checkpoints saved under earlier module paths (development → release).
    if "na_egnn" in t or "naegnn" in t or "va_egnn" in t or "vaegnn" in t:
        return "na_egnn"
    return t


def merge_model_hparams_from_ckpt(cfg: DictConfig) -> None:
    """Align ``cfg.model`` with checkpoint hparams; refuse architecture mix-ups."""
    if not cfg.get("merge_ckpt_hparams", False):
        return
    ckpt_path = Path(cfg.ckpt_path)
    if not ckpt_path.is_file():
        return
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    saved = payload.get("hyper_parameters")
    if not saved:
        log.warning("Checkpoint has no hyper_parameters; using config defaults.")
        return
    saved_model = OmegaConf.create(saved)
    if "backbone" in saved_model:
        saved_bb = _sanitize_backbone_hparams(saved_model.backbone)
        cfg.model.backbone = OmegaConf.merge(cfg.model.backbone, saved_bb)
    for key in ("scaling_factor", "threshold", "use_esm_embeddings", "use_res_depths"):
        if key in saved_model:
            cfg.model[key] = saved_model[key]

    cfg_target = str(OmegaConf.select(cfg, "model.backbone._target_", default=""))
    saved_bb = saved.get("backbone") if isinstance(saved, dict) else None
    saved_target = (
        str(saved_bb.get("_target_", "")) if isinstance(saved_bb, dict) else ""
    )
    cfg_fam, ckpt_fam = _family(cfg_target), _family(saved_target)
    if cfg_fam and ckpt_fam and cfg_fam != ckpt_fam:
        raise ValueError(
            f"Model/config mismatch: cfg backbone={cfg_target!r} ({cfg_fam}) vs "
            f"checkpoint backbone={saved_target!r} ({ckpt_fam}). "
            "Refusing to load checkpoint into a different backbone family."
        )
    log.info(
        "Merged model hparams from %s (cfg=%s, ckpt=%s)",
        ckpt_path,
        cfg_target,
        saved_target or "?",
    )


@task_wrapper
def evaluate(cfg: DictConfig) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Evaluates given checkpoint on a datamodule testset.

    This method is wrapped in optional @task_wrapper decorator, that controls the
    behavior during failure. Useful for multiruns, saving info about the crash, etc.

    :param cfg: DictConfig configuration composed by Hydra.
    :return: Tuple[dict, dict] with metrics and dict with all instantiated objects.
    """
    assert cfg.ckpt_path

    merge_model_hparams_from_ckpt(cfg)

    if cfg.get("seed"):
        pl.seed_everything(cfg.seed, workers=True)

    log.info(f"Instantiating datamodule <{cfg.data._target_}>")
    datamodule: LightningDataModule = hydra.utils.instantiate(cfg.data)

    log.info(f"Instantiating model <{cfg.model._target_}>")
    model: LightningModule = hydra.utils.instantiate(cfg.model)

    log.info("Instantiating loggers...")
    logger: List[Logger] = instantiate_loggers(cfg.get("logger"))

    log.info(f"Instantiating trainer <{cfg.trainer._target_}>")
    trainer: Trainer = hydra.utils.instantiate(cfg.trainer, logger=logger)

    object_dict = {
        "cfg": cfg,
        "datamodule": datamodule,
        "model": model,
        "logger": logger,
        "trainer": trainer,
    }

    if logger:
        log.info("Logging hyperparameters!")
        log_hyperparameters(object_dict)
    else:
        log.info("No logger configured; hyperparameters not uploaded.")

    run_dir = Path(hydra.core.hydra_config.HydraConfig.get().runtime.output_dir)
    metrics_summary_rows: List[Dict[str, Any]] = []

    for (
        dataloader_name,
        dataloader_index,
    ) in tqdm(datamodule.test_dataloader_indices.items()):
        log.info(f"Evaluating {dataloader_name}...")
        dataloader = datamodule.test_dataloader()[dataloader_index]
        dataset = dataloader.dataset

        predictions = trainer.predict(
            model=model,
            dataloaders=dataloader,
            ckpt_path=cfg.ckpt_path,
        )
        predictions_df = predictions_to_df(predictions)
        predictions_df.to_csv(
            run_dir / f"predictions_{dataloader_name}.csv", index=False
        )

        paper_aligned = bool(cfg.get("eval", {}).get("paper_aligned", False))
        max_cap = 0 if paper_aligned else None
        cluster_bandwidth = cfg.get("eval", {}).get("cluster_bandwidth", None)
        eval_n_jobs = 1
        if paper_aligned:
            bw = cfg.get("eval", {}).get("cluster_bandwidth", None)
            cluster_bandwidth = None if bw is None else float(bw)
            eval_n_jobs = int(cfg.get("eval", {}).get("n_jobs", -1))

        res = evaluate_all_proteins(
            df=predictions_df,
            protein_path=Path(dataset.raw_dir),
            num_global_nodes=8,
            max_preds_before_cluster=max_cap,
            cluster_bandwidth=cluster_bandwidth,
            n_jobs=eval_n_jobs,
        )
        df_res = pd.DataFrame(res)
        _, df_rank_dca, dca_ratio_cols = compute_metric_ratios(df_res, "dca")
        if paper_aligned and "num_gt_sites" in df_res.columns:
            df_rank_dcc = df_res[["protein_name", "num_gt_sites", "n_rank_dcc_0"]].copy()
            df_rank_dcc["dcc_ratio_n_rank_dcc_0"] = (
                df_rank_dcc["n_rank_dcc_0"] / df_rank_dcc["num_gt_sites"]
            )
            dcc_ratio_cols = ["dcc_ratio_n_rank_dcc_0"]
        else:
            _, df_rank_dcc, dcc_ratio_cols = compute_metric_ratios(df_res, "dcc")

        dca_mean = df_rank_dca[dca_ratio_cols].mean(axis=0).to_dict()
        dcc_mean = df_rank_dcc[dcc_ratio_cols].mean(axis=0).to_dict()

        summary_row: Dict[str, Any] = {"dataset": dataloader_name}
        for k, v in dca_mean.items():
            suffix = k.removeprefix("dca_ratio_n_rank_dca_")
            summary_row[f"DCA_{suffix}"] = v
        for k, v in dcc_mean.items():
            suffix = k.removeprefix("dcc_ratio_n_rank_dcc_")
            summary_row[f"DCC_{suffix}"] = v
        metrics_summary_rows.append(summary_row)

        prefixed = {
            **{f"{dataloader_name}/{k}": v for k, v in dca_mean.items()},
            **{f"{dataloader_name}/{k}": v for k, v in dcc_mean.items()},
        }
        if logger:
            # One log call per dataset so CSVLogger gets a single dense row (not DCA/DCC split).
            logger[0].log_metrics(prefixed)
        else:
            log.info("%s DCA metrics: %s", dataloader_name, dca_mean)
            log.info("%s DCC metrics: %s", dataloader_name, dcc_mean)

    if metrics_summary_rows:
        summary_path = run_dir / "metrics_summary.csv"
        pd.DataFrame(metrics_summary_rows).to_csv(summary_path, index=False)
        log.info("Wrote readable metrics table to %s", summary_path)

    metric_dict = trainer.callback_metrics
    return metric_dict, object_dict


@hydra.main(version_base="1.3", config_path="../configs", config_name="eval.yaml")
def main(cfg: DictConfig) -> None:
    """Main entry point for evaluation.

    :param cfg: DictConfig configuration composed by Hydra.
    """
    wandb_id = cfg.get("wandb_run_id")
    if wandb_id:
        cfg_wandb = load_run_config_from_wb(
            entity=cfg.wandb_entity,
            project=cfg.wandb_project,
            run_id=wandb_id,
        )

        merge_config_section(cfg, cfg_wandb, "model")
        merge_config_section(cfg, cfg_wandb, "data")

        cfg.ckpt_path = load_ckpt_path(
            ckpt_dir=cfg_wandb.callbacks.model_checkpoint.dirpath,
            last=cfg.ckpt_last,
        )
    else:
        if not cfg.get("ckpt_path"):
            raise ValueError(
                "Local eval: set a checkpoint with ckpt_path=/path/to/file.ckpt "
                "(or use wandb_run_id=... for W&B-based eval)."
            )

    extras(cfg)
    evaluate(cfg)


if __name__ == "__main__":
    main()
