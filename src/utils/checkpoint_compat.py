"""Checkpoint key aliases for loading weights from pre-release training runs."""

from __future__ import annotations

from typing import Any, Dict, MutableMapping


def _replace_substring(key: str, old: str, new: str) -> str:
    return key.replace(old, new) if old in key else key


# Order: more specific submodule names first.
_STATE_DICT_SUBSTRINGS = (
    ("shared_aa_gda", "shared_aa_naatt"),
    ("aa_gda_modules", "aa_naatt_modules"),
    ("shared_gda", "shared_naatt"),
    ("gda_modules", "naatt_modules"),
)


_BACKBONE_HPARAM_RENAMES = {
    "num_gda_heads": "num_naatt_heads",
    "gda_feat_temperature_init": "naatt_feat_temperature_init",
    "gda_spatial_temperature_init": "naatt_spatial_temperature_init",
    "gda_dropout": "naatt_dropout",
    "gda_use_feature_proj": "naatt_use_feature_proj",
    "num_reverse_gda_heads": "num_reverse_naatt_heads",
    "reverse_gda_feat_temperature_init": "reverse_naatt_feat_temperature_init",
    "reverse_gda_spatial_temperature_init": "reverse_naatt_spatial_temperature_init",
    "reverse_gda_dropout": "reverse_naatt_dropout",
    "num_aa_gda_heads": "num_aa_naatt_heads",
    "aa_gda_feat_temperature_init": "aa_naatt_feat_temperature_init",
    "aa_gda_spatial_temperature_init": "aa_naatt_spatial_temperature_init",
    "aa_gda_dropout": "aa_naatt_dropout",
}

_BACKBONE_TARGET_REPLACES = (
    ("src.models.va_egnn.VAEGNN", "src.models.na_egnn.NAEGNN"),
    ("src.models.va_egnn", "src.models.na_egnn"),
)


def normalize_attention_type(value: str) -> str:
    """Map legacy config value ``gda`` to paper term ``naatt``."""
    if value == "gda":
        return "naatt"
    return value


def sanitize_backbone_hparams(backbone: MutableMapping[str, Any]) -> None:
    """In-place rename of legacy backbone hyper-parameters (from old checkpoints)."""
    if "use_av_gda" in backbone:
        use_av = bool(backbone.pop("use_av_gda"))
        backbone.setdefault(
            "atom_vn_attention_type", "naatt" if use_av else "none"
        )

    for old, new in _BACKBONE_HPARAM_RENAMES.items():
        if old in backbone and new not in backbone:
            backbone[new] = backbone.pop(old)

    for key in ("atom_atom_attention_type", "atom_vn_attention_type", "reverse_attention_type"):
        if key in backbone and isinstance(backbone[key], str):
            backbone[key] = normalize_attention_type(backbone[key])

    target = backbone.get("_target_")
    if isinstance(target, str):
        for old, new in _BACKBONE_TARGET_REPLACES:
            if old in target:
                backbone["_target_"] = target.replace(old, new)
                break


def remap_state_dict(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Return a new state dict with NaAtt module key names."""
    out: Dict[str, Any] = {}
    for key, value in state_dict.items():
        new_key = key
        for old, new in _STATE_DICT_SUBSTRINGS:
            new_key = _replace_substring(new_key, old, new)
        out[new_key] = value
    return out


def remap_lightning_checkpoint(checkpoint: MutableMapping[str, Any]) -> None:
    """In-place patch for Lightning ``load_from_checkpoint`` / ``Trainer.test(ckpt_path=...)``."""
    if "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
        checkpoint["state_dict"] = remap_state_dict(checkpoint["state_dict"])

    hp = checkpoint.get("hyper_parameters")
    if isinstance(hp, dict):
        backbone = hp.get("backbone")
        if isinstance(backbone, dict):
            sanitize_backbone_hparams(backbone)