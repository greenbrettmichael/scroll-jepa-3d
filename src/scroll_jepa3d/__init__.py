"""Scroll-JEPA-3D v2: Fast Single-Encoder 3D Volumetric SSL for Herculaneum CT."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from scroll_jepa3d.backbone import (
    ScrollJEPAConfig,
    ScrollJEPAModel,
    epps_pulley_sigreg_loss,
    sadl_supply_demand_loss,
)
from scroll_jepa3d.dualstream import ScrollJEPADualStream3D
from scroll_jepa3d.losses import LossWeights, MultiTaskInkLoss
from scroll_jepa3d.primitives import MultiTaskOutput, normalize_ct_tensor
from scroll_jepa3d.tangent_decoder import (
    TangentFrameSlabDecoder3D,
    build_structure_tensor_tangent_frame,
)

DEFAULT_HF_REPO = "brettmichaelgreen/scroll-jepa-3d-v2"


def load_ssl_backbone_from_hub(
    filename: str = "ssl_base_ps4_v2_jepa_best.pt",
    repo_id: str = DEFAULT_HF_REPO,
    device: str | torch.device = "cpu",
) -> tuple[ScrollJEPAModel, dict[str, Any]]:
    """Download and instantiate a pretrained Scroll-JEPA-3D v2 SSL backbone from HuggingFace."""
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(repo_id, filename))
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ScrollJEPAConfig(**ckpt["jepa_config"])
    model = ScrollJEPAModel(cfg)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.to(device).eval()
    return model, ckpt


def load_dualstream_from_hub(
    filename: str = "base_ps4_v2_192_tangentslab.pt",
    repo_id: str = DEFAULT_HF_REPO,
    device: str | torch.device = "cpu",
) -> tuple[ScrollJEPADualStream3D, dict[str, Any]]:
    """Download and instantiate a trained ScrollJEPADualStream3D model from HuggingFace."""
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(repo_id, filename))
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    jepa_cfg_dict = dict(cfg.get("jepa_config") or ckpt["jepa_config"])
    if isinstance(jepa_cfg_dict.get("global_layers"), list):
        jepa_cfg_dict["global_layers"] = tuple(jepa_cfg_dict["global_layers"])
    jepa_cfg = ScrollJEPAConfig(**jepa_cfg_dict)
    model = ScrollJEPADualStream3D(
        jepa_cfg=jepa_cfg,
        sdf_trunc=float(cfg.get("sdf_trunc", 3.0)),
        geom_scale=float(cfg.get("geom_scale", 1.0)),
        unfreeze_blocks=int(cfg.get("jepa_unfreeze_blocks", 0)),
        enable_jepa_residual=bool(cfg.get("enable_jepa_residual", True)),
        enable_factored_sheet_gate=bool(cfg.get("factored_sheet_gate", True)),
        enable_tangent_slab_decoder=bool(cfg.get("enable_tangent_slab_decoder", True)),
        dropout=float(cfg.get("dropout", 0.05)),
    )
    state = ckpt.get("ema_state") or ckpt["model_state"]
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model, ckpt


__all__ = [
    "DEFAULT_HF_REPO",
    "LossWeights",
    "MultiTaskInkLoss",
    "MultiTaskOutput",
    "ScrollJEPAConfig",
    "ScrollJEPADualStream3D",
    "ScrollJEPAModel",
    "TangentFrameSlabDecoder3D",
    "build_structure_tensor_tangent_frame",
    "epps_pulley_sigreg_loss",
    "load_dualstream_from_hub",
    "load_ssl_backbone_from_hub",
    "normalize_ct_tensor",
    "sadl_supply_demand_loss",
]
