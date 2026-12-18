"""ScrollJEPADualStream3D: Pure-3D Zero-Mesh DualStream Ink Detector on Scroll-JEPA-3D (`ps4`).

Combines:
  1. **Scroll-JEPA-3D (`ps4`, ~35 um isotropic 3D-RoPE tokens)** — 8x finer volumetric resolution
     than DinoVol (`ps8`), pretrained purely via latent-space 3D predictive JEPA + SIGReg.
  2. **Leak-Free JEPA Predictive Residual ("Ink Surprise", `z_actual - z_jepa_pred`)** — computed
     deterministically via complementary 2-pass 3D checkerboard masking (`2x2x2` tokens = `8^3` vox),
     providing a direct anomaly signal that stays quiet on predictable blank papyrus (`PHerc0800`)
     and spikes on unpredictable carbon-ink micro-relief.
  3. **Detached Macro-Geometry Stream** — fuses `ps4` JEPA tokens (`32^3`) with 7-ch 3D
     `FiberStructureTensor3D` and `DifferentialGeomStem3D` to predict non-flipping `recto_normal`,
     `recto_sdf`, and factored `P(recto | CT)`.
  4. **Full-Resolution Ink Stream + 4-Scale Curved Tangent-Plane Head (`StrokeScaleTangentHead3D`)** —
     fuses `[z_actual, z_residual, ||z_residual||]` (`32^3`) with `HighPassMicroReliefStem3D`
     (`128^3` = 9 um) and normal-orthogonal stroke rings (`r = 4, 10, 20, 36` vox).
"""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from scroll_jepa3d.backbone import ScrollJEPAConfig, ScrollJEPAModel
from scroll_jepa3d.primitives import (
    DifferentialGeomStem3D,
    FiberStructureTensor3D,
    HighPassMicroReliefStem3D,
    MultiTaskOutput,
    ResBlock3D,
    StrokeScaleTangentHead3D,
    _num_groups,
)
from scroll_jepa3d.tangent_decoder import TangentFrameSlabDecoder3D


class _UpFuse3D(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.block = ResBlock3D(in_ch + skip_ch, out_ch, dropout=dropout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
        return self.block(torch.cat([up, skip], dim=1))


class ScrollJEPADualStream3D(nn.Module):
    """Non-DinoVol pure-3D ink + geometry architecture backed by Scroll-JEPA-3D (`ps4`)."""

    def __init__(
        self,
        jepa_cfg: ScrollJEPAConfig | None = None,
        *,
        jepa_ckpt: str | Path | None = None,
        unfreeze_blocks: int = 2,
        enable_jepa_residual: bool = True,
        residual_block_tokens: int = 2,
        sdf_trunc: float = 3.0,
        geom_scale: float = 1.0,
        enable_factored_sheet_gate: bool = True,
        enable_tangent_slab_decoder: bool = False,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.sdf_trunc = float(sdf_trunc)
        self.geom_scale = float(geom_scale)
        self.enable_jepa_residual = bool(enable_jepa_residual)
        self.residual_block_tokens = int(residual_block_tokens)
        self.enable_factored_sheet_gate = bool(enable_factored_sheet_gate)
        self.enable_tangent_slab_decoder = bool(enable_tangent_slab_decoder)
        self.unfreeze_blocks = int(unfreeze_blocks)

        loaded_state: dict[str, Any] | None = None
        if jepa_ckpt is not None and Path(jepa_ckpt).exists():
            payload = torch.load(Path(jepa_ckpt), map_location="cpu", weights_only=False)
            if jepa_cfg is None and "jepa_config" in payload:
                jepa_cfg = ScrollJEPAConfig.from_dict(payload["jepa_config"])
            loaded_state = payload.get("model_state", payload)

        self.jepa_cfg = jepa_cfg or ScrollJEPAConfig(grad_checkpoint=True)
        self.jepa = ScrollJEPAModel(self.jepa_cfg)
        if loaded_state is not None:
            self.jepa.load_state_dict(loaded_state, strict=True)

        # Freeze predictor & target encoder (keep surprise baseline stable!); optionally unfreeze
        # top `unfreeze_blocks` of `context_encoder` for downstream task adaptation.
        for p in self.jepa.parameters():
            p.requires_grad_(False)
        if self.unfreeze_blocks > 0:
            n_blk = len(self.jepa.context_encoder.blocks)
            start_i = max(0, n_blk - self.unfreeze_blocks)
            for i in range(start_i, n_blk):
                for p in self.jepa.context_encoder.blocks[i].parameters():
                    p.requires_grad_(True)
                key = str(i)
                if key in self.jepa.context_encoder.global_mix:
                    for p in self.jepa.context_encoder.global_mix[key].parameters():
                        p.requires_grad_(True)
            for p in self.jepa.context_encoder.final_norm.parameters():
                p.requires_grad_(True)
            if self.jepa.macro_encoder is not None:
                for p in self.jepa.macro_encoder.parameters():
                    p.requires_grad_(True)

        dim = self.jepa_cfg.embed_dim
        self.has_macro_hierarchy = bool(self.jepa_cfg.v2_hierarchy and self.jepa.macro_encoder is not None)
        macro_dim = self.jepa_cfg.macro_dim if self.has_macro_hierarchy else 0

        # --- Multi-scale local CT stems (full-res 128^3 and half-res 64^3) ---
        self.diff_stem = DifferentialGeomStem3D(geom_scale=geom_scale)
        self.geom_stem0 = ResBlock3D(1 + self.diff_stem.out_channels, 16)
        self.geom_stem1 = ResBlock3D(16, 24)
        self.fiber_st = FiberStructureTensor3D(geom_scale=geom_scale)

        # --- Detached Macro Geometry Decoder (32^3 -> 64^3 -> 128^3) ---
        self.geom_jepa_proj = nn.Sequential(
            nn.Conv3d(dim + macro_dim + self.fiber_st.out_channels, 48, kernel_size=1, bias=False),
            nn.GroupNorm(_num_groups(48), 48),
            nn.SiLU(inplace=True),
            ResBlock3D(48, 48),
        )
        self.macro_normal_head = nn.Conv3d(48, 3, kernel_size=1)
        self.geom_up1 = _UpFuse3D(48, 24, 24)
        self.geom_up0 = _UpFuse3D(24, 16, 16)
        self.sdf_head = nn.Conv3d(16, 1, kernel_size=1)
        self.normal_refine_head = nn.Conv3d(16 + 3, 3, kernel_size=1)
        self.recto_surface_head = nn.Sequential(
            nn.Conv3d(16 + 3, 16, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_num_groups(16), 16),
            nn.SiLU(inplace=True),
            nn.Conv3d(16, 1, kernel_size=1),
        )

        # --- Ink Stream: JEPA `z_actual` + Leak-Free Predictive Residual `z_actual - z_pred` ---
        self.ink_z_proj = nn.Sequential(
            nn.Conv3d(dim, 32, kernel_size=1, bias=False),
            nn.GroupNorm(_num_groups(32), 32),
            nn.SiLU(inplace=True),
        )
        if self.enable_jepa_residual:
            self.ink_res_proj = nn.Sequential(
                nn.Conv3d(dim + 1, 32, kernel_size=1, bias=False),
                nn.GroupNorm(_num_groups(32), 32),
                nn.SiLU(inplace=True),
            )
            self.res_gate = nn.Parameter(torch.tensor(1.0))
            if self.jepa_cfg.enable_discontinuity_gate:
                # Counterfactual discontinuity gate (Paper 5): softly damps residual spikes at sharp air cracks/voids
                self.disc_gate_conv = nn.Conv3d(2, 1, kernel_size=1)
                nn.init.zeros_(self.disc_gate_conv.weight)
                nn.init.constant_(self.disc_gate_conv.bias, 1.5)  # starts ~0.82 pass-through on intact papyrus
            else:
                self.disc_gate_conv = None
            ink_q_in = 64
        else:
            self.ink_res_proj = None
            self.res_gate = None
            self.disc_gate_conv = None
            ink_q_in = 32

        self.ink_q_block = ResBlock3D(ink_q_in, 48, dropout=dropout)

        self.micro_stem = HighPassMicroReliefStem3D(sdf_trunc=sdf_trunc)
        self.ink_stem0 = ResBlock3D(1 + self.micro_stem.out_channels, 16)
        self.ink_stem1 = ResBlock3D(16, 24)
        self.ink_up1 = _UpFuse3D(48, 24, 24, dropout=dropout)
        self.ink_up0 = _UpFuse3D(24, 16, 20, dropout=dropout)

        # Geometry conditioning into ink stream (strictly detached!)
        self.geom_to_ink = nn.Sequential(
            nn.Conv3d(16 + 5, 16, kernel_size=1, bias=False),
            nn.GroupNorm(_num_groups(16), 16),
            nn.SiLU(inplace=True),
        )
        self.ink_fuse = ResBlock3D(20 + 16, 20, dropout=dropout)

        self.coherence_head = StrokeScaleTangentHead3D(
            20,
            proj_ch=8,
            sdf_trunc=sdf_trunc,
            geom_scale=geom_scale,
            use_sdf_gate=False,
        )
        self.tangent_slab_decoder: TangentFrameSlabDecoder3D | None = None
        self.tangent_slab_logit_head: nn.Sequential | None = None
        if self.enable_tangent_slab_decoder:
            self.tangent_slab_decoder = TangentFrameSlabDecoder3D(
                out_channels=12,
                geom_scale=geom_scale,
                sdf_trunc=sdf_trunc,
            )
            self.tangent_slab_logit_head = nn.Sequential(
                nn.Conv3d(20 + 12, 16, kernel_size=1, bias=False),
                nn.GroupNorm(_num_groups(16), 16),
                nn.SiLU(inplace=True),
                nn.Conv3d(16, 1, kernel_size=1),
            )
            # Zero-init final projection so warm-starting from any checkpoint begins smoothly
            nn.init.zeros_(self.tangent_slab_logit_head[-1].weight)
            nn.init.zeros_(self.tangent_slab_logit_head[-1].bias)
        if self.enable_factored_sheet_gate:
            self.sheet_gate_gamma = nn.Parameter(torch.tensor(1.0))

    def backbone_parameters(self) -> list[nn.Parameter]:
        """Trainable JEPA encoder parameters (receive differential `backbone_lr_mult`)."""
        return [p for p in self.jepa.parameters() if p.requires_grad]

    def head_parameters(self) -> list[nn.Parameter]:
        """All downstream geometry + JEPA-residual ink head parameters."""
        bb_ids = {id(p) for p in self.jepa.parameters()}
        return [p for p in self.parameters() if p.requires_grad and id(p) not in bb_ids]

    def forward(self, x: torch.Tensor) -> MultiTaskOutput:
        # 1. Extract ps4 JEPA features (context_encoder, optionally partially unfrozen) + H-JEPA Level-2 macro latents
        ctx_grad = nullcontext() if self.unfreeze_blocks > 0 else torch.no_grad()
        with ctx_grad:
            z_ctx_grid = self.jepa.context_encoder(x, mask_bool=None, sparse_drop=False)
            assert isinstance(z_ctx_grid, torch.Tensor)
            z_ctx = z_ctx_grid.permute(0, 4, 1, 2, 3).contiguous()
            if self.has_macro_hierarchy and self.jepa.macro_encoder is not None:
                z_macro_grid = self.jepa.macro_encoder(z_ctx_grid, vis_l1=None, macro_mask_bool=None, return_pre_norm=False)
                assert isinstance(z_macro_grid, torch.Tensor)
                z_macro_up = F.interpolate(
                    z_macro_grid.permute(0, 4, 1, 2, 3).contiguous(),
                    size=z_ctx.shape[2:],
                    mode="trilinear",
                    align_corners=False,
                )
            else:
                z_macro_up = None

        # 2. Compute deterministic leak-free JEPA predictive residual from target + predictor
        if self.enable_jepa_residual:
            with torch.no_grad():
                _, z_res, surprise_mag = self.jepa.compute_leak_free_residual(
                    x,
                    block_tokens=self.residual_block_tokens,
                    use_target_encoder=True,
                )
        else:
            z_res, surprise_mag = None, None

        # 3. Detached Macro-Geometry Stream
        diff_feats, _ = self.diff_stem(x)
        g0 = self.geom_stem0(torch.cat([x, diff_feats], dim=1))  # (B, 16, D, H, W)
        g1 = self.geom_stem1(F.avg_pool3d(g0, kernel_size=2, stride=2))  # (B, 24, D/2, H/2, W/2)
        st_q = self.fiber_st(x)  # (B, 7, D/4, H/4, W/4)
        if st_q.shape[2:] != z_ctx.shape[2:]:
            st_q = F.interpolate(st_q, size=z_ctx.shape[2:], mode="trilinear", align_corners=False)

        if z_macro_up is not None:
            gq_in = torch.cat([z_ctx.detach(), z_macro_up.detach(), st_q], dim=1)
        else:
            gq_in = torch.cat([z_ctx.detach(), st_q], dim=1)
        gq = self.geom_jepa_proj(gq_in)
        del z_macro_up, gq_in
        n_macro_q = F.normalize(self.macro_normal_head(gq), dim=1, eps=1e-6)
        n_macro = F.normalize(
            F.interpolate(n_macro_q, size=x.shape[2:], mode="trilinear", align_corners=False),
            dim=1,
            eps=1e-6,
        )

        gd1 = self.geom_up1(gq, g1)
        gd0 = self.geom_up0(gd1, g0)
        del diff_feats, g0, g1, st_q, gq, n_macro_q, gd1
        recto_sdf = torch.tanh(self.sdf_head(gd0)) * self.sdf_trunc
        n_delta = self.normal_refine_head(torch.cat([gd0, n_macro], dim=1))
        recto_normal = F.normalize(n_macro + 0.35 * n_delta, dim=1, eps=1e-6)
        del n_macro, n_delta

        # Signed normal directional CT derivative dn_ct = -(grad_ct . n) -> + on recto, - on verso
        g_ct = DifferentialGeomStem3D._grad3d(x.float()).to(dtype=x.dtype)
        dn_ct = -(g_ct * recto_normal.detach()).sum(dim=1, keepdim=True)
        del g_ct

        sdf_norm = recto_sdf / max(self.sdf_trunc, 1e-6)
        sheet_logits = self.recto_surface_head(torch.cat([gd0, sdf_norm, sdf_norm.abs(), dn_ct], dim=1))
        sheet_prob = torch.sigmoid(sheet_logits)
        del dn_ct, sheet_logits

        # 4. Ink Stream (ps4 JEPA + Leak-Free Surprise Residual + Full-Res Micro-Relief + 4-Scale Tangent Head)
        iz = self.ink_z_proj(z_ctx)
        del z_ctx
        if self.enable_jepa_residual and self.ink_res_proj is not None and z_res is not None and surprise_mag is not None:
            res_in = torch.cat([z_res, surprise_mag], dim=1)
            if self.disc_gate_conv is not None:
                # Counterfactual discontinuity confidence: damp surprise spikes on sharp CT cracks/voids
                ct_q = F.adaptive_avg_pool3d(x.float(), output_size=z_res.shape[2:])
                g_q = DifferentialGeomStem3D._grad3d(ct_q).pow(2).sum(dim=1, keepdim=True).add(1e-6).sqrt()
                c_gate = torch.sigmoid(self.disc_gate_conv(torch.cat([ct_q, g_q], dim=1).to(dtype=res_in.dtype)))
                res_in = res_in * c_gate
            ir = self.ink_res_proj(res_in) * self.res_gate
            iq_in = torch.cat([iz, ir], dim=1)
            del ir, res_in
        else:
            iq_in = iz
        del z_res, surprise_mag, iz
        iq = self.ink_q_block(iq_in)
        del iq_in

        m0 = self.ink_stem0(
            torch.cat([x, self.micro_stem(x, recto_sdf.detach(), recto_normal.detach())], dim=1)
        )  # (B, 16, D, H, W)
        m1 = self.ink_stem1(F.avg_pool3d(m0, kernel_size=2, stride=2))  # (B, 24, D/2, H/2, W/2)
        id1 = self.ink_up1(iq, m1)
        id0 = self.ink_up0(id1, m0)
        del iq, m0, m1, id1

        g_cond = self.geom_to_ink(
            torch.cat(
                [
                    gd0.detach(),
                    sdf_norm.detach(),
                    sdf_norm.abs().detach(),
                    recto_normal.detach(),
                ],
                dim=1,
            )
        )
        i_feat = self.ink_fuse(torch.cat([id0, g_cond], dim=1))
        del gd0, sdf_norm, id0, g_cond

        cond_ink_logits = self.coherence_head(
            x,
            i_feat,
            recto_sdf.detach(),
            recto_normal.detach(),
        )
        if self.tangent_slab_decoder is not None and self.tangent_slab_logit_head is not None:
            slab_feat = self.tangent_slab_decoder(x, recto_sdf, recto_normal, sheet_prob)
            cond_ink_logits = cond_ink_logits + self.tangent_slab_logit_head(
                torch.cat([i_feat, slab_feat], dim=1)
            )

        if self.enable_factored_sheet_gate:
            gamma = F.softplus(self.sheet_gate_gamma)
            # Same normalized log-prob gate as DinoVolDualStreamV3: 0 when P(recto) >= 0.5
            gate = gamma * torch.log((sheet_prob.detach() / 0.5).clamp(min=1e-4, max=1.0))
            ink_logits = cond_ink_logits + gate
        else:
            ink_logits = cond_ink_logits

        return MultiTaskOutput(
            ink_logits=ink_logits,
            recto_sdf=recto_sdf,
            recto_normal=recto_normal,
            sheet_prob=sheet_prob,
            cond_ink_logits=cond_ink_logits,
        )

    def predict_ink_prob(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(x).ink_logits)
