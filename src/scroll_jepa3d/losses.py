"""Multi-task 3D thin-recto ink & 3D coherence losses with ink-column anti-bleed & tangential TV."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from scroll_jepa3d.primitives import MultiTaskOutput


@dataclass(frozen=True)
class LossWeights:
    ink_bce: float = 1.0
    ink_dice: float = 1.0
    focal_gamma: float = 1.5
    pos_weight: float = 2.0
    bleed_weight: float = 0.5
    ink_bleed_mult: float = 3.0
    sdf_weight: float = 0.35
    sheet_weight: float = 1.5
    air_neg_weight: float = 0.35
    sheet_sigma_gt: float = 0.75
    normal_weight: float = 0.25
    tangential_tv_weight: float = 0.1
    blank_topk_weight: float = 0.0


class MultiTaskInkLoss(nn.Module):
    """3-state masked Focal-BCE + Soft Dice + Ink-Column Anti-Bleed + Geometry/Surfel + Tangential TV.

    - Strictly ignores voxels where `ink_target == -1` (unlabeled wraps & transition buffers).
    - Applies `ink_bleed_mult`x stronger anti-bleed directly above/below positive ink strokes
      (`bleed_zone_mask == 2`) vs. background off-recto shells (`bleed_zone_mask == 1`).
    - When `out.sheet_prob` & `out.cond_ink_logits` are present (factored 3D Gaussian surfel
      splatting), supervises `sheet_prob` purely on geometry (`exp(-0.5 * (sdf / sheet_sigma_gt)^2)`
      on labeled sheets + `0.0` in off-sheet shells & deep air gaps `ct_norm < -1.35`), and
      supervises `cond_ink_logits` purely on on-sheet ink discrimination (`valid_ink`), preventing
      non-ink recto voxels from suppressing sheet opacity.
    - Applies normal-projected tangential TV (`||grad(p) - (grad(p).n) n||`) on the recto sheet
      to promote coherent 3D letter strokes along curved papyrus without any cross-sheet smoothing.
    """

    def __init__(self, weights: LossWeights | None = None, *, sdf_trunc: float = 3.0) -> None:
        super().__init__()
        self.w = weights or LossWeights()
        self.sdf_trunc = float(sdf_trunc)

    @staticmethod
    def _tangential_tv_loss(
        probs: torch.Tensor,  # (B, D, H, W)
        recto_sdf: torch.Tensor,  # (B, D, H, W)
        recto_normal: torch.Tensor,  # (B, 3, D, H, W)
        sheet_mask: torch.Tensor,  # (B, D, H, W)
        sdf_trunc: float = 3.0,
    ) -> torch.Tensor:
        """Charbonnier TV projected onto the local sheet tangent plane (zero normal smoothing)."""
        # Forward finite differences on interior (B, D-1, H-1, W-1)
        gz = probs[:, 1:, :-1, :-1] - probs[:, :-1, :-1, :-1]
        gy = probs[:, :-1, 1:, :-1] - probs[:, :-1, :-1, :-1]
        gx = probs[:, :-1, :-1, 1:] - probs[:, :-1, :-1, :-1]

        slab_r = 1.25 * (float(sdf_trunc) / 3.0)
        slab = (sheet_mask[:, :-1, :-1, :-1] > 0) & (recto_sdf[:, :-1, :-1, :-1].abs() <= slab_r)
        if not slab.any():
            return torch.zeros((), device=probs.device)

        nz = recto_normal[:, 0, :-1, :-1, :-1][slab]
        ny = recto_normal[:, 1, :-1, :-1, :-1][slab]
        nx = recto_normal[:, 2, :-1, :-1, :-1][slab]

        gz_s, gy_s, gx_s = gz[slab], gy[slab], gx[slab]
        g_dot_n = gz_s * nz + gy_s * ny + gx_s * nx
        # Tangent component: grad - (grad . n) n
        tz = gz_s - g_dot_n * nz
        ty = gy_s - g_dot_n * ny
        tx = gx_s - g_dot_n * nx
        tang_norm = torch.sqrt(tz * tz + ty * ty + tx * tx + 1e-6)
        return tang_norm.mean()

    def forward(
        self,
        out: MultiTaskOutput,
        *,
        ink_target: torch.Tensor,  # (B, D, H, W) int8/long in {-1, 0, 1}
        bleed_zone_mask: torch.Tensor,  # (B, D, H, W) uint8 in {0, 1=bg_bleed, 2=ink_column_bleed}
        recto_sdf: torch.Tensor,  # (B, D, H, W) float32
        recto_normal: torch.Tensor,  # (B, 3, D, H, W) float32
        sheet_mask: torch.Tensor,  # (B, D, H, W) uint8/bool
        ct_norm: torch.Tensor | None = None,  # (B, 1, D, H, W) optional for air-gap suppression
    ) -> tuple[torch.Tensor, dict[str, float]]:
        joint_logits = out.ink_logits[:, 0].float()  # (B, D, H, W)
        joint_probs = torch.sigmoid(joint_logits)
        # With the normalized log-prob recto gate (gate = 0 when sheet_prob >= 0.5),
        # supervising joint_logits directly calibrates final output probabilities for Dice@0.5
        # while still letting sheet_prob train 100% purely on geometry (since sheet_prob is detached).
        ink_sup_logits = joint_logits
        ink_sup_probs = joint_probs
        device = joint_logits.device

        # 1. Masked Focal-BCE + Masked Soft Dice on supervised recto voxels (ink_target >= 0)
        valid_ink = ink_target >= 0
        if valid_ink.any():
            l_v = ink_sup_logits[valid_ink]
            y_v = (ink_target[valid_ink] > 0).float()
            p_v = ink_sup_probs[valid_ink]

            bce_raw = F.binary_cross_entropy_with_logits(l_v, y_v, reduction="none")
            pt = torch.where(y_v > 0.5, p_v, 1.0 - p_v)
            focal = (1.0 - pt).pow(self.w.focal_gamma)
            pw = torch.where(y_v > 0.5, torch.full_like(y_v, self.w.pos_weight), torch.ones_like(y_v))
            loss_bce = (focal * pw * bce_raw).mean()

            if y_v.sum() > 0:
                inter = (p_v * y_v).sum()
                denom = p_v.sum() + y_v.sum() + 1.0
                loss_dice = 1.0 - (2.0 * inter + 1.0) / denom
            else:
                loss_dice = torch.zeros((), device=device)

            # 1b. Hard-Negative Top-k Blank-Recto FP Suppression (directly targets exposed
            # blank papyrus / air-gap FPs like PHerc0800_blank where Dice has zero gradient!)
            if self.w.blank_topk_weight > 0.0:
                neg_mask = y_v < 0.5
                if neg_mask.any():
                    l_neg = l_v[neg_mask]
                    p_neg = p_v[neg_mask]
                    k = max(32, int(0.05 * l_neg.numel()))
                    k = min(k, l_neg.numel())
                    top_l, _ = torch.topk(l_neg, k)
                    top_p = torch.sigmoid(top_l)
                    # Extra 2x weight on 100% blank cubes (y_v.sum() == 0, e.g. PHerc0800)
                    blank_mult = 2.0 if float(y_v.sum().item()) == 0.0 else 1.0
                    loss_blank_topk = blank_mult * (
                        F.binary_cross_entropy_with_logits(top_l, torch.zeros_like(top_l))
                        + 0.5 * (top_p * top_p).mean()
                    )
                else:
                    loss_blank_topk = torch.zeros((), device=device)
            else:
                loss_blank_topk = torch.zeros((), device=device)
        else:
            loss_bce = torch.zeros((), device=device)
            loss_dice = torch.zeros((), device=device)
            loss_blank_topk = torch.zeros((), device=device)

        # 2. Explicit Off-Recto Anti-Bleed Penalty on |d| in [2, 4] vox
        # Weight ink-column off-recto shells (==2) stronger to pinch positive strokes onto |d|<=1.
        bleed_m = bleed_zone_mask > 0
        if self.w.bleed_weight > 0.0 and bleed_m.any():
            l_b = joint_logits[bleed_m]
            p_b = joint_probs[bleed_m]
            b_kind = bleed_zone_mask[bleed_m]
            bw = torch.where(
                b_kind >= 2,
                torch.full_like(l_b, self.w.ink_bleed_mult),
                torch.ones_like(l_b),
            )
            per_vox = F.binary_cross_entropy_with_logits(
                l_b, torch.zeros_like(l_b), reduction="none"
            ) + 0.5 * (p_b * p_b)
            loss_bleed = (bw * per_vox).sum() / bw.sum().clamp(min=1.0)
            # Also push pre-gate conditional ink logits down off-recto so both streams pinch strokes!
            if out.cond_ink_logits is not None:
                lc_b = out.cond_ink_logits[:, 0].float()[bleed_m]
                pc_b = torch.sigmoid(lc_b)
                per_vox_c = F.binary_cross_entropy_with_logits(
                    lc_b, torch.zeros_like(lc_b), reduction="none"
                ) + 0.5 * (pc_b * pc_b)
                loss_bleed = loss_bleed + 0.5 * (bw * per_vox_c).sum() / bw.sum().clamp(min=1.0)
        else:
            loss_bleed = torch.zeros((), device=device)

        # 3. Auxiliary Multi-Task Geometry / Gaussian Surfel Losses
        sm = sheet_mask > 0
        if out.recto_sdf is not None and self.w.sdf_weight > 0.0 and sm.any():
            pred_sdf = out.recto_sdf[:, 0].float()[sm] / self.sdf_trunc
            gt_sdf = recto_sdf.float()[sm] / self.sdf_trunc
            loss_sdf = F.smooth_l1_loss(pred_sdf, gt_sdf, beta=0.25)
        else:
            loss_sdf = torch.zeros((), device=device)

        if out.sheet_prob is not None and self.w.sheet_weight > 0.0:
            sp_full = out.sheet_prob[:, 0].float().clamp(1e-4, 1.0 - 1e-4)
            loss_sheet = torch.zeros((), device=device)
            if sm.any():
                sp_sm = sp_full[sm]
                g_gt = torch.exp(-0.5 * (recto_sdf.float()[sm] / self.w.sheet_sigma_gt) ** 2)
                # Balance the ~1:8 recto-core vs off-sheet voxel ratio + Soft Dice for sharp peak ~0.8+
                w_core = torch.where(g_gt > 0.55, torch.full_like(g_gt, 5.0), torch.ones_like(g_gt))
                bce_raw = -(g_gt * torch.log(sp_sm) + (1.0 - g_gt) * torch.log(1.0 - sp_sm))
                bce_sheet = (w_core * bce_raw).sum() / w_core.sum().clamp_min(1.0)
                inter_s = (sp_sm * g_gt).sum()
                dice_sheet = 1.0 - (2.0 * inter_s + 1.0) / (sp_sm.sum() + g_gt.sum() + 1.0)
                loss_sheet = loss_sheet + bce_sheet + 0.75 * dice_sheet
            # Push sheet_prob -> 0 sharply across the off-sheet bleed shell (|d| in [2, 4])
            if bleed_m.any():
                sp_ob = sp_full[bleed_m]
                loss_sheet = loss_sheet + 0.85 * (
                    (-torch.log((1.0 - sp_ob).clamp_min(1e-4))).mean() + 0.5 * (sp_ob * sp_ob).mean()
                )
            if ct_norm is not None and self.w.air_neg_weight > 0.0:
                air_m = (~sm) & (ink_target == -1) & (ct_norm[:, 0].float() < -0.95)
                if air_m.any():
                    sp_air = sp_full[air_m]
                    loss_sheet = loss_sheet + self.w.air_neg_weight * (
                        -torch.log((1.0 - sp_air).clamp_min(1e-4))
                    ).mean()
        else:
            loss_sheet = torch.zeros((), device=device)

        # 3b. Unsupervised deep empty-air suppression (ct_norm < -1.35):
        # Guaranteed empty air gaps cannot contain ink. Do NOT push |recto_sdf| on air_m
        # (because air_m covers ~30% of the cube vs ~5% sheet_mask, pushing |sdf| biases
        # sdf_head positive by +1.3 vox and shifts the d=0 zero-crossing into the verso!).
        loss_air = torch.zeros((), device=device)
        if ct_norm is not None and self.w.air_neg_weight > 0.0:
            air_m = (~sm) & (ink_target == -1) & (ct_norm[:, 0].float() < -1.35)
            if air_m.any():
                l_air = joint_logits[air_m]
                loss_air = loss_air + F.binary_cross_entropy_with_logits(
                    l_air, torch.zeros_like(l_air)
                )

        if out.recto_normal is not None and self.w.normal_weight > 0.0 and sm.any():
            pred_n = out.recto_normal.float().permute(0, 2, 3, 4, 1)[sm]
            gt_n = recto_normal.float().permute(0, 2, 3, 4, 1)[sm]
            cos_sim = (pred_n * gt_n).sum(dim=-1).clamp(-1.0, 1.0)
            loss_normal = (1.0 - cos_sim).mean()
        else:
            loss_normal = torch.zeros((), device=device)

        # 4. Normal-Projected 3D Sheet-Tangential Coherence (smooths strokes on sheet, zero bleed)
        if self.w.tangential_tv_weight > 0.0 and sm.any():
            loss_tang = self._tangential_tv_loss(
                ink_sup_probs, recto_sdf.float(), recto_normal.float(), sheet_mask, sdf_trunc=self.sdf_trunc
            )
        else:
            loss_tang = torch.zeros((), device=device)

        total = (
            self.w.ink_bce * loss_bce
            + self.w.ink_dice * loss_dice
            + self.w.blank_topk_weight * loss_blank_topk
            + self.w.bleed_weight * loss_bleed
            + self.w.sdf_weight * loss_sdf
            + self.w.sheet_weight * loss_sheet
            + self.w.air_neg_weight * loss_air
            + self.w.normal_weight * loss_normal
            + self.w.tangential_tv_weight * loss_tang
        )

        logs = {
            "loss_total": float(total.detach().item()),
            "loss_bce": float(loss_bce.detach().item()),
            "loss_dice": float(loss_dice.detach().item()),
            "loss_blank_topk": float(loss_blank_topk.detach().item()),
            "loss_bleed": float(loss_bleed.detach().item()),
            "loss_sdf": float(loss_sdf.detach().item()),
            "loss_sheet": float(loss_sheet.detach().item()),
            "loss_air": float(loss_air.detach().item()),
            "loss_normal": float(loss_normal.detach().item()),
            "loss_tang": float(loss_tang.detach().item()),
        }
        return total, logs
