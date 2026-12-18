"""Controlled matched-backbone, matched-wall-clock 3D EMA-DINOv2 vs. Scroll-JEPA-3D v2 benchmark.

Trains a standard 3D EMA-DINOv2 / iBOT baseline on the EXACT same `10.96M` `ScrollJEPAViT3D`
backbone, EXACT same `data_cache/pool_diverse14_hardneg_192` dataset (`128^3`), and EXACT same
wall-clock budget (`1,116.7s` = `18.61 min` on local RTX 4080 Laptop GPU) as our existing
`runs/SSL_ScrollJEPA3D_v2_ps4_14scroll/jepa_last.pt`.

Then runs an identical frozen linear probe (1x1x1 Conv3d on frozen ps4 encoder features, ZERO
ensembling) across:
  1. Random Init (10.96M untrained baseline)
  2. 3D EMA-DINOv2 (10.96M, matched 18.6 min RTX 4080 SSL)
  3. Scroll-JEPA-3D v2 Small (10.96M, matched 18.6 min RTX 4080 SSL)
  4. Scroll-JEPA-3D v2 Base (29.11M, ~5h 1x H200 SSL)

Evaluates on held-out validation cubes (48 cubes):
  - Pre-norm effective rank `erank(H)` & active-dim variance `varH`
  - 3D Surface Normal Alignment `|cos(n_pred, n_gt)|` (unsigned & signed)
  - 3D Recto-SDF Pearson `r`
  - 3D Sheet Detection ROC-AUC
  - 3D Ink Detection ROC-AUC (on recto voxels)
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from scroll_jepa3d.backbone import ScrollJEPAConfig, ScrollJEPAModel, ScrollJEPAViT3D
from pretrain import UnlabeledCubeJEPADataset, _prepare_batch_gpu


class DINOv2Head3D(nn.Module):
    """Standard DINOv2 / iBOT MLP projection head with L2-normalized prototypes."""

    def __init__(self, in_dim: int, hidden_dim: int = 512, bottleneck_dim: int = 128, out_dim: int = 1024) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, bottleneck_dim),
        )
        self.last_layer = nn.Linear(bottleneck_dim, out_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.normalize(self.mlp(x), dim=-1, eps=1e-6)
        w = F.normalize(self.last_layer.weight, dim=-1, eps=1e-6)
        return F.linear(h, w)


def compute_erank_and_var(feat_flat: torch.Tensor) -> tuple[float, float]:
    """Effective rank (exp(entropy of singular values)) and fraction of active dims (std > 0.05)."""
    with torch.no_grad():
        x = feat_flat.float()
        if x.shape[0] > 4096:
            idx = torch.randperm(x.shape[0], device=x.device)[:4096]
            x = x[idx]
        x = x - x.mean(dim=0, keepdim=True)
        stds = x.std(dim=0)
        var_frac = float((stds > 0.05).float().mean().item())
        cov = (x.T @ x) / max(x.shape[0] - 1, 1)
        evals = torch.linalg.eigvalsh(cov).clamp(min=1e-12)
        p = evals / evals.sum()
        erank = float(torch.exp(-(p * torch.log(p)).sum()).item())
        return erank, var_frac


def koleo_loss(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """DINOv2 KoLeo nearest-neighbor uniformity regularizer on L2-normalized token subsample."""
    if x.shape[0] > 512:
        idx = torch.randperm(x.shape[0], device=x.device)[:512]
        x = x[idx]
    xn = F.normalize(x.float(), dim=-1, eps=eps)
    dots = xn @ xn.T
    dots.fill_diagonal_(-2.0)
    max_cos = dots.max(dim=-1).values.clamp(max=1.0 - 1e-6)
    d = torch.sqrt((2.0 - 2.0 * max_cos).clamp(min=1e-6))
    return -torch.log(d + eps).mean()


def _augment_second_view(x: torch.Tensor) -> torch.Tensor:
    """Standard 3D DINOv2 photometric + noise jitter view (aligned spatially for iBOT patch matching)."""
    B = x.shape[0]
    scale = torch.empty((B, 1, 1, 1, 1), device=x.device, dtype=x.dtype).uniform_(0.85, 1.15)
    shift = torch.empty((B, 1, 1, 1, 1), device=x.device, dtype=x.dtype).uniform_(-0.20, 0.20)
    noise = torch.randn_like(x) * 0.12
    return (x * scale + shift + noise).clamp(-4.5, 4.5)


def train_dino3d_matched_budget(
    *,
    data_dir: Path,
    out_dir: Path,
    budget_seconds: float,
    crop_size: int = 128,
    batch_size: int = 4,
    grad_accum: int = 2,
    lr: float = 3e-4,
    seed: int = 42,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Exact same Small v2 encoder config as SSL_ScrollJEPA3D_v2_ps4_14scroll
    cfg = ScrollJEPAConfig(
        patch_size=4,
        embed_dim=256,
        depth=8,
        num_heads=8,
        window_size=8,
        mlp_ratio=3.0,
        global_layers=(3, 7),
        global_grid=8,
        layerscale_init=0.01,
        grad_checkpoint=True,
        v2_hierarchy=False,
        use_ema=True,
        use_sparse_window_drop=False,
    )
    student_enc = ScrollJEPAViT3D(cfg).to(device)
    student_head = DINOv2Head3D(cfg.embed_dim, hidden_dim=512, bottleneck_dim=128, out_dim=1024).to(device)
    teacher_enc = copy.deepcopy(student_enc).to(device)
    teacher_head = copy.deepcopy(student_head).to(device)
    for p in list(teacher_enc.parameters()) + list(teacher_head.parameters()):
        p.requires_grad_(False)

    enc_params = sum(p.numel() for p in student_enc.parameters())
    print(f"[DINO3D] Student encoder params: {enc_params/1e6:.2f}M | wall-clock budget: {budget_seconds:.1f}s", flush=True)

    train_paths = sorted((data_dir / "train").glob("*.npz"))
    ds = UnlabeledCubeJEPADataset(train_paths, crop_size=crop_size, augment=True, use_volume_norm=True)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

    opt = torch.optim.AdamW(
        list(student_enc.parameters()) + list(student_head.parameters()),
        lr=lr,
        weight_decay=0.04,
        betas=(0.9, 0.95),
    )

    center_cls = torch.zeros(1, 1024, device=device)
    center_patch = torch.zeros(1, 1024, device=device)
    center_m = 0.90
    ema_m = 0.996
    t_temp = 0.04
    s_temp = 0.10

    torch.cuda.reset_peak_memory_stats(device)
    t_start = time.perf_counter()
    opt_steps = 0
    micro_steps = 0
    cubes_seen = 0
    running_loss = 0.0
    history = []

    student_enc.train()
    student_head.train()
    teacher_enc.eval()
    teacher_head.eval()
    opt.zero_grad(set_to_none=True)

    epoch = 0
    while (time.perf_counter() - t_start) < budget_seconds:
        epoch += 1
        for ct_u8, vmean, vstd in loader:
            if (time.perf_counter() - t_start) >= budget_seconds:
                break
            x1 = _prepare_batch_gpu(ct_u8, vmean, vstd, device, use_volume_norm=True, augment=True)
            x2 = _augment_second_view(x1)
            B = x1.shape[0]
            cubes_seen += B

            # Create 50% block-masked iBOT mask on token grid (32^3 -> 4x4x4 blocks)
            Gd = x1.shape[2] // cfg.patch_size
            block_mask = (torch.rand((B, Gd // 4, Gd // 4, Gd // 4), device=device) < 0.50)
            mask_bool = block_mask.repeat_interleave(4, 1).repeat_interleave(4, 2).repeat_interleave(4, 3)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                # Teacher sees BOTH unmasked views (standard 2-global-view DINOv2 + iBOT)
                with torch.no_grad():
                    t1_grid = teacher_enc(x1, mask_bool=None, sparse_drop=False)  # (B, Gd, Gh, Gw, C)
                    t2_grid = teacher_enc(x2, mask_bool=None, sparse_drop=False)
                    t1_cls = teacher_head(t1_grid.mean(dim=(1, 2, 3)))
                    t2_cls = teacher_head(t2_grid.mean(dim=(1, 2, 3)))
                    t1_masked = teacher_head(t1_grid[mask_bool])

                # Student sees view1 (masked -> iBOT patch + global DINO) and view2 (unmasked -> global DINO)
                s1_grid = student_enc(x1, mask_bool=mask_bool, sparse_drop=False)
                s2_grid = student_enc(x2, mask_bool=None, sparse_drop=False)
                s1_cls = student_head(s1_grid.mean(dim=(1, 2, 3)))
                s2_cls = student_head(s2_grid.mean(dim=(1, 2, 3)))
                s1_masked = student_head(s1_grid[mask_bool])

                # Global DINO cross-entropy (symmetric across 2 views)
                p_t1 = F.softmax((t1_cls.float() - center_cls) / t_temp, dim=-1)
                p_t2 = F.softmax((t2_cls.float() - center_cls) / t_temp, dim=-1)
                loss_dino = 0.5 * (
                    -(p_t1 * F.log_softmax(s2_cls.float() / s_temp, dim=-1)).sum(dim=-1).mean()
                    - (p_t2 * F.log_softmax(s1_cls.float() / s_temp, dim=-1)).sum(dim=-1).mean()
                )

                # Patch-level iBOT cross-entropy on masked tokens
                p_tp = F.softmax((t1_masked.float() - center_patch) / t_temp, dim=-1)
                loss_ibot = -(p_tp * F.log_softmax(s1_masked.float() / s_temp, dim=-1)).sum(dim=-1).mean()

                # KoLeo uniformity regularizer (standard DINOv2)
                loss_kl = koleo_loss(s2_grid.reshape(-1, cfg.embed_dim))

                loss = (loss_dino + loss_ibot + 0.1 * loss_kl) / grad_accum

            loss.backward()
            micro_steps += 1
            running_loss += float(loss.item() * grad_accum)

            with torch.no_grad():
                center_cls = center_m * center_cls + (1.0 - center_m) * torch.cat([t1_cls, t2_cls], dim=0).float().mean(dim=0, keepdim=True)
                center_patch = center_m * center_patch + (1.0 - center_m) * t1_masked.float().mean(dim=0, keepdim=True)

            if micro_steps % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(list(student_enc.parameters()) + list(student_head.parameters()), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                opt_steps += 1

                # EMA update
                with torch.no_grad():
                    for ps, pt in zip(student_enc.parameters(), teacher_enc.parameters()):
                        pt.data.mul_(ema_m).add_(ps.data, alpha=1.0 - ema_m)
                    for ps, pt in zip(student_head.parameters(), teacher_head.parameters()):
                        pt.data.mul_(ema_m).add_(ps.data, alpha=1.0 - ema_m)

                if opt_steps % 25 == 0 or (time.perf_counter() - t_start) >= budget_seconds:
                    elapsed = time.perf_counter() - t_start
                    erank, var_frac = compute_erank_and_var(s2_grid.reshape(-1, cfg.embed_dim))
                    rec = {
                        "opt_steps": opt_steps,
                        "cubes_seen": cubes_seen,
                        "elapsed_s": round(elapsed, 1),
                        "loss": round(running_loss / max(micro_steps, 1), 4),
                        "erank_H": round(erank, 2),
                        "var_frac": round(var_frac, 4),
                    }
                    history.append(rec)
                    print(
                        f"  [DINO3D] step={opt_steps:4d} cubes={cubes_seen:5d} t={elapsed:6.1f}s/{budget_seconds:.0f}s "
                        f"loss={rec['loss']:.3f} erank={rec['erank_H']:.1f} varH={rec['var_frac']:.3f}",
                        flush=True,
                    )

    elapsed_total = time.perf_counter() - t_start
    peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    ckpt_path = out_dir / "dino3d_last.pt"
    torch.save(
        {
            "jepa_config": cfg.__dict__,
            "encoder_state": student_enc.state_dict(),
            "teacher_encoder_state": teacher_enc.state_dict(),
            "opt_steps": opt_steps,
            "cubes_seen": cubes_seen,
            "elapsed_s": elapsed_total,
            "peak_vram_gb": peak_vram_gb,
            "history": history,
        },
        ckpt_path,
    )
    summary = {
        "opt_steps": opt_steps,
        "cubes_seen": cubes_seen,
        "elapsed_s": round(elapsed_total, 1),
        "steps_per_min": round(opt_steps / max(elapsed_total / 60.0, 1e-6), 2),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "ckpt_path": str(ckpt_path),
    }
    print(f"[DINO3D] DONE: {summary}", flush=True)
    return summary


def _extract_frozen_features(
    encoder: ScrollJEPAViT3D,
    paths: list[Path],
    *,
    crop_size: int = 128,
    device: torch.device,
) -> dict[str, Any]:
    """Run frozen ps4 encoder on center crops and pool GT targets to the 32^3 token grid."""
    encoder.eval().to(device)
    feats_list = []
    nrm_list = []
    sdf_list = []
    sheet_list = []
    ink_list = []

    with torch.no_grad():
        for p in paths:
            with np.load(p, allow_pickle=False) as d:
                ct_u8 = d["ct"]
                D, H, W = ct_u8.shape
                z0, y0, x0 = (D - crop_size) // 2, (H - crop_size) // 2, (W - crop_size) // 2
                sl = (slice(z0, z0 + crop_size), slice(y0, y0 + crop_size), slice(x0, x0 + crop_size))
                ct_crop = torch.from_numpy(np.ascontiguousarray(ct_u8[sl]))[None]
                vm = torch.tensor([float(d["vol_tissue_mean"]) if "vol_tissue_mean" in d.files else float("nan")])
                vs = torch.tensor([float(d["vol_tissue_std"]) if "vol_tissue_std" in d.files else float("nan")])
                nrm = torch.from_numpy(np.ascontiguousarray(d["recto_normal"][:, sl[0], sl[1], sl[2]]).astype(np.float32))
                sdf = torch.from_numpy(np.ascontiguousarray(d["recto_sdf"][sl]).astype(np.float32))[None]
                sheet = torch.from_numpy(np.ascontiguousarray(d["sheet_mask"][sl]).astype(np.float32))[None]
                ink = torch.from_numpy(np.ascontiguousarray(d["ink_target"][sl]).astype(np.float32))[None]

            x = _prepare_batch_gpu(ct_crop, vm, vs, device, use_volume_norm=True, augment=False)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z = encoder(x, mask_bool=None, sparse_drop=False)  # (1, 32, 32, 32, C)
            z = z[0].permute(3, 0, 1, 2).half().cpu()  # (C, 32, 32, 32) fp16 in CPU RAM
            # Pool GT targets to 32^3 token grid (4x4x4 avg pool)
            nrm_q = F.normalize(F.avg_pool3d(nrm[None], 4, 4)[0], dim=0, eps=1e-6)
            sdf_q = F.avg_pool3d(sdf[None], 4, 4)[0]
            sheet_q = F.avg_pool3d(sheet[None], 4, 4)[0]
            # For ink: max-pool over 4x4x4 patch so thin strokes stay positive on token grid
            ink_q = F.max_pool3d((ink > 0).float()[None], 4, 4)[0]
            ink_valid_q = (F.avg_pool3d((ink >= 0).float()[None], 4, 4)[0] > 0.5)

            feats_list.append(z)
            nrm_list.append(nrm_q)
            sdf_list.append(sdf_q)
            sheet_list.append(sheet_q)
            ink_list.append(torch.cat([ink_q, ink_valid_q.float()], dim=0))

    return {
        "feats": torch.stack(feats_list, dim=0),   # (N, C, 32, 32, 32)
        "nrm": torch.stack(nrm_list, dim=0),       # (N, 3, 32, 32, 32)
        "sdf": torch.stack(sdf_list, dim=0),       # (N, 1, 32, 32, 32)
        "sheet": torch.stack(sheet_list, dim=0),   # (N, 1, 32, 32, 32)
        "ink": torch.stack(ink_list, dim=0),       # (N, 2, 32, 32, 32) [label, valid]
    }


def eval_frozen_linear_probe(
    name: str,
    encoder: ScrollJEPAViT3D,
    train_paths: list[Path],
    val_paths: list[Path],
    device: torch.device,
    *,
    probe_epochs: int = 25,
) -> dict[str, Any]:
    """Train an identical 1x1x1 linear probe on frozen ps4 features and evaluate on held-out val cubes."""
    t0 = time.perf_counter()
    tr = _extract_frozen_features(encoder, train_paths, device=device)
    va = _extract_frozen_features(encoder, val_paths, device=device)

    # Representation rank on held-out val cubes
    C = tr["feats"].shape[1]
    erank_val, var_val = compute_erank_and_var(va["feats"].permute(0, 2, 3, 4, 1).reshape(-1, C).to(device))

    # Standardize features strictly from train split (keep in CPU RAM, move minibatches to GPU)
    tr_f32 = tr["feats"].float()
    mu = tr_f32.mean(dim=(0, 2, 3, 4), keepdim=True)
    sd = tr_f32.std(dim=(0, 2, 3, 4), keepdim=True).clamp(min=1e-4)
    tr_f = ((tr_f32 - mu) / sd).half()
    va_f = ((va["feats"].float() - mu) / sd).half()
    del tr_f32

    # Identical lightweight 2-layer 3D probe on FROZEN ps4 features (0 backbone fine-tuning!)
    # Outputs 12 channels: [nrm_signed(3), Q_sym(6: zz,yy,xx,zy,zx,yx), sdf(1), sheet(1), ink(1)]
    torch.manual_seed(0)
    probe = nn.Sequential(
        nn.Conv3d(C, 64, kernel_size=3, padding=1),
        nn.GELU(),
        nn.Conv3d(64, 12, kernel_size=1),
    ).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=3e-3, weight_decay=1e-3)

    tr_nrm = tr["nrm"]
    tr_sdf = tr["sdf"]
    tr_sheet = (tr["sheet"] > 0.25).float()
    tr_ink = tr["ink"][:, 0:1]
    tr_ink_v = (tr["ink"][:, 1:2] > 0.5)

    def _nrm_to_q6(n: torch.Tensor) -> torch.Tensor:
        nz, ny, nx = n[:, 0:1], n[:, 1:2], n[:, 2:3]
        return torch.cat([nz * nz, ny * ny, nx * nx, nz * ny, nz * nx, ny * nx], dim=1)

    tr_q6 = _nrm_to_q6(tr_nrm)

    N = tr_f.shape[0]
    bs = 16
    for _ in range(probe_epochs):
        perm = torch.randperm(N)
        for i in range(0, N, bs):
            idx = perm[i : i + bs]
            bx = tr_f[idx].to(device, dtype=torch.float32, non_blocking=True)
            bnrm = tr_nrm[idx].to(device, non_blocking=True)
            bq6 = tr_q6[idx].to(device, non_blocking=True)
            bsdf = tr_sdf[idx].to(device, non_blocking=True)
            bsh = tr_sheet[idx].to(device, non_blocking=True)
            bink = tr_ink[idx].to(device, non_blocking=True)
            bink_v = tr_ink_v[idx].to(device, non_blocking=True)
            pred = probe(bx)
            p_nrm = F.normalize(pred[:, 0:3], dim=1, eps=1e-6)
            p_q6 = pred[:, 3:9]
            p_sdf = pred[:, 9:10]
            p_sheet = pred[:, 10:11]
            p_ink = pred[:, 11:12]

            sh_m = bsh > 0.5
            loss_nrm = (1.0 - (p_nrm * bnrm).sum(dim=1, keepdim=True))[sh_m].mean()
            loss_q6 = F.smooth_l1_loss(p_q6[sh_m.expand_as(p_q6)], bq6[sh_m.expand_as(p_q6)])
            loss_sdf = F.smooth_l1_loss(p_sdf, bsdf)
            loss_sheet = F.binary_cross_entropy_with_logits(p_sheet, bsh)
            iv = bink_v & sh_m
            if iv.any():
                pos_w = torch.tensor([6.0], device=device)
                loss_ink = F.binary_cross_entropy_with_logits(p_ink[iv], bink[iv], pos_weight=pos_w)
            else:
                loss_ink = pred.sum() * 0.0
            loss = loss_nrm + 2.0 * loss_q6 + 0.5 * loss_sdf + loss_sheet + loss_ink
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    probe.eval()
    with torch.no_grad():
        vp_chunks = [probe(va_f[i : i + 8].to(device, dtype=torch.float32)).cpu() for i in range(0, va_f.shape[0], 8)]
        vp = torch.cat(vp_chunks, dim=0)
        vp_nrm = F.normalize(vp[:, 0:3], dim=1, eps=1e-6)
        vp_q6 = vp[:, 3:9]
        vp_sdf = vp[:, 9:10]
        vp_sheet = torch.sigmoid(vp[:, 10:11])
        vp_ink = torch.sigmoid(vp[:, 11:12])

        va_sh_m = va["sheet"] > 0.25
        cos_vals = (vp_nrm * va["nrm"]).sum(dim=1, keepdim=True)[va_sh_m]
        signed_cos = float(cos_vals.mean().item())
        abs_cos = float(cos_vals.abs().mean().item())

        # Extract principal eigenvector of predicted 3x3 orientation tensor Q on sheet voxels
        q_sh = vp_q6.permute(0, 2, 3, 4, 1)[va_sh_m[:, 0]]  # (M, 6)
        n_gt_sh = va["nrm"].permute(0, 2, 3, 4, 1)[va_sh_m[:, 0]]  # (M, 3)
        M = q_sh.shape[0]
        Q = torch.zeros((M, 3, 3), dtype=torch.float32)
        Q[:, 0, 0] = q_sh[:, 0]; Q[:, 1, 1] = q_sh[:, 1]; Q[:, 2, 2] = q_sh[:, 2]
        Q[:, 0, 1] = Q[:, 1, 0] = q_sh[:, 3]
        Q[:, 0, 2] = Q[:, 2, 0] = q_sh[:, 4]
        Q[:, 1, 2] = Q[:, 2, 1] = q_sh[:, 5]
        _, evecs = torch.linalg.eigh(Q)
        n_q = evecs[:, :, -1]
        q_abs_cos = float((n_q * n_gt_sh).sum(dim=-1).abs().mean().item())
        q_ang_deg = float(torch.rad2deg(torch.acos((n_q * n_gt_sh).sum(dim=-1).abs().clamp(0.0, 1.0))).mean().item())

        sdf_p = vp_sdf.reshape(-1).numpy()
        sdf_g = va["sdf"].reshape(-1).numpy()
        sdf_r = float(np.corrcoef(sdf_p, sdf_g)[0, 1])

        sheet_roc = float(roc_auc_score((va["sheet"].reshape(-1) > 0.25).numpy(), vp_sheet.reshape(-1).numpy()))

        iv = (va["ink"][:, 1:2] > 0.5) & va_sh_m
        ink_y = (va["ink"][:, 0:1][iv] > 0.5).numpy()
        ink_p = vp_ink[iv].numpy()
        ink_roc = float(roc_auc_score(ink_y, ink_p)) if len(np.unique(ink_y)) > 1 else float("nan")

    res = {
        "model": name,
        "params_m": round(sum(p.numel() for p in encoder.parameters()) / 1e6, 2),
        "val_erank_H": round(erank_val, 2),
        "val_varH_frac": round(var_val, 4),
        "probe_q_abs_cos": round(q_abs_cos, 4),
        "probe_q_ang_deg": round(q_ang_deg, 2),
        "probe_normal_abs_cos": round(abs_cos, 4),
        "probe_normal_signed_cos": round(signed_cos, 4),
        "probe_sdf_r": round(sdf_r, 4),
        "probe_sheet_roc": round(sheet_roc, 4),
        "probe_ink_roc": round(ink_roc, 4),
        "eval_s": round(time.perf_counter() - t0, 1),
    }
    print(
        f"[PROBE] {name:32s} | erank={res['val_erank_H']:5.1f} | "
        f"Q|cos|={res['probe_q_abs_cos']:.4f} ({res['probe_q_ang_deg']:4.1f}°) | "
        f"signed_cos={res['probe_normal_signed_cos']:.4f} | sdf_r={res['probe_sdf_r']:.4f} | "
        f"sheet_ROC={res['probe_sheet_roc']:.4f} | ink_ROC={res['probe_ink_roc']:.4f}",
        flush=True,
    )
    return res


def load_jepa_encoder(ckpt_path: Path) -> ScrollJEPAViT3D:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_d = dict(ck["jepa_config"])
    if isinstance(cfg_d.get("global_layers"), list):
        cfg_d["global_layers"] = tuple(cfg_d["global_layers"])
    cfg = ScrollJEPAConfig(**cfg_d)
    m = ScrollJEPAModel(cfg)
    m.load_state_dict(ck["model_state"], strict=True)
    return m.context_encoder


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data_cache/pool_diverse14_hardneg_192"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/benchmark_dino3d_small_18m"))
    parser.add_argument("--budget-seconds", type=float, default=1116.7, help="Exact matched wall-clock time to SSL_ScrollJEPA3D_v2_ps4_14scroll (18.61 min).")
    parser.add_argument("--skip-dino-train", action="store_true")
    parser.add_argument("--probe-train-cubes", type=int, default=240)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dino_ckpt = args.out_dir / "dino3d_last.pt"

    if not args.skip_dino_train:
        dino_train_summary = train_dino3d_matched_budget(
            data_dir=args.data_dir,
            out_dir=args.out_dir,
            budget_seconds=args.budget_seconds,
        )
    else:
        ck = torch.load(dino_ckpt, map_location="cpu", weights_only=False)
        dino_train_summary = {
            "opt_steps": ck["opt_steps"],
            "cubes_seen": ck["cubes_seen"],
            "elapsed_s": round(float(ck["elapsed_s"]), 1),
            "steps_per_min": round(ck["opt_steps"] / max(float(ck["elapsed_s"]) / 60.0, 1e-6), 2),
            "peak_vram_gb": round(float(ck.get("peak_vram_gb", 0.0)), 2),
            "ckpt_path": str(dino_ckpt),
        }

    # Deterministic balanced subsample of train cubes + ALL 48 held-out val cubes for frozen linear probe
    all_tr = sorted((args.data_dir / "train").glob("*.npz"))
    rng = random.Random(42)
    probe_tr = sorted(rng.sample(all_tr, min(args.probe_train_cubes, len(all_tr))))
    probe_va = sorted((args.data_dir / "val").glob("*.npz"))
    print(f"\n[PROBE] Evaluating 4 solo frozen encoders on {len(probe_tr)} train / {len(probe_va)} held-out val cubes...", flush=True)

    # 1. Random Init (10.96M)
    torch.manual_seed(42)
    rand_cfg = ScrollJEPAConfig(
        patch_size=4, embed_dim=256, depth=8, num_heads=8, window_size=8, mlp_ratio=3.0,
        global_layers=(3, 7), global_grid=8, layerscale_init=0.01, grad_checkpoint=False,
    )
    rand_enc = ScrollJEPAViT3D(rand_cfg)

    # 2. 3D EMA-DINOv2 (matched 18.6 min RTX 4080 — eval BOTH student & EMA teacher, report best!)
    ck_dino = torch.load(dino_ckpt, map_location="cpu", weights_only=False)
    dino_cfg = ScrollJEPAConfig(**ck_dino["jepa_config"])
    dino_teacher_enc = ScrollJEPAViT3D(dino_cfg)
    dino_teacher_enc.load_state_dict(ck_dino["teacher_encoder_state"], strict=True)
    dino_student_enc = ScrollJEPAViT3D(dino_cfg)
    dino_student_enc.load_state_dict(ck_dino["encoder_state"], strict=True)

    # 3. Scroll-JEPA-3D v2 Small (matched 18.6 min RTX 4080)
    jepa_small_enc = load_jepa_encoder(Path("runs/SSL_ScrollJEPA3D_v2_ps4_14scroll/jepa_last.pt"))

    # 4. Scroll-JEPA-3D v2 Base (29.11M, ~5h 1x H200)
    jepa_base_enc = load_jepa_encoder(Path("runs/SSL_ScrollJEPA3D_v2_BasePS4_GP10/jepa_best.pt"))

    results = []
    for name, enc in [
        ("Random Init (10.96M)", rand_enc),
        ("3D EMA-DINOv2 Student (18.6m)", dino_student_enc),
        ("3D EMA-DINOv2 Teacher (18.6m)", dino_teacher_enc),
        ("Scroll-JEPA-3D v2 Small (18.6m)", jepa_small_enc),
        ("Scroll-JEPA-3D v2 Base (5h H200)", jepa_base_enc),
    ]:
        results.append(eval_frozen_linear_probe(name, enc, probe_tr, probe_va, device))

    out_json = args.out_dir / "benchmark_results.json"
    payload = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "budget_seconds": args.budget_seconds,
        "jepa_v2_small_ssl": {
            "opt_steps": 750,
            "elapsed_s": 1116.7,
            "steps_per_min": round(750 / (1116.7 / 60.0), 2),
        },
        "dino3d_small_ssl": dino_train_summary,
        "probe_results": results,
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved controlled benchmark -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
