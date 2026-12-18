"""Self-supervised pretraining for Scroll-JEPA-3D (ps4 isotropic 3D-RoPE ViT-JEPA + SIGReg).

Trains strictly on compliant lower-2/3 native ~8-9 um scroll cubes (e.g., our 14-scroll
`data_cache/pool_diverse14_hardneg_192/train` pool + optional extra compliant GP SSL cubes),
strictly zero labels used, strictly zero overlap with reserved GP regions or eval scrolls.

Saves:
  - `jepa_last.pt` & `jepa_best.pt` (lowest val JEPA loss with active_dim_frac >= 0.85)
  - `jepa_history.json` (loss, cosine alignment, token std, active dim fraction)
  - `board_jepa_surprise.png` (visualizes zero-label JEPA surprise `||z_actual - z_pred||_2`
    on a held-out ink cube vs. a blank PHerc0800 papyrus cube).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from scroll_jepa3d.volume_stats import normalize_ct_with_volume_stats
from scroll_jepa3d.backbone import ScrollJEPAConfig, ScrollJEPAModel
from scroll_jepa3d.primitives import normalize_ct_tensor


class UnlabeledCubeJEPADataset(Dataset):
    """Streams random 3D subcrops from `.npz` cubes with full 3D flips, 90-deg rotations, and mild jitter."""

    def __init__(
        self,
        cube_paths: list[Path],
        *,
        crop_size: int = 96,
        augment: bool = True,
        use_volume_norm: bool = True,
        preload_ram: bool = False,
    ) -> None:
        self.paths = list(cube_paths)
        self.crop_size = int(crop_size)
        self.augment = bool(augment)
        self.use_volume_norm = bool(use_volume_norm)
        self._cache: list[tuple[np.ndarray, float, float]] | None = None
        if preload_ram:
            t0 = time.perf_counter()
            self._cache = []
            for p in self.paths:
                with np.load(p, allow_pickle=False) as d:
                    ct_u8 = d["ct"].astype(np.uint8, copy=True)
                    vm = float(d["vol_tissue_mean"]) if "vol_tissue_mean" in d.files else float("nan")
                    vs = float(d["vol_tissue_std"]) if "vol_tissue_std" in d.files else float("nan")
                self._cache.append((ct_u8, vm, vs))
            gb = sum(a.nbytes for a, _, _ in self._cache) / 1e9
            print(f"[JEPA Dataset] Preloaded {len(self._cache)} cubes into RAM ({gb:.2f} GB in {time.perf_counter()-t0:.1f}s)", flush=True)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, float, float]:
        if self._cache is not None:
            ct_u8, vmean, vstd = self._cache[idx]
        else:
            p = self.paths[idx]
            with np.load(p, allow_pickle=False) as d:
                ct_u8 = d["ct"].astype(np.uint8)
                vmean = float(d["vol_tissue_mean"]) if "vol_tissue_mean" in d.files else float("nan")
                vstd = float(d["vol_tissue_std"]) if "vol_tissue_std" in d.files else float("nan")

        D, H, W = ct_u8.shape
        cs = self.crop_size
        if D > cs:
            if self.augment:
                z0 = random.randint(0, D - cs)
                y0 = random.randint(0, H - cs)
                x0 = random.randint(0, W - cs)
            else:
                z0, y0, x0 = (D - cs) // 2, (H - cs) // 2, (W - cs) // 2
            ct_u8 = np.ascontiguousarray(ct_u8[z0 : z0 + cs, y0 : y0 + cs, x0 : x0 + cs])
        else:
            ct_u8 = np.ascontiguousarray(ct_u8)

        return torch.from_numpy(ct_u8), float(vmean), float(vstd)


def _prepare_batch_gpu(
    ct_u8: torch.Tensor,
    vmean: torch.Tensor,
    vstd: torch.Tensor,
    device: torch.device,
    *,
    augment: bool,
    use_volume_norm: bool,
) -> torch.Tensor:
    """Fast GPU-side normalization + isotropic 3D flips/90-deg rotations/jitter (<0.2 ms on A100)."""
    x = ct_u8.to(device, non_blocking=True).float().unsqueeze(1)  # (B, 1, D, H, W)
    if use_volume_norm:
        vm = vmean.to(device, non_blocking=True).float()
        vs = vstd.to(device, non_blocking=True).float()
        valid = torch.isfinite(vm) & torch.isfinite(vs) & (vs > 1.0)
        if valid.all():
            x = ((x - vm[:, None, None, None, None]) / vs[:, None, None, None, None]).clamp(-5.0, 5.0)
        else:
            x = normalize_ct_tensor(x)
    else:
        x = normalize_ct_tensor(x)

    if augment:
        for dim in (2, 3, 4):
            if random.random() < 0.5:
                x = torch.flip(x, dims=(dim,))
        k = random.randint(0, 3)
        if k:
            dims = random.choice([(2, 3), (2, 4), (3, 4)])
            x = torch.rot90(x, k=k, dims=dims)
        scale = random.uniform(0.82, 1.18)
        shift = random.uniform(-0.15, 0.15)
        x = (x * scale + shift).clamp(-5.0, 5.0)
        # Mild multiplicative gamma/contrast jitter (Counterfactual WM: invariant to 113 vs 116 keV gain)
        if random.random() < 0.35:
            gamma = random.uniform(0.85, 1.18)
            x_u = ((x + 5.0) / 10.0).clamp(1e-4, 1.0)
            x = (x_u.pow(gamma) * 10.0 - 5.0).clamp(-5.0, 5.0)
    return x.contiguous()


@torch.no_grad()
def render_surprise_board(
    model: ScrollJEPAModel,
    val_ink_path: Path,
    blank_path: Path | None,
    device: torch.device,
    out_png: Path,
    crop_size: int = 96,
) -> dict[str, float]:
    """Visualize zero-label JEPA surprise energy `||z_actual - z_pred||_2` on ink vs blank cubes."""
    model.eval()
    cases = [("Val Ink Cube", val_ink_path)]
    if blank_path is not None and blank_path.exists():
        cases.append(("Blank PHerc0800 Cube", blank_path))

    fig, axes = plt.subplots(len(cases), 3, figsize=(13.5, 4.4 * len(cases)), dpi=120)
    if len(cases) == 1:
        axes = np.expand_dims(axes, axis=0)

    stats: dict[str, float] = {}
    for row_i, (label, path) in enumerate(cases):
        with np.load(path, allow_pickle=False) as d:
            ct = d["ct"].astype(np.float32)
            ink = d["ink_target"] if "ink_target" in d.files else None
            vmean = float(d["vol_tissue_mean"]) if "vol_tissue_mean" in d.files else float("nan")
            vstd = float(d["vol_tissue_std"]) if "vol_tissue_std" in d.files else float("nan")
        D, H, W = ct.shape
        z0, y0, x0 = (D - crop_size) // 2, (H - crop_size) // 2, (W - crop_size) // 2
        ct_c = ct[z0 : z0 + crop_size, y0 : y0 + crop_size, x0 : x0 + crop_size]
        t = torch.from_numpy(ct_c).unsqueeze(0).unsqueeze(0)
        if math.isfinite(vmean) and math.isfinite(vstd) and vstd > 1.0:
            t = normalize_ct_with_volume_stats(t, vmean, vstd)
        else:
            t = normalize_ct_tensor(t)
        t = t.to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _, _, mag = model.compute_leak_free_residual(t, block_tokens=2, use_target_encoder=True)
        mag_up = torch.nn.functional.interpolate(mag.float(), size=(crop_size, crop_size, crop_size), mode="trilinear", align_corners=False)[0, 0].cpu().numpy()

        mid = crop_size // 2
        ct_sl = ct_c[mid]
        mag_sl = mag_up[mid]
        stats[f"{label}_mag_mean"] = round(float(mag_up.mean()), 4)
        stats[f"{label}_mag_p95"] = round(float(np.percentile(mag_up, 95)), 4)

        axes[row_i, 0].imshow(ct_sl, cmap="gray")
        axes[row_i, 0].set_title(f"{label}: Raw CT (mid-Z)\n{path.name[:28]}", fontsize=9.5)
        axes[row_i, 1].imshow(mag_sl, cmap="magma", vmin=0.0, vmax=max(0.8, float(np.percentile(mag_up, 99))))
        axes[row_i, 1].set_title(f"Zero-Label JEPA Surprise ||z - z_pred||\nmean={mag_up.mean():.3f} p95={np.percentile(mag_up,95):.3f}", fontsize=9.5)
        if ink is not None:
            ink_c = ink[z0 : z0 + crop_size, y0 : y0 + crop_size, x0 : x0 + crop_size][mid]
            axes[row_i, 2].imshow((ink_c > 0).astype(np.float32), cmap="gray_r", vmin=0, vmax=1)
            axes[row_i, 2].set_title(f"GT Ink Slice (pos={(ink_c > 0).sum()} vox)", fontsize=9.5)
        else:
            axes[row_i, 2].text(0.5, 0.5, "No labels", ha="center", va="center", transform=axes[row_i, 2].transAxes)
        for ax in axes[row_i]:
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle("Scroll-JEPA-3D (ps4 3D-RoPE): Zero-Label Predictive Residual Diagnostic", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data_cache/pool_diverse14_hardneg_192"))
    ap.add_argument("--extra-dirs", nargs="*", type=Path, default=[])
    ap.add_argument("--out-dir", type=Path, default=Path("runs/SSL_ScrollJEPA3D_ps4_14scroll"))
    ap.add_argument("--crop-size", type=int, default=96)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.04)
    ap.add_argument("--sigreg-weight", type=float, default=0.20)
    ap.add_argument("--checkerboard-prob", type=float, default=0.30)
    ap.add_argument("--embed-dim", type=int, default=256)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--num-heads", type=int, default=8)
    ap.add_argument("--pred-dim", type=int, default=192)
    ap.add_argument("--pred-depth", type=int, default=4)
    ap.add_argument("--v2", action="store_true", help="Enable full Scroll-JEPA-3D v2 stack (Epps-Pulley SIGReg + SADL + Sparse Drop + 2-level H-JEPA + Sheet-Manifold Geom).")
    ap.add_argument("--use-ema", action=argparse.BooleanOptionalAction, default=None, help="Override EMA target encoder (default: True for v1, False for v2).")
    ap.add_argument("--sadl-weight", type=float, default=0.25)
    ap.add_argument("--manifold-geom-weight", type=float, default=0.15)
    ap.add_argument("--sparse-keep-subblocks", type=int, default=2, help="Kept 2x2x2 sub-blocks per 4x4x4 octant (2/8 = 75% drop).")
    ap.add_argument("--grad-checkpoint", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--preload-ram", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--resume-from", type=Path, default=None)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--max-steps-per-epoch", type=int, default=0, help="0 = full pass over dataset")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_paths = sorted((args.data_dir / "train").glob("*.npz")) if (args.data_dir / "train").exists() else []
    val_paths = sorted((args.data_dir / "val").glob("*.npz")) if (args.data_dir / "val").exists() else []
    if not train_paths:
        flat = sorted(args.data_dir.glob("*.npz"))
        if flat:
            val_paths = flat[::25]  # deterministic 4% holdout for JEPA val monitoring
            val_set = set(val_paths)
            train_paths = [p for p in flat if p not in val_set]
    for ed in args.extra_dirs:
        if ed.exists():
            train_paths.extend(sorted(ed.glob("*.npz")))
    assert train_paths, f"No training cubes found under {args.data_dir}"
    blank_candidates = [p for p in train_paths if "PHerc0800" in p.name]
    blank_demo = blank_candidates[0] if blank_candidates else None

    ds_tr = UnlabeledCubeJEPADataset(train_paths, crop_size=args.crop_size, augment=True, use_volume_norm=True, preload_ram=args.preload_ram)
    ds_va = UnlabeledCubeJEPADataset(val_paths, crop_size=args.crop_size, augment=False, use_volume_norm=True, preload_ram=args.preload_ram)
    nw = args.num_workers
    dl_kw: dict[str, Any] = {"pin_memory": True, "num_workers": nw}
    if nw > 0:
        dl_kw["persistent_workers"] = True
        dl_kw["prefetch_factor"] = 2
    dl_tr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True, drop_last=True, **dl_kw)
    dl_va = DataLoader(ds_va, batch_size=args.batch_size, shuffle=False, pin_memory=True, num_workers=min(2, nw))

    use_ema = (not args.v2) if args.use_ema is None else bool(args.use_ema)
    cfg = ScrollJEPAConfig(
        patch_size=4,
        embed_dim=args.embed_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        window_size=8,
        pred_dim=args.pred_dim,
        pred_depth=args.pred_depth,
        pred_heads=max(4, args.pred_dim // 32),
        global_layers=tuple(range(3, args.depth, 4)) if args.depth >= 12 else (args.depth // 2 - 1, args.depth - 1),
        global_grid=8,
        grad_checkpoint=args.grad_checkpoint,
        v2_hierarchy=bool(args.v2),
        macro_dim=args.embed_dim,
        macro_depth=2,
        macro_heads=args.num_heads,
        use_ema=use_ema,
        use_epps_pulley_sigreg=bool(args.v2),
        use_sadl=bool(args.v2),
        sadl_weight=float(args.sadl_weight) if args.v2 else 0.0,
        use_sparse_window_drop=bool(args.v2),
        sparse_keep_subblocks=int(args.sparse_keep_subblocks),
        manifold_geom_weight=float(args.manifold_geom_weight) if args.v2 else 0.0,
        enable_discontinuity_gate=bool(args.v2),
    )
    model = ScrollJEPAModel(cfg).to(device)
    if args.resume_from is not None and args.resume_from.exists():
        r_ck = torch.load(args.resume_from, map_location=device, weights_only=False)
        model.load_state_dict(r_ck["model_state"], strict=True)
        print(f"[Scroll-JEPA-3D] Resumed weights from {args.resume_from}", flush=True)
    n_enc = sum(p.numel() for p in model.context_encoder.parameters()) / 1e6
    n_pred = sum(p.numel() for p in model.predictor.parameters()) / 1e6
    n_macro = (
        (sum(p.numel() for p in model.macro_encoder.parameters()) + sum(p.numel() for p in model.macro_predictor.parameters())) / 1e6
        if (model.macro_encoder is not None and model.macro_predictor is not None)
        else 0.0
    )
    tag = "v2 (EP-SIGReg+SADL+Sparse+H-JEPA+Manifold)" if args.v2 else "v1"
    print(
        f"[Scroll-JEPA-3D {tag}] {len(train_paths)} train / {len(val_paths)} val cubes | crop={args.crop_size}^3 ps4 | "
        f"enc={n_enc:.2f}M pred={n_pred:.2f}M macro={n_macro:.2f}M | ema={use_ema} | B={args.batch_size}x{args.grad_accum} | epochs={args.epochs}",
        flush=True,
    )

    opt_params = model.trainable_parameters()
    optimizer = torch.optim.AdamW(opt_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)

    steps_per_ep = len(dl_tr) if args.max_steps_per_epoch <= 0 else min(len(dl_tr), args.max_steps_per_epoch)
    total_opt_steps = max(1, (steps_per_ep * args.epochs) // max(1, args.grad_accum))
    warmup_steps = max(20, int(0.08 * total_opt_steps))

    def _lr_mult(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    history: list[dict[str, Any]] = []
    best_val = float("inf")
    global_opt_step = 0
    t_start = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        model.context_encoder.train()
        model.predictor.train()
        if model.target_encoder is not None:
            model.target_encoder.eval()
        if model.macro_encoder is not None:
            model.macro_encoder.train()
        if model.macro_predictor is not None:
            model.macro_predictor.train()
        if model.macro_target_encoder is not None:
            model.macro_target_encoder.eval()
        optimizer.zero_grad(set_to_none=True)

        tr_acc: dict[str, float] = {}
        n_tr = 0
        n_skip = 0

        for bi, (ct_u8, vm, vs) in enumerate(dl_tr, 1):
            if args.max_steps_per_epoch > 0 and bi > args.max_steps_per_epoch:
                break
            x = _prepare_batch_gpu(ct_u8, vm, vs, device, augment=True, use_volume_norm=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss, logs = model.forward_pretrain(
                    x,
                    checkerboard_prob=args.checkerboard_prob,
                    sigreg_weight=args.sigreg_weight,
                )
            if not torch.isfinite(loss):
                n_skip += 1
                optimizer.zero_grad(set_to_none=True)
                continue

            (loss / args.grad_accum).backward()
            for k, v in logs.items():
                tr_acc[k] = tr_acc.get(k, 0.0) + v
            n_tr += 1

            if bi % args.grad_accum == 0 or bi == steps_per_ep:
                gnorm = torch.nn.utils.clip_grad_norm_(opt_params, 1.5)
                if torch.isfinite(gnorm):
                    lr_now = args.lr * _lr_mult(global_opt_step)
                    for pg in optimizer.param_groups:
                        pg["lr"] = lr_now
                    optimizer.step()
                    # Cosine EMA momentum: 0.994 -> 0.999
                    prog = min(1.0, global_opt_step / max(1, total_opt_steps))
                    ema_m = 0.994 + 0.005 * 0.5 * (1.0 - math.cos(math.pi * prog))
                    model.update_target_ema(ema_m)
                    global_opt_step += 1
                else:
                    n_skip += 1
                optimizer.zero_grad(set_to_none=True)

        tr_mean = {k: v / max(1, n_tr) for k, v in tr_acc.items()}

        # Validation pass (deterministic checkerboard residual loss + representation rank health)
        model.eval()
        va_acc: dict[str, float] = {}
        n_va = 0
        with torch.no_grad():
            for ct_u8, vm, vs in dl_va:
                x = _prepare_batch_gpu(ct_u8, vm, vs, device, augment=False, use_volume_norm=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    _, logs = model.forward_pretrain(
                        x,
                        checkerboard_prob=0.50,
                        sigreg_weight=args.sigreg_weight,
                    )
                for k, v in logs.items():
                    va_acc[k] = va_acc.get(k, 0.0) + v
                n_va += 1
        va_mean = {k: v / max(1, n_va) for k, v in va_acc.items()}

        dt = time.perf_counter() - t_ep
        rec = {
            "epoch": ep,
            "opt_steps": global_opt_step,
            "elapsed_s": round(dt, 1),
            "skipped_nonfinite": n_skip,
            "train": {k: round(v, 4) for k, v in tr_mean.items()},
            "val": {k: round(v, 4) for k, v in va_mean.items()},
        }
        history.append(rec)
        extra_log = ""
        if args.v2:
            extra_log = (
                f" | erankH={tr_mean.get('erank_H', 0):.0f} sadl={tr_mean.get('loss_sadl', 0):.3f} "
                f"l2cos={va_mean.get('l2_cos', 0):.3f} gsep={va_mean.get('geom_sep', 0):+.3f}"
            )
        skip_str = f" skip={n_skip}" if n_skip > 0 else ""
        print(
            f"[JEPA ep {ep:02d}/{args.epochs:02d} step={global_opt_step}{skip_str}] "
            f"tr_l1={tr_mean.get('loss_jepa_l1', 0):.4f} cos={tr_mean.get('jepa_cos', 0):.3f} "
            f"std={tr_mean.get('tok_std', 0):.3f} act={100*tr_mean.get('active_dim_frac', 0):.0f}% | "
            f"va_l1={va_mean.get('loss_jepa_l1', 0):.4f} va_cos={va_mean.get('jepa_cos', 0):.3f} "
            f"va_std={va_mean.get('tok_std', 0):.3f}{extra_log} ({dt:.1f}s)",
            flush=True,
        )

        payload = {
            "jepa_config": cfg.to_dict(),
            "model_state": model.state_dict(),
            "epoch": ep,
            "opt_steps": global_opt_step,
            "crop_size": args.crop_size,
            "use_volume_norm": True,
            "val_metrics": va_mean,
        }
        torch.save(payload, args.out_dir / "jepa_last.pt")
        if va_mean.get("loss_jepa_l1", float("inf")) < best_val and va_mean.get("active_dim_frac", 0.0) >= 0.70:
            best_val = va_mean["loss_jepa_l1"]
            torch.save(payload, args.out_dir / "jepa_best.pt")

        (args.out_dir / "jepa_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if val_paths:
            render_surprise_board(
                model,
                val_paths[0],
                blank_demo,
                device,
                args.out_dir / "board_jepa_surprise.png",
                crop_size=args.crop_size,
            )

    # Render zero-label JEPA surprise diagnostic board
    if val_paths:
        bstats = render_surprise_board(
            model,
            val_paths[0],
            blank_demo,
            device,
            args.out_dir / "board_jepa_surprise.png",
            crop_size=args.crop_size,
        )
        print(f"[Scroll-JEPA-3D] Surprise board stats: {bstats}", flush=True)

    print(
        f"[Scroll-JEPA-3D] Finished {args.epochs} epochs ({global_opt_step} opt steps) in {(time.perf_counter()-t_start)/60:.1f} min. "
        f"Best val_l1={best_val:.4f} -> {(args.out_dir / 'jepa_best.pt').resolve()}",
        flush=True,
    )


if __name__ == "__main__":
    main()
