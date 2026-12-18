"""Scroll-JEPA-3D (v1 & v2): Isotropic ps4 (35 um) 3D-RoPE ViT-JEPA for Volumetric Scroll CT.

v1 (Phase 10B-11, preserved 100% backward-compatible):
  - Non-overlapping `ps4` 3D-RoPE shifted-window + global macro-mix ViT encoder.
  - EMA target encoder + 4-layer 3D-RoPE predictor + VICReg variance/covariance regularizer.
  - Strictly leak-free 2-pass 3D checkerboard predictive residual ("Ink Surprise").

v2 (Phase 14 — informed by 6 2026 JEPA papers):
  1. **True Cramér-Wold Epps-Pulley `SIGReg`** (LeWorldModel `2603.19312` / LeVJEPA `2608.27395`):
     Matches ALL moments of random 1D unit-sphere projections to N(0, 1) via the univariate
     Epps-Pulley empirical characteristic function test (1 hyperparameter, exact analytic D(0)).
  2. **SADL Pre-Norm Supply-Demand Regularizer** (`2611.21596`):
     Monitors pre-norm encoder excitation `k_exc` and whitened cross-covariance transmission
     `k_tr` against detached endpoint demand `q = sqrt(q_reg * q_exc)`, applying one-sided
     `[log((q + eps)/(k + eps))]_+^2` directly on pre-norm `H` whenever supply < demand.
  3. **Octant-Stratified Sparse Per-Window Token Dropping** (LeVJEPA `2608.27395`):
     Drops `75%` of tokens as `2x2x2`-token (`8^3` vox = 72 um) stroke-scale blocks inside every
     `4x4x4` octant so BOTH unshifted and half-shifted (`shift=4`) `8x8x8` windows contain the
     EXACT same rectangular count `K` of visible tokens -> 0 padding, 0 leakage, 4x+ speedup,
     100% shared weights with dense inference.
  4. **2-Level Hierarchical JEPA (`H-JEPA`, `2610.06805`)**:
     Level 1 (`ps4`, 35 um) predicts local stroke-scale micro-relief; Level 2 (`ps16`, 140 um)
     predicts masked `2x2x2` macro super-blocks (~300 um, 3-4 wraps) in its own latent space,
     discarding fast fiber noise and isolating clean sheet/winding geometry.
  5. **Unsupervised 3D Sheet-Manifold Geometry Loss** (Short Hops `2612.11606`):
     Uses pure raw-CT 3D structure-tensor eigenvectors (zero labels, zero meshes) so latent
     distance stays smooth along the papyrus sheet tangent and sharp across adjacent wraps.
  6. **Optional No-EMA Single-Encoder Mode** (`use_ema=False`, LeVJEPA / LeWM):
     Eliminates EMA lag and halves encoder memory while SIGReg + SADL guarantee zero collapse.
"""
from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class ScrollJEPAConfig:
    patch_size: int = 4
    embed_dim: int = 256
    depth: int = 8
    num_heads: int = 8
    window_size: int = 8
    mlp_ratio: float = 3.0
    pred_dim: int = 192
    pred_depth: int = 4
    pred_heads: int = 6
    global_layers: tuple[int, ...] = (3, 7)
    global_grid: int = 8
    layerscale_init: float = 1e-2
    grad_checkpoint: bool = False
    # --- v2 architectural & objective extensions (default False/v1-safe for checkpoint compat) ---
    v2_hierarchy: bool = False
    macro_dim: int = 256
    macro_depth: int = 2
    macro_heads: int = 8
    use_ema: bool = True
    use_epps_pulley_sigreg: bool = False
    use_sadl: bool = False
    sadl_weight: float = 0.25
    use_sparse_window_drop: bool = False
    sparse_keep_subblocks: int = 2  # out of 8 (2x2x2) sub-blocks per 4x4x4 octant -> 2/8 = 25% kept (75% drop)
    manifold_geom_weight: float = 0.0
    manifold_geom_margin: float = 0.25
    enable_discontinuity_gate: bool = False

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["global_layers"] = list(self.global_layers)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ScrollJEPAConfig":
        kw = dict(d)
        if "global_layers" in kw and isinstance(kw["global_layers"], list):
            kw["global_layers"] = tuple(int(x) for x in kw["global_layers"])
        valid_fields = cls.__dataclass_fields__.keys()
        return cls(**{k: v for k, v in kw.items() if k in valid_fields})

    @classmethod
    def v2_small(cls, *, grad_checkpoint: bool = True, use_ema: bool = False) -> "ScrollJEPAConfig":
        """Local RTX 4080 v2 preset matching v1 Small capacity (256d, 8L) for exact A/B."""
        return cls(
            patch_size=4,
            embed_dim=256,
            depth=8,
            num_heads=8,
            window_size=8,
            pred_dim=192,
            pred_depth=4,
            pred_heads=6,
            global_layers=(3, 7),
            global_grid=8,
            grad_checkpoint=grad_checkpoint,
            v2_hierarchy=True,
            macro_dim=256,
            macro_depth=2,
            macro_heads=8,
            use_ema=use_ema,
            use_epps_pulley_sigreg=True,
            use_sadl=True,
            sadl_weight=0.25,
            use_sparse_window_drop=True,
            sparse_keep_subblocks=2,
            manifold_geom_weight=0.15,
            manifold_geom_margin=0.25,
            enable_discontinuity_gate=True,
        )

    @classmethod
    def v2_base(cls, *, grad_checkpoint: bool = True, use_ema: bool = False) -> "ScrollJEPAConfig":
        """A100/H100 v2 preset matching Phase 11 Base-PS4 capacity (384d, 12L) + H-JEPA."""
        return cls(
            patch_size=4,
            embed_dim=384,
            depth=12,
            num_heads=12,
            window_size=8,
            pred_dim=256,
            pred_depth=4,
            pred_heads=8,
            global_layers=(3, 7, 11),
            global_grid=8,
            grad_checkpoint=grad_checkpoint,
            v2_hierarchy=True,
            macro_dim=384,
            macro_depth=2,
            macro_heads=12,
            use_ema=use_ema,
            use_epps_pulley_sigreg=True,
            use_sadl=True,
            sadl_weight=0.25,
            use_sparse_window_drop=True,
            sparse_keep_subblocks=2,
            manifold_geom_weight=0.15,
            manifold_geom_margin=0.25,
            enable_discontinuity_gate=True,
        )


def _build_3d_rope_cos_sin(
    gz: int,
    gy: int,
    gx: int,
    head_dim: int,
    device: torch.device,
    dtype: torch.dtype,
    base: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute isotropic 3D axial RoPE `(cos, sin)` of shape `(gz*gy*gx, head_dim)`."""
    pairs_total = head_dim // 2
    p_z = pairs_total // 3
    p_y = pairs_total // 3
    p_x = pairs_total - p_z - p_y

    def _axis_angles(length: int, n_pairs: int) -> torch.Tensor:
        if n_pairs == 0:
            return torch.zeros((length, 0), device=device, dtype=torch.float32)
        freqs = 1.0 / (base ** (torch.arange(0, n_pairs, device=device, dtype=torch.float32) / max(n_pairs, 1)))
        pos = torch.arange(length, device=device, dtype=torch.float32)
        return torch.outer(pos, freqs)  # (L, n_pairs)

    az = _axis_angles(gz, p_z)[:, None, None, :].expand(gz, gy, gx, p_z)
    ay = _axis_angles(gy, p_y)[None, :, None, :].expand(gz, gy, gx, p_y)
    ax = _axis_angles(gx, p_x)[None, None, :, :].expand(gz, gy, gx, p_x)
    angles = torch.cat([az, ay, ax], dim=-1).reshape(gz * gy * gx, pairs_total)
    cos_p = torch.cos(angles)
    sin_p = torch.sin(angles)
    cos = torch.repeat_interleave(cos_p, 2, dim=-1)
    sin = torch.repeat_interleave(sin_p, 2, dim=-1)
    if cos.shape[-1] < head_dim:
        pad = head_dim - cos.shape[-1]
        cos = F.pad(cos, (0, pad), value=1.0)
        sin = F.pad(sin, (0, pad), value=0.0)
    return cos.to(dtype=dtype), sin.to(dtype=dtype)


def _apply_rope_3d(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary embeddings to `x` of shape `(B, H, N, D)` using `(N, D)` or `(B, N, D)` cos/sin."""
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    x_rot = torch.stack((-x_odd, x_even), dim=-1).flatten(-2)
    if cos.ndim == 2:
        c = cos[None, None, :, :]
        s = sin[None, None, :, :]
    else:
        c = cos[:, None, :, :]
        s = sin[:, None, :, :]
    return x * c + x_rot * s


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        h = max(16, ((int(hidden_dim * 2 / 3) + 15) // 16) * 16)
        self.w12 = nn.Linear(dim, 2 * h, bias=False)
        self.w3 = nn.Linear(h, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class RoPEAttention3D(nn.Module):
    """Multi-head self-attention with 3D-RoPE and QK-Norm (bf16-safe)."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim {dim} must be divisible by num_heads {num_heads}")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm = nn.LayerNorm(self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q = _apply_rope_3d(self.q_norm(q), cos, sin)
        k = _apply_rope_3d(self.k_norm(k), cos, sin)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.proj(out.transpose(1, 2).reshape(B, N, C))


class WindowedRoPEBlock3D(nn.Module):
    """3D Local/Shifted-Window Transformer block supporting BOTH dense and true sparse visible-only modes."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        *,
        window_size: int = 8,
        shift_size: int = 0,
        mlp_ratio: float = 3.0,
        layerscale_init: float = 1e-2,
    ) -> None:
        super().__init__()
        self.window_size = int(window_size)
        self.shift_size = int(shift_size)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = RoPEAttention3D(dim, num_heads)
        self.ls1 = nn.Parameter(torch.full((dim,), float(layerscale_init)))
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = SwiGLU(dim, int(dim * mlp_ratio))
        self.ls2 = nn.Parameter(torch.full((dim,), float(layerscale_init)))
        self._rope_cache: dict[tuple[int, int, int, torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_rope(self, wz: int, wy: int, wx: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        key = (wz, wy, wx, device, dtype)
        if key not in self._rope_cache:
            self._rope_cache[key] = _build_3d_rope_cos_sin(wz, wy, wx, self.attn.head_dim, device, dtype)
        return self._rope_cache[key]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Dense full-grid forward: `(B, Gz, Gy, Gx, C)` -> `(B, Gz, Gy, Gx, C)`."""
        B, Gz, Gy, Gx, C = x.shape
        ws = self.window_size
        sh = self.shift_size if min(Gz, Gy, Gx) > ws else 0

        pz = (ws - Gz % ws) % ws
        py = (ws - Gy % ws) % ws
        px = (ws - Gx % ws) % ws

        h = self.norm1(x)
        if pz or py or px:
            h = F.pad(h, (0, 0, 0, px, 0, py, 0, pz))
        Hz, Hy, Hx = h.shape[1], h.shape[2], h.shape[3]

        if sh > 0:
            h = torch.roll(h, shifts=(-sh, -sh, -sh), dims=(1, 2, 3))

        nz, ny, nx = Hz // ws, Hy // ws, Hx // ws
        hw = h.reshape(B, nz, ws, ny, ws, nx, ws, C).permute(0, 1, 3, 5, 2, 4, 6, 7).reshape(B * nz * ny * nx, ws * ws * ws, C)
        cos, sin = self._get_rope(ws, ws, ws, x.device, x.dtype)
        hw = self.attn(hw, cos, sin)
        h = hw.reshape(B, nz, ny, nx, ws, ws, ws, C).permute(0, 1, 4, 2, 5, 3, 6, 7).reshape(B, Hz, Hy, Hx, C)

        if sh > 0:
            h = torch.roll(h, shifts=(sh, sh, sh), dims=(1, 2, 3))
        if pz or py or px:
            h = h[:, :Gz, :Gy, :Gx, :]

        x = x + self.ls1 * h
        x = x + self.ls2 * self.mlp(self.norm2(x))
        return x

    def forward_sparse(self, x: torch.Tensor, vis_bool: torch.Tensor) -> torch.Tensor:
        """True sparse visible-only forward (`LeVJEPA` speedup, ZERO masked-token FLOPs!).

        Requires `vis_bool` (`(B, Gz, Gy, Gx)` bool) to have equal visible token count `K` per
        `ws x ws x ws` window (guaranteed for BOTH `shift=0` and `shift=ws//2` by octant-stratified
        masking!). Uses 100% identical weights and exact 3D-RoPE coordinates as dense `forward()`.
        """
        B, Gz, Gy, Gx, C = x.shape
        ws = self.window_size
        sh = self.shift_size if min(Gz, Gy, Gx) > ws else 0
        if (Gz % ws != 0) or (Gy % ws != 0) or (Gx % ws != 0):
            return self.forward(x)

        nz, ny, nx = Gz // ws, Gy // ws, Gx // ws
        xw = x
        vw = vis_bool
        if sh > 0:
            xw = torch.roll(xw, shifts=(-sh, -sh, -sh), dims=(1, 2, 3))
            vw = torch.roll(vw, shifts=(-sh, -sh, -sh), dims=(1, 2, 3))

        # Partition into windows: (BW, ws^3, C) and (BW, ws^3)
        BW = B * nz * ny * nx
        W3 = ws * ws * ws
        xw_flat = xw.reshape(B, nz, ws, ny, ws, nx, ws, C).permute(0, 1, 3, 5, 2, 4, 6, 7).reshape(BW, W3, C)
        vw_flat = vw.reshape(B, nz, ws, ny, ws, nx, ws).permute(0, 1, 3, 5, 2, 4, 6).reshape(BW, W3)

        # Verify uniform K per window (octant-stratified masking guarantees exact equality)
        counts = vw_flat.sum(dim=1)
        K = int(counts[0].item())
        if K <= 0 or K == W3 or not bool((counts == K).all().item()):
            return self.forward(x)

        # Gather ONLY the K visible tokens per window and their exact local 3D-RoPE embeddings
        idx_k = torch.nonzero(vw_flat, as_tuple=False)[:, 1].reshape(BW, K)  # (BW, K)
        x_vis = torch.gather(xw_flat, 1, idx_k.unsqueeze(-1).expand(BW, K, C))  # (BW, K, C)

        cos_full, sin_full = self._get_rope(ws, ws, ws, x.device, x.dtype)  # (W3, Dh)
        cos_k = cos_full[idx_k]  # (BW, K, Dh)
        sin_k = sin_full[idx_k]  # (BW, K, Dh)

        # Run exact Transformer block ONLY on the K visible tokens!
        h_vis = self.attn(self.norm1(x_vis), cos_k, sin_k)
        x_vis = x_vis + self.ls1 * h_vis
        x_vis = x_vis + self.ls2 * self.mlp(self.norm2(x_vis))

        # Scatter updated visible tokens back to grid (masked slots remain strictly 0.0 -> zero leakage!)
        out_flat = torch.zeros_like(xw_flat)
        out_flat.scatter_(1, idx_k.unsqueeze(-1).expand(BW, K, C), x_vis)
        out = out_flat.reshape(B, nz, ny, nx, ws, ws, ws, C).permute(0, 1, 4, 2, 5, 3, 6, 7).reshape(B, Gz, Gy, Gx, C)
        if sh > 0:
            out = torch.roll(out, shifts=(sh, sh, sh), dims=(1, 2, 3))
        return out


class GlobalMacroMix3D(nn.Module):
    """Crop-wide 3D-RoPE global attention on a pooled `g x g x g` macro grid (supports masked-mean sparse mode)."""

    def __init__(self, dim: int, num_heads: int, *, global_grid: int = 8, layerscale_init: float = 1e-2) -> None:
        super().__init__()
        self.global_grid = int(global_grid)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = RoPEAttention3D(dim, num_heads)
        self.ls1 = nn.Parameter(torch.full((dim,), float(layerscale_init)))
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = SwiGLU(dim, int(dim * 2.5))
        self.ls2 = nn.Parameter(torch.full((dim,), float(layerscale_init)))
        self._rope_cache: dict[tuple[int, torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}

    def forward(self, x: torch.Tensor, vis_bool: torch.Tensor | None = None) -> torch.Tensor:
        B, Gz, Gy, Gx, C = x.shape
        g = min(self.global_grid, Gz, Gy, Gx)
        xc = x.permute(0, 4, 1, 2, 3)  # (B, C, Gz, Gy, Gx)
        if vis_bool is not None:
            vf = vis_bool.to(dtype=xc.dtype).unsqueeze(1)
            num = F.adaptive_avg_pool3d(xc * vf, output_size=(g, g, g))
            den = F.adaptive_avg_pool3d(vf, output_size=(g, g, g)).clamp(min=1e-4)
            pooled = num / den
        else:
            pooled = F.adaptive_avg_pool3d(xc, output_size=(g, g, g))
        tok = pooled.flatten(2).transpose(1, 2)  # (B, g^3, C)
        key = (g, x.device, x.dtype)
        if key not in self._rope_cache:
            self._rope_cache[key] = _build_3d_rope_cos_sin(g, g, g, self.attn.head_dim, x.device, x.dtype)
        cos, sin = self._rope_cache[key]
        h = self.ls1 * self.attn(self.norm1(tok), cos, sin)
        h = h + self.ls2 * self.mlp(self.norm2(tok + h))
        h_grid = h.transpose(1, 2).reshape(B, C, g, g, g)
        up = F.interpolate(h_grid, size=(Gz, Gy, Gx), mode="trilinear", align_corners=False)
        out = x + up.permute(0, 2, 3, 4, 1)
        if vis_bool is not None:
            out = out * vis_bool.unsqueeze(-1).to(dtype=out.dtype)
        return out


class ScrollJEPAViT3D(nn.Module):
    """Isotropic `ps4` 3D-RoPE ViT encoder with strict non-overlapping patch embedding."""

    def __init__(self, cfg: ScrollJEPAConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or ScrollJEPAConfig()
        ps = self.cfg.patch_size
        dim = self.cfg.embed_dim

        self.patch_embed = nn.Conv3d(1, dim, kernel_size=ps, stride=ps, bias=True)
        self.patch_norm = nn.LayerNorm(dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, 1, 1, dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        self.blocks = nn.ModuleList()
        self.global_mix = nn.ModuleDict()
        for i in range(self.cfg.depth):
            shift = (self.cfg.window_size // 2) if (i % 2 == 1) else 0
            self.blocks.append(
                WindowedRoPEBlock3D(
                    dim,
                    self.cfg.num_heads,
                    window_size=self.cfg.window_size,
                    shift_size=shift,
                    mlp_ratio=self.cfg.mlp_ratio,
                    layerscale_init=self.cfg.layerscale_init,
                )
            )
            if i in self.cfg.global_layers:
                self.global_mix[str(i)] = GlobalMacroMix3D(
                    dim,
                    self.cfg.num_heads,
                    global_grid=self.cfg.global_grid,
                    layerscale_init=self.cfg.layerscale_init,
                )
        self.final_norm = nn.LayerNorm(dim)

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        t = self.patch_embed(x).permute(0, 2, 3, 4, 1)
        return self.patch_norm(t)

    def encode_tokens(
        self,
        tok: torch.Tensor,
        *,
        mask_bool: torch.Tensor | None = None,
        sparse_drop: bool = False,
        return_pre_norm: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Encode `(B, Gz, Gy, Gx, C)` tokens.

        If `mask_bool` (`True = masked`) is provided:
          - `sparse_drop=True`: physically drops masked tokens inside every unshifted & shifted
            window (zero leakage, 4x+ faster) and keeps masked positions strictly 0.0.
          - `sparse_drop=False`: replaces masked locations with `mask_token` before attention.
        If `return_pre_norm=True`, returns `(z_post_norm, h_pre_norm)` for SADL regularization.
        """
        vis_bool: torch.Tensor | None = None
        if mask_bool is not None:
            m = mask_bool.unsqueeze(-1)
            if sparse_drop:
                vis_bool = ~mask_bool
                tok = torch.where(m, torch.zeros_like(tok), tok)
            else:
                tok = torch.where(m, self.mask_token.to(dtype=tok.dtype), tok)

        h = tok
        use_ckpt = bool(
            (self.cfg.grad_checkpoint or max(tok.shape[1], tok.shape[2], tok.shape[3]) >= 40)
            and self.training
            and torch.is_grad_enabled()
        )
        for i, blk in enumerate(self.blocks):
            if sparse_drop and vis_bool is not None:
                if use_ckpt:
                    h = checkpoint(blk.forward_sparse, h, vis_bool, use_reentrant=False)
                else:
                    h = blk.forward_sparse(h, vis_bool)
            else:
                if use_ckpt:
                    h = checkpoint(blk, h, use_reentrant=False)
                else:
                    h = blk(h)
            key = str(i)
            if key in self.global_mix:
                gm = self.global_mix[key]
                if sparse_drop and vis_bool is not None:
                    if use_ckpt:
                        h = checkpoint(gm, h, vis_bool, use_reentrant=False)
                    else:
                        h = gm(h, vis_bool)
                else:
                    if use_ckpt:
                        h = checkpoint(gm, h, use_reentrant=False)
                    else:
                        h = gm(h)
        h_pre = h
        z_post = self.final_norm(h_pre)
        if sparse_drop and vis_bool is not None:
            z_post = z_post * vis_bool.unsqueeze(-1).to(dtype=z_post.dtype)
        if return_pre_norm:
            return z_post, h_pre
        return z_post

    def forward(
        self,
        x: torch.Tensor,
        *,
        mask_bool: torch.Tensor | None = None,
        sparse_drop: bool = False,
        return_pre_norm: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        tok = self.patchify(x)
        return self.encode_tokens(tok, mask_bool=mask_bool, sparse_drop=sparse_drop, return_pre_norm=return_pre_norm)


class _GlobalRoPEBlock3D(nn.Module):
    """Full-grid 3D-RoPE Transformer block for compact Level-2 `ps16` macro grids (`6^3..12^3`)."""

    def __init__(self, dim: int, num_heads: int, *, mlp_ratio: float = 2.5, layerscale_init: float = 1e-2) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = RoPEAttention3D(dim, num_heads)
        self.ls1 = nn.Parameter(torch.full((dim,), float(layerscale_init)))
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = SwiGLU(dim, int(dim * mlp_ratio))
        self.ls2 = nn.Parameter(torch.full((dim,), float(layerscale_init)))
        self._rope_cache: dict[tuple[int, int, int, torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, Mz, My, Mx, C)
        B, Mz, My, Mx, C = x.shape
        key = (Mz, My, Mx, x.device, x.dtype)
        if key not in self._rope_cache:
            self._rope_cache[key] = _build_3d_rope_cos_sin(Mz, My, Mx, self.attn.head_dim, x.device, x.dtype)
        cos, sin = self._rope_cache[key]
        tok = x.reshape(B, Mz * My * Mx, C)
        tok = tok + self.ls1 * self.attn(self.norm1(tok), cos, sin)
        tok = tok + self.ls2 * self.mlp(self.norm2(tok))
        return tok.reshape(B, Mz, My, Mx, C)


class ScrollJEPAMacroEncoder3D(nn.Module):
    """H-JEPA Level-2 (`ps16` = 140 um) macro sheet/winding encoder built on Level-1 `ps4` latents.

    Pools Level-1 latents over `4x4x4` cells (strictly masked-mean over visible tokens when sparse)
    and runs crop-wide 3D-RoPE self-attention so Level 2 discards unpredictable fiber noise and
    retains smooth papyrus sheet geometry and wrap topology.
    """

    def __init__(self, cfg: ScrollJEPAConfig) -> None:
        super().__init__()
        self.pool_stride = 4
        self.in_proj = nn.Linear(cfg.embed_dim, cfg.macro_dim, bias=False)
        self.in_norm = nn.LayerNorm(cfg.macro_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, 1, 1, cfg.macro_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.blocks = nn.ModuleList(
            [
                _GlobalRoPEBlock3D(
                    cfg.macro_dim,
                    cfg.macro_heads,
                    mlp_ratio=2.5,
                    layerscale_init=cfg.layerscale_init,
                )
                for _ in range(cfg.macro_depth)
            ]
        )
        self.final_norm = nn.LayerNorm(cfg.macro_dim)

    def pool_l1(self, z1: torch.Tensor, vis_l1: torch.Tensor | None = None) -> torch.Tensor:
        """Pool `(B, Gz, Gy, Gx, C1)` -> `(B, Gz//4, Gy//4, Gx//4, C2)` without masked-token leakage."""
        B, Gz, Gy, Gx, C1 = z1.shape
        s = self.pool_stride
        mz, my, mx = max(1, Gz // s), max(1, Gy // s), max(1, Gx // s)
        zc = z1.permute(0, 4, 1, 2, 3)
        if vis_l1 is not None:
            vf = vis_l1.to(dtype=zc.dtype).unsqueeze(1)
            num = F.adaptive_avg_pool3d(zc * vf, output_size=(mz, my, mx))
            den = F.adaptive_avg_pool3d(vf, output_size=(mz, my, mx)).clamp(min=1e-4)
            pooled = num / den
        else:
            pooled = F.adaptive_avg_pool3d(zc, output_size=(mz, my, mx))
        return self.in_norm(self.in_proj(pooled.permute(0, 2, 3, 4, 1)))

    def forward(
        self,
        z1: torch.Tensor,
        *,
        vis_l1: torch.Tensor | None = None,
        macro_mask_bool: torch.Tensor | None = None,
        return_pre_norm: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        h = self.pool_l1(z1, vis_l1=vis_l1)
        if macro_mask_bool is not None:
            h = torch.where(macro_mask_bool.unsqueeze(-1), self.mask_token.to(dtype=h.dtype), h)
        for blk in self.blocks:
            h = blk(h)
        h_pre = h
        z_post = self.final_norm(h_pre)
        if return_pre_norm:
            return z_post, h_pre
        return z_post


class ScrollJEPAMacroPredictor3D(nn.Module):
    """H-JEPA Level-2 macro latent predictor: predicts masked ~300 um super-blocks across the crop."""

    def __init__(self, cfg: ScrollJEPAConfig) -> None:
        super().__init__()
        pdim = min(cfg.macro_dim, max(128, cfg.pred_dim))
        pheads = max(4, pdim // 32)
        self.in_proj = nn.Linear(cfg.macro_dim, pdim)
        self.pred_mask_token = nn.Parameter(torch.zeros(1, 1, 1, 1, pdim))
        nn.init.trunc_normal_(self.pred_mask_token, std=0.02)
        self.blocks = nn.ModuleList(
            [
                _GlobalRoPEBlock3D(pdim, pheads, mlp_ratio=2.5, layerscale_init=cfg.layerscale_init)
                for _ in range(2)
            ]
        )
        self.out_norm = nn.LayerNorm(pdim)
        self.out_proj = nn.Linear(pdim, cfg.macro_dim)

    def forward(self, z2_ctx: torch.Tensor, macro_mask_bool: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(z2_ctx)
        h = torch.where(macro_mask_bool.unsqueeze(-1), self.pred_mask_token.to(dtype=h.dtype), h)
        for blk in self.blocks:
            h = blk(h)
        return self.out_proj(self.out_norm(h))


class ScrollJEPAPredictor3D(nn.Module):
    """Lightweight 3D-RoPE JEPA Level-1 latent predictor: predicts target latents at masked sites."""

    def __init__(self, cfg: ScrollJEPAConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.in_proj = nn.Linear(cfg.embed_dim, cfg.pred_dim)
        self.pred_mask_token = nn.Parameter(torch.zeros(1, 1, 1, 1, cfg.pred_dim))
        nn.init.trunc_normal_(self.pred_mask_token, std=0.02)

        self.blocks = nn.ModuleList()
        for i in range(cfg.pred_depth):
            shift = (cfg.window_size // 2) if (i % 2 == 1) else 0
            self.blocks.append(
                WindowedRoPEBlock3D(
                    cfg.pred_dim,
                    cfg.pred_heads,
                    window_size=cfg.window_size,
                    shift_size=shift,
                    mlp_ratio=2.5,
                    layerscale_init=cfg.layerscale_init,
                )
            )
        self.global_mix = GlobalMacroMix3D(
            cfg.pred_dim,
            cfg.pred_heads,
            global_grid=cfg.global_grid,
            layerscale_init=cfg.layerscale_init,
        )
        self.out_norm = nn.LayerNorm(cfg.pred_dim)
        self.out_proj = nn.Linear(cfg.pred_dim, cfg.embed_dim)

    def forward(self, z_ctx: torch.Tensor, mask_bool: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(z_ctx)
        h = torch.where(mask_bool.unsqueeze(-1), self.pred_mask_token.to(dtype=h.dtype), h)
        use_ckpt = bool(self.cfg.grad_checkpoint and self.training and torch.is_grad_enabled())
        mid = len(self.blocks) // 2
        for i, blk in enumerate(self.blocks):
            h = checkpoint(blk, h, use_reentrant=False) if use_ckpt else blk(h)
            if i == mid - 1:
                h = checkpoint(self.global_mix, h, use_reentrant=False) if use_ckpt else self.global_mix(h)
        return self.out_proj(self.out_norm(h))


def make_checkerboard_mask_3d(
    batch: int,
    gz: int,
    gy: int,
    gx: int,
    *,
    block_tokens: int = 2,
    parity: int = 0,
    device: torch.device,
) -> torch.Tensor:
    """Deterministic 3D macro-checkerboard mask (`True` = masked) in `(block_tokens)^3` blocks."""
    zz = (torch.arange(gz, device=device) // block_tokens)[:, None, None]
    yy = (torch.arange(gy, device=device) // block_tokens)[None, :, None]
    xx = (torch.arange(gx, device=device) // block_tokens)[None, None, :]
    m = ((zz + yy + xx) % 2 == int(parity)).unsqueeze(0).expand(batch, gz, gy, gx).contiguous()
    return m


def sample_octant_sparse_mask_3d(
    batch: int,
    gz: int,
    gy: int,
    gx: int,
    *,
    window_size: int = 8,
    keep_subblocks: int = 2,
    checkerboard_prob: float = 0.30,
    device: torch.device,
) -> tuple[torch.Tensor, bool]:
    """Octant-stratified `2x2x2`-token block mask (`True` = masked) for true sparse window dropping.

    Every `4x4x4`-token half-window octant contains `2x2x2 = 8` sub-blocks of size `2x2x2` tokens
    (`8^3` vox = 72 um). Keeping an exact `keep_subblocks` (default 2 of 8 = 75% dropping; or 4 of 8
    for exact 50% checkerboard!) inside every octant guarantees:
      1. EVERY unshifted `8x8x8` window has the EXACT same visible count `K = 8 * keep_subblocks * 8`.
      2. EVERY half-shifted (`shift=4`) `8x8x8` window ALSO has the EXACT same visible count `K`!
      3. Zero padding, zero attention masks, zero raw-voxel leakage.
    """
    oct_sz = window_size // 2
    sub_sz = oct_sz // 2
    if (
        oct_sz < 2
        or sub_sz < 1
        or (gz % oct_sz != 0)
        or (gy % oct_sz != 0)
        or (gx % oct_sz != 0)
    ):
        return sample_scroll_jepa_mask_3d(batch, gz, gy, gx, device=device, checkerboard_prob=checkerboard_prob)

    if torch.rand((), device=device).item() < checkerboard_prob:
        parity = int(torch.randint(0, 2, (1,), device=device).item())
        return make_checkerboard_mask_3d(batch, gz, gy, gx, block_tokens=sub_sz, parity=parity, device=device), True

    oz, oy, ox = gz // oct_sz, gy // oct_sz, gx // oct_sz
    k_keep = max(1, min(7, int(keep_subblocks)))
    # Random scores per (B, oz, oy, ox, 8) sub-blocks -> keep smallest k_keep as visible (False)
    scores = torch.rand((batch, oz, oy, ox, 8), device=device)
    order = torch.argsort(scores, dim=-1)
    vis_sub = torch.zeros((batch, oz, oy, ox, 8), dtype=torch.bool, device=device)
    vis_sub.scatter_(-1, order[..., :k_keep], True)
    vis_grid = (
        vis_sub.reshape(batch, oz, oy, ox, 2, 2, 2)
        .permute(0, 1, 4, 2, 5, 3, 6)
        .reshape(batch, oz * 2, oy * 2, ox * 2)
    )
    if sub_sz > 1:
        vis_grid = (
            vis_grid.repeat_interleave(sub_sz, dim=1)
            .repeat_interleave(sub_sz, dim=2)
            .repeat_interleave(sub_sz, dim=3)
        )
    return (~vis_grid).contiguous(), False


def sample_macro_mask_3d(
    batch: int,
    mz: int,
    my: int,
    mx: int,
    *,
    device: torch.device,
    mask_ratio: float = 0.45,
) -> torch.Tensor:
    """Sample `2x2x2` macro super-block masks (~300 um, 3-4 papyrus wraps) for H-JEPA Level 2."""
    mask = torch.zeros((batch, mz, my, mx), dtype=torch.bool, device=device)
    if min(mz, my, mx) < 2:
        mask = torch.rand((batch, mz, my, mx), device=device) < mask_ratio
        return mask
    n_blocks = max(2, int(round((mz * my * mx * mask_ratio) / 8.0)))
    for b in range(batch):
        for _ in range(n_blocks):
            bz = int(torch.randint(2, min(4, mz) + 1, (1,)).item())
            by = int(torch.randint(2, min(4, my) + 1, (1,)).item())
            bx = int(torch.randint(2, min(4, mx) + 1, (1,)).item())
            z0 = int(torch.randint(0, max(1, mz - bz + 1), (1,)).item())
            y0 = int(torch.randint(0, max(1, my - by + 1), (1,)).item())
            x0 = int(torch.randint(0, max(1, mx - bx + 1), (1,)).item())
            mask[b, z0 : z0 + bz, y0 : y0 + by, x0 : x0 + bx] = True
        frac = float(mask[b].float().mean().item())
        if frac > 0.75:
            keep = torch.rand((mz, my, mx), device=device) < 0.35
            mask[b] = mask[b] & (~keep)
        elif frac < 0.15:
            mask[b, : max(1, mz // 2), : max(1, my // 2), : max(1, mx // 2)] = True
    return mask


def sample_scroll_jepa_mask_3d(
    batch: int,
    gz: int,
    gy: int,
    gx: int,
    *,
    device: torch.device,
    checkerboard_prob: float = 0.30,
    num_blocks: int = 6,
    min_block: int = 4,
    max_block: int = 10,
) -> tuple[torch.Tensor, bool]:
    """Sample either a scroll stroke-scale multi-block 3D mask (70%) or checkerboard mask (30%)."""
    if torch.rand((), device=device).item() < checkerboard_prob:
        parity = int(torch.randint(0, 2, (1,), device=device).item())
        return make_checkerboard_mask_3d(batch, gz, gy, gx, block_tokens=2, parity=parity, device=device), True

    mask = torch.zeros((batch, gz, gy, gx), dtype=torch.bool, device=device)
    hi_z = min(max_block, max(min_block + 1, gz // 2))
    hi_y = min(max_block, max(min_block + 1, gy // 2))
    hi_x = min(max_block, max(min_block + 1, gx // 2))
    for b in range(batch):
        for _ in range(num_blocks):
            bz = int(torch.randint(min_block, hi_z + 1, (1,)).item())
            by = int(torch.randint(min_block, hi_y + 1, (1,)).item())
            bx = int(torch.randint(min_block, hi_x + 1, (1,)).item())
            z0 = int(torch.randint(0, max(1, gz - bz + 1), (1,)).item())
            y0 = int(torch.randint(0, max(1, gy - by + 1), (1,)).item())
            x0 = int(torch.randint(0, max(1, gx - bx + 1), (1,)).item())
            mask[b, z0 : z0 + bz, y0 : y0 + by, x0 : x0 + bx] = True
        frac = float(mask[b].float().mean().item())
        if frac > 0.80:
            keep = torch.rand((gz, gy, gx), device=device) < 0.30
            mask[b] = mask[b] & (~keep)
        elif frac < 0.10:
            mask[b, gz // 4 : (3 * gz) // 4, gy // 4 : (3 * gy) // 4, gx // 4 : (3 * gx) // 4] = True
    return mask, False


def sigreg_isotropic_loss(
    tokens: torch.Tensor,
    *,
    max_samples: int = 2048,
    var_target: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """v1 VICReg-style variance + off-diagonal covariance regularizer (kept for v1 compatibility)."""
    z = tokens.float()
    if z.ndim > 2:
        z = z.reshape(-1, z.shape[-1])
    N, C = z.shape
    if N > max_samples:
        idx = torch.randperm(N, device=z.device)[:max_samples]
        z = z[idx]
        N = max_samples

    z_centered = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(z_centered.var(dim=0, unbiased=False) + 1e-4)
    loss_var = F.relu(var_target - std).mean()

    cov = (z_centered.T @ z_centered) / max(N - 1, 1)
    eye = torch.eye(C, device=z.device, dtype=cov.dtype)
    off_diag = cov * (1.0 - eye)
    loss_cov = (off_diag.pow(2).sum() / C).clamp_max(50.0)

    stats = {
        "tok_std": float(std.mean().item()),
        "active_dim_frac": float((std > 0.35).float().mean().item()),
        "loss_var": float(loss_var.item()),
        "loss_cov": float(loss_cov.item()),
    }
    return loss_var + 0.04 * loss_cov, stats


def epps_pulley_sigreg_loss(
    tokens: torch.Tensor,
    *,
    num_slices: int = 128,
    t_min: float = 0.2,
    t_max: float = 4.0,
    num_knots: int = 17,
    lam: float = 1.0,
    max_samples: int = 2048,
    sample_idx: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float, dict[str, float]]:
    """True Cramér-Wold + Epps-Pulley SIGReg (LeWorldModel `2603.19312` / LeVJEPA `2608.27395`).

    Projects tokens onto `num_slices` random unit-sphere directions and matches every 1D marginal
    characteristic function to N(0, 1) via weighted Epps-Pulley quadrature on `[t_min, t_max]`.

    Returns `(loss_sigreg, d_zero_analytic, stats)`.
    """
    with torch.amp.autocast(device_type=tokens.device.type, enabled=False):
        z = tokens.float()
        if z.ndim > 2:
            z = z.reshape(-1, z.shape[-1])
        N, C = z.shape
        if sample_idx is not None:
            z = z[sample_idx]
            N = int(z.shape[0])
        elif N > max_samples:
            idx = torch.randperm(N, device=z.device)[:max_samples]
            z = z[idx]
            N = max_samples

        # Sample M unit-norm directions uniformly on S^{C-1}
        u = F.normalize(torch.randn((C, num_slices), device=z.device, dtype=torch.float32), dim=0)
        h = z @ u  # (N, M)

        t = torch.linspace(t_min, t_max, num_knots, device=z.device, dtype=torch.float32)  # (K,)
        w = torch.exp(-0.5 * (t / float(lam)).pow(2))  # (K,)
        phi0 = torch.exp(-0.5 * t.pow(2))  # (K,)

        th = h.unsqueeze(-1) * t[None, None, :]  # (N, M, K)
        re_phi = torch.cos(th).mean(dim=0)  # (M, K)
        im_phi = torch.sin(th).mean(dim=0)  # (M, K)

        diff2 = (re_phi - phi0[None, :]).pow(2) + im_phi.pow(2)
        # Factor 2 for symmetry over [-t_max, -t_min] U [t_min, t_max]
        t_stat = 2.0 * torch.trapz(w[None, :] * diff2, t, dim=-1)  # (M,)
        loss_sig = t_stat.mean()
        d_zero = float((2.0 * torch.trapz(w * (1.0 - phi0).pow(2), t)).item())

        with torch.no_grad():
            zc = z - z.mean(dim=0, keepdim=True)
            std = torch.sqrt(zc.var(dim=0, unbiased=False) + 1e-4)
            stats = {
                "tok_std": float(std.mean().item()),
                "active_dim_frac": float((std > 0.35).float().mean().item()),
                "loss_ep_sigreg": float(loss_sig.item()),
            }
        return loss_sig, d_zero, stats


def sadl_supply_demand_loss(
    h_pre: torch.Tensor,
    z_post: torch.Tensor,
    *,
    demand_reg_val: torch.Tensor,
    demand_reg_zero: float,
    rho: float = 0.05,
    gamma: float = 10.0,
    eps: float = 1e-4,
    max_samples: int = 1024,
) -> tuple[torch.Tensor, dict[str, float]]:
    """SADL Supply And Demand Loss (`2611.21596`) constraining pre-norm encoder representations `H`.

    Reads detached demand `q = sqrt(q_reg * q_exc)` at endpoint `Z`, computes encoder supply
    `k = min(k_exc(H), k_tr(H, sg(Z)))`, and applies one-sided `[log((q + eps)/(k + eps))]_+^2`
    strictly when supply falls short of demand (zero when healthy!).
    """
    with torch.amp.autocast(device_type=h_pre.device.type, enabled=False):
        H = h_pre.float()
        Z = z_post.detach().float()
        if H.ndim > 2:
            H = H.reshape(-1, H.shape[-1])
        if Z.ndim > 2:
            Z = Z.reshape(-1, Z.shape[-1])
        N = int(H.shape[0])
        if N > max_samples:
            idx = torch.randperm(N, device=H.device)[:max_samples]
            H = H[idx]
            Z = Z[idx]
            N = max_samples

        d_H, d_Z = int(H.shape[1]), int(Z.shape[1])

        def _excitation(X: torch.Tensor) -> torch.Tensor:
            xc = X - X.mean(dim=0, keepdim=True)
            tr_sig = xc.pow(2).sum() / max(N, 1)
            e_tot = X.pow(2).sum() / max(N, 1)
            return (tr_sig / (e_tot + eps)).clamp(0.0, 1.0)

        # Detached endpoint demand capacity q = sqrt(q_reg * q_exc)
        with torch.no_grad():
            q_reg = (1.0 - demand_reg_val.detach().float() / max(float(demand_reg_zero), 1e-6)).clamp(0.0, 1.0)
            q_exc = _excitation(Z)
            q = torch.sqrt((q_reg * q_exc).clamp(min=0.0))

        # Encoder supply excitation k_exc(H)
        k_exc = _excitation(H)

        # Encoder->Endpoint whitened cross-covariance transmission k_tr (SADL Appendix A.3)
        Hc = H - H.mean(dim=0, keepdim=True)
        Zc = Z - Z.mean(dim=0, keepdim=True)
        sig_H = (Hc.T @ Hc) / max(N, 1)
        sig_Z = (Zc.T @ Zc) / max(N, 1)
        sig_HZ = (Hc.T @ Zc) / max(N, 1)

        tau_H = (torch.diagonal(sig_H).sum() / max(d_H, 1)).clamp(min=eps)
        tau_Z = (torch.diagonal(sig_Z).sum() / max(d_Z, 1)).clamp(min=eps)
        eye_H = torch.eye(d_H, device=H.device, dtype=torch.float32)
        eye_Z = torch.eye(d_Z, device=Z.device, dtype=torch.float32)
        A_H = sig_H + float(rho) * tau_H * eye_H
        A_Z = sig_Z + float(rho) * tau_Z * eye_Z

        # Exact SPD log-det identity for SADL Appendix A.3 transmission k_tr:
        #   sum_i log(1 + gamma * s_i^2) = logdet(A_Z + gamma * sig_HZ^T A_H^{-1} sig_HZ) - logdet(A_Z)
        # Uses strictly SPD Cholesky solve + slogdet (infinitely smooth even under degenerate eigenvalues;
        # completely avoids 1/(lambda_i - lambda_j) NaN gradients from eigh/svdvals backward!).
        sol = torch.linalg.solve(A_H, sig_HZ)  # A_H^{-1} @ sig_HZ, shape (d_H, d_Z)
        M_spd = A_Z + float(gamma) * (sig_HZ.T @ sol)
        M_spd = 0.5 * (M_spd + M_spd.T)
        _, logdet_M = torch.linalg.slogdet(M_spd)
        with torch.no_grad():
            _, logdet_AZ = torch.linalg.slogdet(A_Z)
        m_rank = max(1, min(d_H, d_Z, N - 1))
        k_tr = ((logdet_M - logdet_AZ) / (m_rank * math.log(1.0 + float(gamma)))).clamp(0.0, 1.0)

        k = torch.minimum(k_exc, k_tr)
        loss_sadl = F.relu(torch.log((q + eps) / (k + eps))).pow(2)

        with torch.no_grad():
            eig_H = torch.linalg.eigvalsh(sig_H).clamp(min=1e-12)
            p_eig = eig_H / eig_H.sum()
            erank_H = math.exp(float(-(p_eig * p_eig.log()).sum().item()))
            stats = {
                "sadl_q": float(q.item()),
                "sadl_k_exc": float(k_exc.item()),
                "sadl_k_tr": float(k_tr.item()),
                "erank_H": float(erank_H),
                "loss_sadl": float(loss_sadl.item()),
            }
        return loss_sadl, stats


def sheet_manifold_geometry_loss(
    ct_norm: torch.Tensor,
    z_grid: torch.Tensor,
    vis_bool: torch.Tensor | None = None,
    *,
    margin: float = 0.25,
    max_anchors: int = 512,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Unsupervised 3D sheet-manifold geometry regularizer (pure CT structure tensor, zero labels!).

    On high-anisotropy papyrus sheet tokens, enforces that a 1-hop step along the local sheet
    tangent stays closer in latent space than a 2-token step along the sheet normal (across the
    air gap / adjacent wrap), directly countering Euclidean cross-wrap saturation (Paper 6).
    """
    B, Gz, Gy, Gx, C = z_grid.shape
    device = z_grid.device
    if min(Gz, Gy, Gx) < 6:
        z0 = torch.tensor(0.0, device=device)
        return z0, {"loss_geom": 0.0, "geom_sep": 0.0}

    with torch.amp.autocast(device_type=device.type, enabled=False), torch.no_grad():
        ct_q = F.adaptive_avg_pool3d(ct_norm.float(), output_size=(Gz, Gy, Gx))[:, 0]  # (B, Gz, Gy, Gx)
        # Central finite differences
        gz_d = F.pad(ct_q[:, 2:, :, :] - ct_q[:, :-2, :, :], (0, 0, 0, 0, 1, 1)) * 0.5
        gy_d = F.pad(ct_q[:, :, 2:, :] - ct_q[:, :, :-2, :], (0, 0, 1, 1, 0, 0)) * 0.5
        gx_d = F.pad(ct_q[:, :, :, 2:] - ct_q[:, :, :, :-2], (1, 1, 0, 0, 0, 0)) * 0.5
        # Smooth 3x3x3 structure tensor components
        def _sm(a: torch.Tensor) -> torch.Tensor:
            return F.avg_pool3d(a.unsqueeze(1), kernel_size=3, stride=1, padding=1)[:, 0]

        jzz, jyy, jxx = _sm(gz_d * gz_d), _sm(gy_d * gy_d), _sm(gx_d * gx_d)
        jzy, jzx, jyx = _sm(gz_d * gy_d), _sm(gz_d * gx_d), _sm(gy_d * gx_d)
        # Interior mask (leave 2-token border for safe +-2 normal hop)
        interior = torch.zeros((B, Gz, Gy, Gx), dtype=torch.bool, device=device)
        interior[:, 2:-2, 2:-2, 2:-2] = True
        if vis_bool is not None:
            interior = interior & vis_bool
        # Energy proxy for fast candidate selection before 3x3 eigh
        tr_j = jzz + jyy + jxx
        cand_mask = interior & (tr_j > tr_j.mean())
        coords = torch.nonzero(cand_mask, as_tuple=False)  # (M, 4) -> (b, z, y, x)
        if coords.shape[0] == 0:
            z0 = torch.tensor(0.0, device=device)
            return z0, {"loss_geom": 0.0, "geom_sep": 0.0}
        if coords.shape[0] > max_anchors:
            perm = torch.randperm(coords.shape[0], device=device)[:max_anchors]
            coords = coords[perm]
        cb, cz, cy, cx = coords[:, 0], coords[:, 1], coords[:, 2], coords[:, 3]
        J = torch.stack(
            [
                torch.stack([jzz[cb, cz, cy, cx], jzy[cb, cz, cy, cx], jzx[cb, cz, cy, cx]], dim=-1),
                torch.stack([jzy[cb, cz, cy, cx], jyy[cb, cz, cy, cx], jyx[cb, cz, cy, cx]], dim=-1),
                torch.stack([jzx[cb, cz, cy, cx], jyx[cb, cz, cy, cx], jxx[cb, cz, cy, cx]], dim=-1),
            ],
            dim=-2,
        )  # (A, 3, 3)
        evals, evecs = torch.linalg.eigh(J)  # ascending: 0=tangent, 2=normal
        planarity = (evals[:, 2] - evals[:, 1]) / (evals.sum(dim=-1) + 1e-5)
        keep = planarity > 0.25
        if int(keep.sum().item()) < 8:
            z0 = torch.tensor(0.0, device=device)
            return z0, {"loss_geom": 0.0, "geom_sep": 0.0}
        cb, cz, cy, cx = cb[keep], cz[keep], cy[keep], cx[keep]
        t_vec = evecs[keep, :, 0]  # smallest eigenvalue -> along sheet tangent
        n_vec = evecs[keep, :, 2]  # largest eigenvalue -> across sheet normal

        # Snap unit tangent to nearest 1-hop integer offset, normal to 2-hop offset across sheet/air
        t_off = torch.round(t_vec / t_vec.abs().max(dim=-1, keepdim=True).values.clamp(min=1e-4)).long()
        n_off = torch.round(2.0 * n_vec).long()
        tz = (cz + t_off[:, 0]).clamp(0, Gz - 1)
        ty = (cy + t_off[:, 1]).clamp(0, Gy - 1)
        tx = (cx + t_off[:, 2]).clamp(0, Gx - 1)
        nz = (cz + n_off[:, 0]).clamp(0, Gz - 1)
        ny = (cy + n_off[:, 1]).clamp(0, Gy - 1)
        nx = (cx + n_off[:, 2]).clamp(0, Gx - 1)

        if vis_bool is not None:
            both_vis = vis_bool[cb, tz, ty, tx] & vis_bool[cb, nz, ny, nx]
            if int(both_vis.sum().item()) < 8:
                z0 = torch.tensor(0.0, device=device)
                return z0, {"loss_geom": 0.0, "geom_sep": 0.0}
            cb, cz, cy, cx = cb[both_vis], cz[both_vis], cy[both_vis], cx[both_vis]
            tz, ty, tx = tz[both_vis], ty[both_vis], tx[both_vis]
            nz, ny, nx = nz[both_vis], ny[both_vis], nx[both_vis]

    z_a = F.normalize(z_grid[cb, cz, cy, cx].float(), dim=-1)
    z_t = F.normalize(z_grid[cb, tz, ty, tx].float(), dim=-1)
    z_n = F.normalize(z_grid[cb, nz, ny, nx].float(), dim=-1)

    cos_t = (z_a * z_t).sum(dim=-1)
    cos_n = (z_a * z_n).sum(dim=-1)
    # Want cos_t > cos_n + margin -> d_cos_t < d_cos_n - margin
    loss_geom = F.relu(float(margin) + (1.0 - cos_t) - (1.0 - cos_n)).mean()
    sep = float((cos_t - cos_n).mean().item())
    return loss_geom, {"loss_geom": float(loss_geom.item()), "geom_sep": sep}


class ScrollJEPAModel(nn.Module):
    """Full self-supervised Scroll-JEPA-3D wrapper (v1 flat EMA or v2 Hierarchical SIGReg+SADL)."""

    def __init__(self, cfg: ScrollJEPAConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or ScrollJEPAConfig()
        self.context_encoder = ScrollJEPAViT3D(self.cfg)
        if self.cfg.use_ema:
            self.target_encoder: ScrollJEPAViT3D | None = copy.deepcopy(self.context_encoder)
            for p in self.target_encoder.parameters():
                p.requires_grad_(False)
            self.target_encoder.eval()
        else:
            self.target_encoder = None
        self.predictor = ScrollJEPAPredictor3D(self.cfg)

        # Optional H-JEPA Level-2 (`ps16` = 140 um) macro sheet/winding hierarchy
        if self.cfg.v2_hierarchy:
            self.macro_encoder: ScrollJEPAMacroEncoder3D | None = ScrollJEPAMacroEncoder3D(self.cfg)
            self.macro_predictor: ScrollJEPAMacroPredictor3D | None = ScrollJEPAMacroPredictor3D(self.cfg)
            if self.cfg.use_ema:
                self.macro_target_encoder: ScrollJEPAMacroEncoder3D | None = copy.deepcopy(self.macro_encoder)
                for p in self.macro_target_encoder.parameters():
                    p.requires_grad_(False)
                self.macro_target_encoder.eval()
            else:
                self.macro_target_encoder = None
        else:
            self.macro_encoder = None
            self.macro_predictor = None
            self.macro_target_encoder = None

    def get_target_encoder(self) -> ScrollJEPAViT3D:
        return self.target_encoder if self.target_encoder is not None else self.context_encoder

    def get_macro_target_encoder(self) -> ScrollJEPAMacroEncoder3D | None:
        if self.macro_target_encoder is not None:
            return self.macro_target_encoder
        return self.macro_encoder

    def trainable_parameters(self) -> list[nn.Parameter]:
        """All trainable parameters (context encoder + predictor + optional H-JEPA Level 2)."""
        params = list(self.context_encoder.parameters()) + list(self.predictor.parameters())
        if self.macro_encoder is not None:
            params.extend(self.macro_encoder.parameters())
        if self.macro_predictor is not None:
            params.extend(self.macro_predictor.parameters())
        return params

    @torch.no_grad()
    def update_target_ema(self, momentum: float) -> None:
        m = float(momentum)
        if self.target_encoder is not None:
            for p_t, p_c in zip(self.target_encoder.parameters(), self.context_encoder.parameters()):
                p_t.data.mul_(m).add_(p_c.data, alpha=1.0 - m)
        if self.macro_target_encoder is not None and self.macro_encoder is not None:
            for p_t, p_c in zip(self.macro_target_encoder.parameters(), self.macro_encoder.parameters()):
                p_t.data.mul_(m).add_(p_c.data, alpha=1.0 - m)

    def forward_pretrain(
        self,
        ct_norm: torch.Tensor,
        *,
        checkerboard_prob: float = 0.30,
        sigreg_weight: float = 0.20,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Run one Scroll-JEPA-3D (v1 or v2) self-supervised forward step."""
        B, _, D, H, W = ct_norm.shape
        ps = self.cfg.patch_size
        gz, gy, gx = D // ps, H // ps, W // ps

        if self.cfg.use_sparse_window_drop:
            mask_bool, is_cb = sample_octant_sparse_mask_3d(
                B,
                gz,
                gy,
                gx,
                window_size=self.cfg.window_size,
                keep_subblocks=self.cfg.sparse_keep_subblocks,
                checkerboard_prob=checkerboard_prob,
                device=ct_norm.device,
            )
        else:
            mask_bool, is_cb = sample_scroll_jepa_mask_3d(
                B, gz, gy, gx, device=ct_norm.device, checkerboard_prob=checkerboard_prob
            )
        vis_bool = ~mask_bool

        tgt_enc = self.get_target_encoder()
        with torch.no_grad():
            z_tgt = tgt_enc(ct_norm, mask_bool=None, sparse_drop=False)
            assert isinstance(z_tgt, torch.Tensor)
            z_tgt = z_tgt.detach()
            z_tgt_norm = F.layer_norm(z_tgt.float(), (z_tgt.shape[-1],))

        if self.cfg.use_sadl:
            z_ctx, h_pre = self.context_encoder(
                ct_norm,
                mask_bool=mask_bool,
                sparse_drop=self.cfg.use_sparse_window_drop,
                return_pre_norm=True,
            )
        else:
            z_ctx = self.context_encoder(
                ct_norm,
                mask_bool=mask_bool,
                sparse_drop=self.cfg.use_sparse_window_drop,
                return_pre_norm=False,
            )
            h_pre = None

        z_pred = self.predictor(z_ctx, mask_bool)

        p_m = z_pred[mask_bool].float()
        t_m = z_tgt_norm[mask_bool].float()
        loss_l1 = F.smooth_l1_loss(p_m, t_m, beta=0.5)
        cos_sim = F.cosine_similarity(p_m, t_m, dim=-1).mean()
        loss_cos = 1.0 - cos_sim

        vis_tokens = z_ctx[vis_bool]
        logs: dict[str, float] = {
            "loss_jepa_l1": float(loss_l1.item()),
            "jepa_cos": float(cos_sim.item()),
            "mask_frac": float(mask_bool.float().mean().item()),
            "is_checkerboard": 1.0 if is_cb else 0.0,
        }

        if self.cfg.use_epps_pulley_sigreg:
            loss_sig, d_zero, sig_stats = epps_pulley_sigreg_loss(vis_tokens)
            logs.update(sig_stats)
        else:
            loss_sig, sig_stats = sigreg_isotropic_loss(vis_tokens)
            d_zero = 1.0
            logs.update(sig_stats)
        logs["loss_sigreg"] = float(loss_sig.item())

        total = loss_l1 + 0.25 * loss_cos + float(sigreg_weight) * loss_sig

        # SADL Pre-Norm Supply-Demand Regularizer (Paper 4)
        if self.cfg.use_sadl and h_pre is not None:
            loss_sadl, sadl_stats = sadl_supply_demand_loss(
                h_pre[vis_bool],
                vis_tokens,
                demand_reg_val=loss_sig,
                demand_reg_zero=d_zero,
            )
            total = total + float(self.cfg.sadl_weight) * loss_sadl
            logs.update(sadl_stats)

        # Unsupervised 3D Sheet-Manifold Geometry Regularizer (Paper 6)
        if self.cfg.manifold_geom_weight > 0.0:
            loss_geom, geom_stats = sheet_manifold_geometry_loss(
                ct_norm,
                z_ctx,
                vis_bool=vis_bool,
                margin=self.cfg.manifold_geom_margin,
            )
            total = total + float(self.cfg.manifold_geom_weight) * loss_geom
            logs.update(geom_stats)

        # H-JEPA Level-2 (`ps16` = 140 um) Macro Hierarchy Loss (Paper 3)
        if self.cfg.v2_hierarchy and self.macro_encoder is not None and self.macro_predictor is not None:
            mz, my, mx = max(1, gz // 4), max(1, gy // 4), max(1, gx // 4)
            macro_mask = sample_macro_mask_3d(B, mz, my, mx, device=ct_norm.device)
            macro_tgt_enc = self.get_macro_target_encoder()
            assert macro_tgt_enc is not None
            with torch.no_grad():
                z2_tgt = macro_tgt_enc(z_tgt, vis_l1=None, macro_mask_bool=None, return_pre_norm=False)
                assert isinstance(z2_tgt, torch.Tensor)
                z2_tgt_norm = F.layer_norm(z2_tgt.float(), (z2_tgt.shape[-1],))

            z2_ctx, h2_pre = self.macro_encoder(
                z_ctx,
                vis_l1=vis_bool if self.cfg.use_sparse_window_drop else None,
                macro_mask_bool=macro_mask,
                return_pre_norm=True,
            )
            z2_pred = self.macro_predictor(z2_ctx, macro_mask)

            p2_m = z2_pred[macro_mask].float()
            t2_m = z2_tgt_norm[macro_mask].float()
            loss_l2 = F.smooth_l1_loss(p2_m, t2_m, beta=0.5)
            cos2 = F.cosine_similarity(p2_m, t2_m, dim=-1).mean()

            vis_z2 = z2_ctx[~macro_mask]
            loss_sig2, d_zero2, _ = epps_pulley_sigreg_loss(vis_z2, max_samples=1024)
            total = total + 0.50 * (loss_l2 + 0.25 * (1.0 - cos2)) + 0.50 * float(sigreg_weight) * loss_sig2
            logs["loss_l2_macro"] = float(loss_l2.item())
            logs["l2_cos"] = float(cos2.item())

            if self.cfg.use_sadl:
                loss_sadl2, sadl2_stats = sadl_supply_demand_loss(
                    h2_pre[~macro_mask],
                    vis_z2,
                    demand_reg_val=loss_sig2,
                    demand_reg_zero=d_zero2,
                    max_samples=512,
                )
                total = total + 0.50 * float(self.cfg.sadl_weight) * loss_sadl2
                logs["erank_H2"] = sadl2_stats["erank_H"]
                logs["loss_sadl2"] = sadl2_stats["loss_sadl"]

        logs["loss_total"] = float(total.item())
        return total, logs

    @torch.no_grad()
    def compute_leak_free_residual(
        self,
        ct_norm: torch.Tensor,
        *,
        block_tokens: int = 2,
        use_target_encoder: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute full `z_actual`, leak-free `z_residual = z_actual - z_pred`, and scalar
        surprise energy `||z_residual||_2` via 2-pass complementary 3D checkerboard masking.
        """
        enc = self.get_target_encoder() if use_target_encoder else self.context_encoder
        B, _, D, H, W = ct_norm.shape
        ps = self.cfg.patch_size
        gz, gy, gx = D // ps, H // ps, W // ps

        tok_raw = enc.patchify(ct_norm)
        z_actual = enc.encode_tokens(tok_raw, mask_bool=None, sparse_drop=False)
        assert isinstance(z_actual, torch.Tensor)
        z_actual_ln = F.layer_norm(z_actual.float(), (z_actual.shape[-1],))

        m0 = make_checkerboard_mask_3d(B, gz, gy, gx, block_tokens=block_tokens, parity=0, device=ct_norm.device)
        m1 = ~m0

        use_sparse = bool(self.cfg.use_sparse_window_drop)
        z_ctx0 = enc.encode_tokens(tok_raw, mask_bool=m0, sparse_drop=use_sparse)
        assert isinstance(z_ctx0, torch.Tensor)
        z_pred0 = self.predictor(z_ctx0, m0)
        z_ctx1 = enc.encode_tokens(tok_raw, mask_bool=m1, sparse_drop=use_sparse)
        assert isinstance(z_ctx1, torch.Tensor)
        z_pred1 = self.predictor(z_ctx1, m1)

        z_pred = torch.where(m0.unsqueeze(-1), z_pred0, z_pred1).float()
        z_res = z_actual_ln - z_pred
        mag = torch.linalg.vector_norm(z_res, dim=-1, keepdim=True) / math.sqrt(z_res.shape[-1])

        return (
            z_actual.permute(0, 4, 1, 2, 3).contiguous(),
            z_res.to(dtype=z_actual.dtype).permute(0, 4, 1, 2, 3).contiguous(),
            mag.to(dtype=z_actual.dtype).permute(0, 4, 1, 2, 3).contiguous(),
        )
