"""Unit tests for prize-compliant zero-mesh TangentFrameSlabDecoder3D."""
from __future__ import annotations

import torch

from scroll_jepa3d.backbone import ScrollJEPAConfig
from scroll_jepa3d.dualstream import ScrollJEPADualStream3D
from scroll_jepa3d.tangent_decoder import (
    TangentFrameSlabDecoder3D,
    build_fiber_aligned_tangent_frame,
    build_structure_tensor_tangent_frame,
)


def test_fiber_aligned_tangent_frame_orthonormality() -> None:
    torch.manual_seed(0)
    n = torch.randn(64, 3)
    # Include degenerate cases: zero gradient and gradient strictly collinear with n
    g = torch.randn(64, 3)
    g[:16] = 0.0
    g[16:32] = n[16:32] * 3.0

    t1, t2 = build_fiber_aligned_tangent_frame(n, g)
    n_u = torch.nn.functional.normalize(n, dim=-1)

    assert torch.allclose(t1.norm(dim=-1), torch.ones(64), atol=1e-5)
    assert torch.allclose(t2.norm(dim=-1), torch.ones(64), atol=1e-5)
    assert (t1 * n_u).sum(dim=-1).abs().max().item() < 1e-5
    assert (t2 * n_u).sum(dim=-1).abs().max().item() < 1e-5
    assert (t1 * t2).sum(dim=-1).abs().max().item() < 1e-5


def test_tangent_slab_decoder_geometry_detachment_and_gradients() -> None:
    torch.manual_seed(1)
    dec = TangentFrameSlabDecoder3D(out_channels=24, top_k_frac=0.25, chunk_size=128)
    ct = torch.randn(1, 1, 32, 32, 32)
    sdf = torch.randn(1, 1, 32, 32, 32, requires_grad=True)
    nrm = torch.nn.functional.normalize(torch.randn(1, 3, 32, 32, 32), dim=1).detach().requires_grad_(True)
    sp = torch.rand(1, 1, 32, 32, 32, requires_grad=True)

    feat = dec(ct, sdf, nrm, sp)
    assert feat.shape == (1, 24, 32, 32, 32)
    assert torch.isfinite(feat).all()

    feat.pow(2).mean().backward()
    # Geometry inputs MUST stay strictly detached from ink gradients
    assert sdf.grad is None
    assert nrm.grad is None
    assert sp.grad is None
    # Both 2.5D slab readers & fusion head MUST receive finite gradients
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in dec.fine_reader.parameters())
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in dec.macro_reader.parameters())
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in dec.fuse_proj.parameters())


def test_scroll_jepa_tangent_slab_zero_init_warmstart_equivalence() -> None:
    """Zero-init residual logit head guarantees identical step-0 predictions when warm-starting."""
    torch.manual_seed(2)
    cfg = ScrollJEPAConfig(
        patch_size=4,
        embed_dim=48,
        depth=2,
        num_heads=4,
        window_size=4,
        pred_dim=32,
        pred_depth=2,
        pred_heads=4,
        global_layers=(1,),
        global_grid=4,
        grad_checkpoint=False,
    )
    base = ScrollJEPADualStream3D(cfg, unfreeze_blocks=0, enable_tangent_slab_decoder=False).eval()
    upgraded = ScrollJEPADualStream3D(cfg, unfreeze_blocks=0, enable_tangent_slab_decoder=True).eval()
    incompat = upgraded.load_state_dict(base.state_dict(), strict=False)
    assert len(incompat.unexpected_keys) == 0
    assert any("tangent_slab_decoder" in k for k in incompat.missing_keys)

    x = torch.randn(1, 1, 32, 32, 32)
    with torch.no_grad():
        o_base = base(x)
        o_up = upgraded(x)
    assert (o_base.ink_logits - o_up.ink_logits).abs().max().item() < 1e-6

    # Verify gradients flow cleanly into tangent_slab_decoder during training
    upgraded.train()
    out = upgraded(x)
    out.ink_logits.mean().backward()
    assert upgraded.tangent_slab_logit_head is not None
    assert upgraded.tangent_slab_logit_head[-1].weight.grad is not None
    assert upgraded.tangent_slab_logit_head[-1].weight.grad.abs().sum().item() > 0.0


def test_structure_tensor_tangent_frame_sign_invariant_and_orthonormal() -> None:
    """Structure-tensor tangent frame eliminates 180-deg ridge sign-flip chatter."""
    torch.manual_seed(7)
    n = torch.tensor([[0.0, 1.0, 0.0], [0.1, 0.99, 0.05], [0.99, 0.1, 0.05], [0.0, 0.0, 1.0]])
    n = torch.nn.functional.normalize(n, dim=-1)

    # Opposite-sign CT gradients g and -g across a papyrus fiber ridge
    g = torch.tensor([[0.4, 0.0, 0.9], [0.8, 0.0, -0.3], [0.0, 0.7, 0.5], [0.6, 0.5, 0.0]])
    g_neg = -g

    def _to_j6(gv: torch.Tensor) -> torch.Tensor:
        gz, gy, gx = gv[:, 0], gv[:, 1], gv[:, 2]
        return torch.stack([gz * gz, gy * gy, gx * gx, gz * gy, gz * gx, gy * gx], dim=-1)

    t1_pos, t2_pos = build_structure_tensor_tangent_frame(n, _to_j6(g))
    t1_neg, t2_neg = build_structure_tensor_tangent_frame(n, _to_j6(g_neg))

    # Strictly identical frame under g -> -g (zero 180-deg sign-flip chatter!)
    assert torch.allclose(t1_pos, t1_neg, atol=1e-6)
    assert torch.allclose(t2_pos, t2_neg, atol=1e-6)
    assert torch.allclose(t1_pos.norm(dim=-1), torch.ones(4), atol=1e-5)
    assert torch.allclose(t2_pos.norm(dim=-1), torch.ones(4), atol=1e-5)
    assert (t1_pos * n).sum(dim=-1).abs().max().item() < 1e-5
    assert (t2_pos * n).sum(dim=-1).abs().max().item() < 1e-5
    assert (t1_pos * t2_pos).sum(dim=-1).abs().max().item() < 1e-5

    # Forward + backward with use_structure_tensor_frame=True stays finite and keeps geometry detached
    dec = TangentFrameSlabDecoder3D(
        out_channels=16, top_k_frac=0.25, chunk_size=128, use_structure_tensor_frame=True
    )
    ct = torch.randn(1, 1, 24, 24, 24)
    sdf = torch.randn(1, 1, 24, 24, 24, requires_grad=True)
    nrm = torch.nn.functional.normalize(torch.randn(1, 3, 24, 24, 24), dim=1).detach().requires_grad_(True)
    sp = torch.rand(1, 1, 24, 24, 24, requires_grad=True)
    feat = dec(ct, sdf, nrm, sp)
    assert feat.shape == (1, 16, 24, 24, 24) and torch.isfinite(feat).all()
    feat.pow(2).mean().backward()
    assert sdf.grad is None and nrm.grad is None and sp.grad is None

