"""Unit tests for Scroll-JEPA-3D (ps4 3D-RoPE ViT-JEPA), leak-free residual, and blank-FP loss."""
from __future__ import annotations

import torch

from scroll_jepa3d.losses import LossWeights, MultiTaskInkLoss
from scroll_jepa3d.backbone import (
    ScrollJEPAConfig,
    ScrollJEPAModel,
    make_checkerboard_mask_3d,
)
from scroll_jepa3d.dualstream import ScrollJEPADualStream3D


def _tiny_cfg() -> ScrollJEPAConfig:
    return ScrollJEPAConfig(
        patch_size=4,
        embed_dim=48,
        depth=4,
        num_heads=4,
        window_size=4,
        pred_dim=32,
        pred_depth=2,
        pred_heads=4,
        global_layers=(1, 3),
        global_grid=4,
        grad_checkpoint=False,
    )


def test_jepa_pretrain_forward_and_ema_update() -> None:
    torch.manual_seed(0)
    m = ScrollJEPAModel(_tiny_cfg())
    x = torch.randn(2, 1, 32, 32, 32)
    loss, logs = m.forward_pretrain(x, checkerboard_prob=0.5, sigreg_weight=0.2)
    assert torch.isfinite(loss)
    assert logs["active_dim_frac"] > 0.5
    loss.backward()
    # Target encoder must stay frozen
    assert all(p.grad is None for p in m.target_encoder.parameters())
    assert any(p.grad is not None for p in m.context_encoder.parameters())
    assert any(p.grad is not None for p in m.predictor.parameters())
    m.update_target_ema(0.99)


def test_jepa_checkerboard_residual_is_strictly_leak_free() -> None:
    """Perturbing raw CT inside parity-0 blocks MUST NOT alter the predictor's parity-0 prediction!"""
    torch.manual_seed(1)
    m = ScrollJEPAModel(_tiny_cfg())
    m.eval()
    x1 = torch.randn(1, 1, 32, 32, 32)
    x2 = x1.clone()
    # Build parity-0 token mask (2x2x2 tokens = 8x8x8 voxels) and perturb x2 ONLY on parity-0 voxels
    m0 = make_checkerboard_mask_3d(1, 8, 8, 8, block_tokens=2, parity=0, device=x1.device)
    vox_m0 = m0.repeat_interleave(4, dim=1).repeat_interleave(4, dim=2).repeat_interleave(4, dim=3)
    x2[:, 0][vox_m0] = x2[:, 0][vox_m0] + 7.5

    with torch.no_grad():
        t1 = m.target_encoder.patchify(x1)
        t2 = m.target_encoder.patchify(x2)
        p1 = m.predictor(m.target_encoder.encode_tokens(t1, mask_bool=m0), m0)
        p2 = m.predictor(m.target_encoder.encode_tokens(t2, mask_bool=m0), m0)
        max_diff = float((p1[m0] - p2[m0]).abs().max().item())
    assert max_diff < 1e-5, f"Leakage detected into masked checkerboard predictions: max_diff={max_diff}"

    z_act, z_res, mag = m.compute_leak_free_residual(x1, block_tokens=2)
    assert z_act.shape == (1, 48, 8, 8, 8)
    assert z_res.shape == (1, 48, 8, 8, 8)
    assert mag.shape == (1, 1, 8, 8, 8)


def test_scroll_jepa_dualstream_forward_and_blank_topk_loss() -> None:
    torch.manual_seed(2)
    model = ScrollJEPADualStream3D(
        _tiny_cfg(),
        unfreeze_blocks=1,
        enable_jepa_residual=True,
        enable_factored_sheet_gate=True,
    )
    x = torch.randn(1, 1, 32, 32, 32)
    out = model(x)
    assert out.ink_logits.shape == (1, 1, 32, 32, 32)
    assert out.recto_sdf is not None and out.recto_sdf.shape == (1, 1, 32, 32, 32)
    assert out.recto_normal is not None and out.recto_normal.shape == (1, 3, 32, 32, 32)
    assert out.sheet_prob is not None and out.sheet_prob.shape == (1, 1, 32, 32, 32)

    # All-blank cube (zero positive ink voxels!) MUST produce non-zero blank_topk loss & gradient
    loss_fn = MultiTaskInkLoss(LossWeights(blank_topk_weight=0.5))
    ink_target = torch.full((1, 32, 32, 32), -1, dtype=torch.int8)
    ink_target[:, 14:18, 4:28, 4:28] = 0
    bleed = torch.zeros((1, 32, 32, 32), dtype=torch.uint8)
    sdf = torch.zeros((1, 32, 32, 32), dtype=torch.float32)
    nrm = torch.zeros((1, 3, 32, 32, 32), dtype=torch.float32)
    nrm[:, 0] = 1.0
    sm = (ink_target == 0).to(torch.uint8)

    loss, logs = loss_fn(
        out,
        ink_target=ink_target,
        bleed_zone_mask=bleed,
        recto_sdf=sdf,
        recto_normal=nrm,
        sheet_mask=sm,
        ct_norm=x,
    )
    assert torch.isfinite(loss)
    assert logs["loss_dice"] == 0.0
    assert logs["loss_blank_topk"] > 0.1
    loss.backward()
    assert len(model.backbone_parameters()) > 0
    assert len(model.head_parameters()) > 0
    assert any(p.grad is not None for p in model.backbone_parameters())
    assert any(p.grad is not None for p in model.head_parameters())


def test_epps_pulley_sigreg_gaussian_vs_collapsed_and_bimodal() -> None:
    from scroll_jepa3d.backbone import epps_pulley_sigreg_loss

    torch.manual_seed(42)
    z_gauss = torch.randn(2048, 64)
    z_collapse = torch.zeros(2048, 64)
    z_bimodal = torch.where(torch.randn(2048, 64) > 0, 1.0, -1.0)  # zero mean, unit var, non-Gaussian!

    l_g, d0, st_g = epps_pulley_sigreg_loss(z_gauss, num_slices=128)
    l_c, d0_c, _ = epps_pulley_sigreg_loss(z_collapse, num_slices=128)
    l_b, _, _ = epps_pulley_sigreg_loss(z_bimodal, num_slices=128)

    assert abs(d0 - d0_c) < 1e-6 and 0.35 < d0 < 0.50
    assert abs(float(l_c.item()) - d0) < 1e-4, f"Zero input must match analytic D(0): {l_c} vs {d0}"
    assert float(l_g.item()) < 0.015, f"True N(0,I) should have tiny EP-SIGReg, got {l_g}"
    assert float(l_c.item()) > 25.0 * float(l_g.item())
    assert float(l_b.item()) > float(l_g.item())  # Sensitive to higher moments beyond variance
    assert st_g["active_dim_frac"] > 0.95


def test_sadl_activates_on_bn_collapse_and_stays_zero_when_healthy() -> None:
    from scroll_jepa3d.backbone import epps_pulley_sigreg_loss, sadl_supply_demand_loss

    torch.manual_seed(7)
    # 1. Collapsed pre-norm H (huge shared mean + tiny noise) passed through BatchNorm -> Z looks healthy!
    shared = torch.ones(512, 48) * 10.0
    H_bad = (shared + 0.05 * torch.randn(512, 48)).requires_grad_(True)
    Z_bn = (H_bad - H_bad.mean(dim=0, keepdim=True)) / (H_bad.std(dim=0, keepdim=True) + 1e-5)
    d_val, d0, _ = epps_pulley_sigreg_loss(Z_bn, num_slices=64)
    loss_sadl_bad, st_bad = sadl_supply_demand_loss(H_bad, Z_bn, demand_reg_val=d_val, demand_reg_zero=d0)
    assert float(loss_sadl_bad.item()) > 1.0, f"SADL must trigger strongly on BN-masked collapse, got {st_bad}"
    loss_sadl_bad.backward()
    assert H_bad.grad is not None and float(H_bad.grad.norm().item()) > 0.0

    # 2. Healthy full-rank zero-mean H == Z -> k >= q -> SADL stays near zero
    H_good = torch.randn(512, 48, requires_grad=True)
    d_val2, d0_2, _ = epps_pulley_sigreg_loss(H_good, num_slices=64)
    loss_sadl_good, st_good = sadl_supply_demand_loss(H_good, H_good, demand_reg_val=d_val2, demand_reg_zero=d0_2)
    assert float(loss_sadl_good.item()) < 0.05, f"Healthy encoder should have tiny SADL, got {st_good}"
    assert st_good["erank_H"] > 30.0


def test_octant_sparse_drop_exact_window_counts_and_zero_leakage() -> None:
    from scroll_jepa3d.backbone import sample_octant_sparse_mask_3d

    torch.manual_seed(3)
    cfg = ScrollJEPAConfig(
        patch_size=4,
        embed_dim=48,
        depth=4,
        num_heads=4,
        window_size=4,
        pred_dim=32,
        pred_depth=2,
        pred_heads=4,
        global_layers=(1, 3),
        global_grid=4,
        v2_hierarchy=True,
        macro_dim=48,
        macro_depth=2,
        macro_heads=4,
        use_ema=False,
        use_epps_pulley_sigreg=True,
        use_sadl=True,
        sadl_weight=0.25,
        use_sparse_window_drop=True,
        sparse_keep_subblocks=2,
        manifold_geom_weight=0.15,
        enable_discontinuity_gate=True,
    )
    m = ScrollJEPAModel(cfg)
    # 64^3 CT -> 16^3 tokens (divisible by window_size=4 and octant=2)
    mask, is_cb = sample_octant_sparse_mask_3d(1, 16, 16, 16, window_size=4, keep_subblocks=2, checkerboard_prob=0.0, device=torch.device("cpu"))
    assert not is_cb
    vis = ~mask
    # Check BOTH unshifted and shifted (shift=2) 4x4x4 windows have EXACT same visible count K = 16!
    for sh in (0, 2):
        vw = torch.roll(vis, shifts=(-sh, -sh, -sh), dims=(1, 2, 3)) if sh else vis
        cnts = vw.reshape(1, 4, 4, 4, 4, 4, 4).permute(0, 1, 3, 5, 2, 4, 6).reshape(-1, 64).sum(dim=1)
        assert bool((cnts == 16).all().item()), f"Expected uniform K=16 visible tokens per window (shift={sh}), got {cnts.unique()}"

    # Zero leakage check in sparse mode: perturbing masked CT voxels MUST NOT change visible outputs
    m.eval()
    x1 = torch.randn(1, 1, 32, 32, 32)
    x2 = x1.clone()
    m_small, _ = sample_octant_sparse_mask_3d(1, 8, 8, 8, window_size=4, keep_subblocks=2, checkerboard_prob=0.0, device=torch.device("cpu"))
    vox_m = m_small.repeat_interleave(4, dim=1).repeat_interleave(4, dim=2).repeat_interleave(4, dim=3)
    x2[:, 0][vox_m] = x2[:, 0][vox_m] + 9.0
    with torch.no_grad():
        z1 = m.context_encoder(x1, mask_bool=m_small, sparse_drop=True)
        z2 = m.context_encoder(x2, mask_bool=m_small, sparse_drop=True)
        assert float((z1[~m_small] - z2[~m_small]).abs().max().item()) < 1e-5
        assert float(z1[m_small].abs().max().item()) == 0.0


def test_scroll_jepa_v2_full_pretrain_and_dualstream_forward_backward() -> None:
    torch.manual_seed(9)
    cfg = ScrollJEPAConfig(
        patch_size=4,
        embed_dim=48,
        depth=4,
        num_heads=4,
        window_size=4,
        pred_dim=32,
        pred_depth=2,
        pred_heads=4,
        global_layers=(1, 3),
        global_grid=4,
        v2_hierarchy=True,
        macro_dim=48,
        macro_depth=2,
        macro_heads=4,
        use_ema=False,
        use_epps_pulley_sigreg=True,
        use_sadl=True,
        sadl_weight=0.25,
        use_sparse_window_drop=True,
        sparse_keep_subblocks=2,
        manifold_geom_weight=0.15,
        enable_discontinuity_gate=True,
    )
    m = ScrollJEPAModel(cfg)
    assert m.target_encoder is None  # no-EMA single-encoder mode
    # Layered synthetic CT with clear parallel papyrus sheets so manifold geometry activates!
    zz = torch.linspace(0, 6.0 * 3.14159, 32).view(1, 1, 32, 1, 1).expand(2, 1, 32, 32, 32)
    x = torch.sin(zz) + 0.1 * torch.randn(2, 1, 32, 32, 32)

    loss, logs = m.forward_pretrain(x, checkerboard_prob=0.0, sigreg_weight=1.0)
    assert torch.isfinite(loss)
    assert "loss_ep_sigreg" in logs and "erank_H" in logs and "loss_l2_macro" in logs and "geom_sep" in logs
    loss.backward()
    assert any(p.grad is not None for p in m.context_encoder.parameters())
    assert any(p.grad is not None for p in m.macro_encoder.parameters())  # type: ignore[union-attr]

    # Downstream ScrollJEPADualStream3D with H-JEPA Level-2 + Counterfactual Discontinuity Gate
    ds = ScrollJEPADualStream3D(cfg, unfreeze_blocks=1, enable_jepa_residual=True, enable_tangent_slab_decoder=True)
    out = ds(x[:1])
    assert out.ink_logits.shape == (1, 1, 32, 32, 32)
    assert torch.isfinite(out.ink_logits).all()
    out.ink_logits.mean().backward()
    assert ds.disc_gate_conv is not None and ds.disc_gate_conv.weight.grad is not None

