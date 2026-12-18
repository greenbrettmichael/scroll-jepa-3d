"""Compliant per-volume papyrus-masked z-scoring statistics.

Computes and caches tissue-masked (mean, std) strictly inside the compliant
lower-2/3 z-range of each OME-Zarr volume, avoiding per-crop quantile distortion
(bright inclusions, high uint8 air baselines, placeholder S3 metadata windows).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from ink3d.compliance.guard import ComplianceGuard
from ink3d.data.zarr_io import CompliantZarrVolume


@dataclass(frozen=True)
class VolumeTissueStats:
    scroll: str
    volume_id: str
    level: int
    otsu_thresh: int
    tissue_mean: float
    tissue_std: float
    nz_p10: float
    nz_p50: float
    nz_p90: float
    nz_p995: float
    n_probes: int
    n_tissue_voxels: int

    def to_dict(self) -> dict:
        return asdict(self)


def compute_otsu_tissue_stats(arr: np.ndarray) -> tuple[int, float, float, float, float, float, float, int]:
    """Compute Otsu air/papyrus threshold and clipped [otsu, p99.5] tissue (mean, std)."""
    flat = arr.ravel()
    nz = flat[flat > 0]
    if nz.size < 256:
        return 64, 110.0, 22.0, 40.0, 90.0, 140.0, 180.0, int(nz.size)
    hist, _ = np.histogram(nz, bins=255, range=(1, 256))
    p = hist.astype(np.float64) / max(float(hist.sum()), 1.0)
    bins = np.arange(1, 256, dtype=np.float64)
    w0 = np.cumsum(p)
    mu = np.cumsum(p * bins)
    mu_t = mu[-1]
    var_b = (mu_t * w0 - mu) ** 2 / np.maximum(w0 * (1.0 - w0), 1e-12)
    otsu = int(np.argmax(var_b)) + 1

    p10, p50, p90, p995 = [float(x) for x in np.percentile(nz, [10.0, 50.0, 90.0, 99.5])]
    tissue = nz[(nz >= otsu) & (nz <= p995)].astype(np.float64)
    if tissue.size < 128:
        tissue = nz.astype(np.float64)
    mean = float(tissue.mean())
    std = max(float(tissue.std()), 5.0)
    return otsu, mean, std, p10, p50, p90, p995, int(tissue.size)


def normalize_ct_with_volume_stats(
    ct: torch.Tensor,
    vol_mean: float,
    vol_std: float,
    *,
    clip: float = 5.0,
) -> torch.Tensor:
    """Normalize CT tensor `(..., D, H, W)` using per-volume papyrus-masked (mean, std)."""
    return ((ct.float() - float(vol_mean)) / max(float(vol_std), 1e-3)).clamp(-clip, clip)


def get_or_compute_volume_stats(
    zarr_url: str,
    *,
    scroll: str,
    volume_id: str,
    level: int = 0,
    guard: ComplianceGuard | None = None,
    cache_dir: Path = Path("data_cache/zarr_http"),
    stats_file: Path = Path("data_cache/volume_stats.json"),
    n_probes: int = 16,
    probe_size: int = 64,
) -> VolumeTissueStats:
    """Return cached compliant per-volume tissue stats or sample them from S3 OME-Zarr."""
    key = f"{scroll}:{volume_id}:L{level}"
    db: dict[str, dict] = {}
    if stats_file.exists():
        try:
            db = json.loads(stats_file.read_text(encoding="utf-8"))
        except Exception:
            db = {}
    if key in db:
        return VolumeTissueStats(**db[key])

    g = guard or ComplianceGuard()
    vol = CompliantZarrVolume(
        zarr_url, scroll=scroll, volume_id=volume_id, guard=g, level=level, cache_dir=cache_dir
    )
    Z, Y, X = vol.info.shape_zyx

    # Strictly stay inside compliant lower half of Z (well below GP top-1/3 + 256-vox margin)
    z_lo = max(0, int(Z * 0.15))
    z_hi = max(z_lo + probe_size, int(Z * 0.52) - probe_size)
    gp_info = g.get_gp_volume_info(scroll)
    if gp_info is not None:
        safe_max = int(gp_info["safe_train_z_range"][1]) >> level
        z_hi = min(z_hi, max(z_lo + 1, safe_max - probe_size - 8))

    # Deterministic 3D stratified probe grid across lower compliant Z and interior Y/X;
    # keep probes with actual non-zero scroll voxels (> 5% nonzero) to handle off-center scrolls.
    rng = np.random.default_rng(abs(hash(key)) % (2**32))
    samples: list[np.ndarray] = []
    # First try stratified interior grid, then widen if scroll is off-center
    candidates: list[tuple[int, int, int]] = []
    for zf in [0.22, 0.34, 0.45]:
        for yf in [0.25, 0.42, 0.58, 0.75]:
            for xf in [0.25, 0.42, 0.58, 0.75]:
                zc = int(np.clip(Z * zf, z_lo, max(z_lo, z_hi)))
                yc = int(np.clip(Y * yf, 0, max(0, Y - probe_size)))
                xc = int(np.clip(X * xf, 0, max(0, X - probe_size)))
                candidates.append((zc, yc, xc))
    rng.shuffle(candidates)

    for zc, yc, xc in candidates:
        if len(samples) >= n_probes:
            break
        try:
            crop = vol.read_crop(
                (zc, min(Z, zc + probe_size)),
                (yc, min(Y, yc + probe_size)),
                (xc, min(X, xc + probe_size)),
                mode="eval_inspect",
                record_manifest=False,
            )
        except ValueError:
            continue
        if float((crop > 0).mean()) >= 0.05:
            samples.append(crop.ravel())

    arr = np.concatenate(samples) if samples else np.zeros((1024,), dtype=np.uint8)
    otsu, mean, std, p10, p50, p90, p995, n_tis = compute_otsu_tissue_stats(arr)
    st = VolumeTissueStats(
        scroll=scroll,
        volume_id=volume_id,
        level=level,
        otsu_thresh=otsu,
        tissue_mean=round(mean, 3),
        tissue_std=round(std, 3),
        nz_p10=round(p10, 2),
        nz_p50=round(p50, 2),
        nz_p90=round(p90, 2),
        nz_p995=round(p995, 2),
        n_probes=len(samples),
        n_tissue_voxels=n_tis,
    )

    stats_file.parent.mkdir(parents=True, exist_ok=True)
    db[key] = st.to_dict()
    stats_file.write_text(json.dumps(db, indent=2, sort_keys=True), encoding="utf-8")
    return st
