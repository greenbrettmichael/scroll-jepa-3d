# `scroll-jepa-3d`: Fast Single-Encoder 3D Volumetric SSL for Herculaneum CT

MIT-licensed **Proof of Concept (POC)** for fast 3D self-supervised representation learning on rolled papyrus CT volumes — eliminating DINO's multi-crop & EMA teacher overhead while preventing representation rank collapse.

- **Pretrained & Downstream POC Weights (MIT):** [`brettmichaelgreen/scroll-jepa-3d-v2`](https://huggingface.co/brettmichaelgreen/scroll-jepa-3d-v2)
- **3D Ink Detection Prize Submission (Separate Peeling Pipeline):** [`greenbrettmichael/vesuvius-3d-ink`](https://github.com/greenbrettmichael/vesuvius-3d-ink)

![3D DINO / DinoVol vs Scroll-JEPA-3D Solo Head-to-Head](figures/dinovol_vs_scroll_jepa_solo.png)

> **Honest Scope:** We pivoted to in-crop sheet peeling for our 3D Ink Detection Prize submission and did **not** spend the compute (`~$150+`) to scale `Scroll-JEPA-3D` up to `DinoVol`'s full `65M–300M / 640k`-step regime. Everything here is shared cleanly so anyone training fresh 3D CT foundation backbones (e.g., on new `vctomo` or `2.4 µm` reconstructions) can reuse the speed and anti-collapse techniques or test ensembling our POC weights directly.

---

## 4 Key Optimizations (Zero EMA Teacher, Zero Multi-Crop Overhead)

1. **Octant-Stratified 75% Sparse 3D Window Dropping (`src/scroll_jepa3d/backbone.py`):** Drops 75% of 3D sub-blocks inside both unshifted and `shift=4` `8³` attention windows with an **exact** `K` visible token budget per window (`0` padding, `0` window leakage, 100% shared weights with dense inference) — driving **`5.4×` higher wall-clock throughput** than dense 2-view 3D EMA-DINOv2 on identical hardware.
2. **Epps–Pulley `SIGReg` (`--no-ema` Single Encoder):** Cramér–Wold + characteristic-function isotropic Gaussian regularizer replaces DINO's EMA teacher / stop-gradient / centering heuristics with a single forward pass (`EP-SIGReg = 0.008`, `100%` active dims).
3. **Exact SPD Cholesky `SADL` Supply–Demand Regularizer:** Prevents silent pre-norm encoder rank collapse via $\log\det(A_Z + \gamma \Sigma_{HZ}^\top A_H^{-1} \Sigma_{HZ}) - \log\det(A_Z)$ (`torch.linalg.solve` + `slogdet`, zero `NaN`s, held-out `erank(H) = 77.5` vs `7.1` for 3D EMA-DINOv2 at matched 18.6 min).
4. **2-Level Hierarchical `H-JEPA` + Unsupervised 3D Sheet-Manifold Geometry:** Predicts fine `ps4` (`35 µm`) + coarse `ps16` (`140 µm`) macro blocks alongside a structure-tensor tangent-vs-normal separation loss — cutting frozen-encoder 3D papyrus sheet normal error by **`-40%` (`21.3° → 13.0°`)** in just 18.6 minutes of unlabeled SSL.

---

## Benchmarks

### 1. Controlled 18.6-Min SSL Race *(Exact Same `6.47M` Encoder, `128³` 14-Scroll Pool, RTX 4080, `eff_bs=8`)*
Reproducible via [`scripts/benchmark_dino3d_vs_jepa3d.py`](scripts/benchmark_dino3d_vs_jepa3d.py) (zero ensembling; identical frozen 2-layer 3D probe on 48 held-out validation cubes):

| Model (Solo Frozen Encoder) | SSL Budget | Opt Steps (Cubes Seen) | Val Rank `erank(H)` | Frozen 3D Sheet Normal `Q \|cos\|` | Mean Normal Error (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Random Init` *(untrained)* | `0 min` | `0` | `5.2` | `0.9063` | `21.3°` |
| `3D EMA-DINOv2 / iBOT` *(Student / Teacher)* | `18.6 min` | `139` (`1,112`) | `7.1` / `5.7` | `0.9024` / `0.8985` | `21.5°` / `22.2°` |
| **`Scroll-JEPA-3D Small`** *(75% sparse, no EMA)* | **`18.6 min`** | **`750` (`6,000` = `5.4×`)** | **`77.5` (`10.9×`)** | **`0.9641`** | **`13.0°` (`-40%` err!)** |
| **`Scroll-JEPA-3D Base`** *(`21.6M` enc, `192³`)* | `~5 hr` (1× H200) | `7,344` | `54.7` | `0.9530` | `15.3°` (`signed_cos 0.289`) |

### 2. Solo Unseen-Scroll Ink Benchmark vs. Official `65.4M` `640k`-Step `DinoVol_ps192` *(Zero Ensembling)*

Even at small POC scale (0% `DinoVol` weights), `Scroll-JEPA-3D` **beats `65.4M` `640k`-step `DinoVol_ps192` solo on unseen `8.64 µm` `PHerc0009B`** and lands within `2.9` ROC on `PHerc0814` after just **18.6 minutes** of single-GPU SSL:

| Model (Solo — No Ensemble) | Params | SSL Compute | `PHerc0009B` (`8.64 µm`, unseen) PR / ROC | `PHerc0814` (`9.36 µm`, unseen) PR / ROC | `PHerc0800_blank` (`>0.50`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `DinoVol_ps192` *(official `640k` steps)* | `65.4M` | 4× H100 (~2 wks) | `0.583 / 0.704` | **`0.484 / 0.752`** | — |
| **`Scroll-JEPA-3D Small`** (`128³`) | **`10.96M`** | **18.6 min (1 GPU)** | **`0.588 / 0.728`** | `0.446 / 0.723` | `1.1%` |
| **`Scroll-JEPA-3D Base`** (`128³`) | **`29.84M`** | **~5h (1× H200)** | **`0.588 / 0.730`** | — | **`0.0%`** |
| **`Scroll-JEPA-3D Base`** (`192³`) | **`29.84M`** | **~5h (1× H200)** | `0.582 / 0.723` | `0.375 / 0.650` | **`0.2%`** |

*(Honest note: full 2-week `DinoVol_ps8` remains stronger solo on `9.36 µm` `PHerc0814` (`0.980` ROC) and `PHerc1447` (`0.71` vs `0.62` ROC), and `Scroll-JEPA-3D Base` dipped on `9.36 µm` `PHerc0814` because its `192³` SSL cubes were skewed toward `8.64 µm` GP volumes. When ensembled with `DinoVol`, `Scroll-JEPA-3D` adds **`+1.2 to +4.2` ROC** across unseen scrolls: `60% DinoVol_ps192 + 40% Scroll-JEPA` lifts `PHerc0009B` `0.692 → 0.734` and `PHerc0814` `0.754 → 0.766`.)*

---

## Quickstart: Load Pretrained / Downstream Weights from HuggingFace

```bash
pip install -e .
```

```python
import torch
from scroll_jepa3d import load_ssl_backbone_from_hub, load_dualstream_from_hub

# 1. Load pretrained 29.1M 3D SSL backbone (0% DinoVol weights)
ssl_model, _ = load_ssl_backbone_from_hub("ssl_base_ps4_v2_jepa_best.pt", device="cuda")

# 2. Load 29.8M 192^3 downstream ink + normal model (ready for solo eval or ensembling)
ink_model, _ = load_dualstream_from_hub("base_ps4_v2_192_tangentslab.pt", device="cuda")

with torch.no_grad():
    ct_cube = torch.randn(1, 1, 128, 128, 128, device="cuda")
    out = ink_model(ct_cube)
    # out.ink_logits, out.recto_normal, out.recto_sdf
```

---

## Pretraining Command & Scaling to 4× H100

```bash
python scripts/pretrain.py \
  --data-dir /path/to/192_cubes \
  --out-dir runs/SSL_ScrollJEPA3D_BasePS4 \
  --v2 \
  --embed-dim 384 --depth 12 --num-heads 12 \
  --sparse-keep-subblocks 2 \
  --sadl-weight 0.25 --manifold-geom-weight 0.15 \
  --no-use-ema \
  --epochs 55 --batch-size 4 --grad-accum 2
```

With 75% sparse windows + single-encoder `SIGReg` (`5.4×` faster wall-clock throughput than dense 2-view 3D EMA-DINOv2), scaling to `~65M` params (`--embed-dim 512 --depth 16`) across balanced `8.64 + 9.36 µm` volumes projects to **~6–10 hours on 4× H100**.

## Running Unit Tests

```bash
pip install -e ".[dev]"
pytest
```

## License

MIT ([`LICENSE`](LICENSE)).
