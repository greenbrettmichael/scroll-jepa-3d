# `scroll-jepa-3d`: Fast Single-Encoder 3D Volumetric SSL for Herculaneum CT

MIT-licensed **Proof of Concept (POC)** for fast 3D self-supervised representation learning on rolled papyrus CT volumes — eliminating DINO's multi-crop & EMA teacher overhead while preventing representation rank collapse.

- **Pretrained & Downstream POC Weights (MIT):** [`brettmichaelgreen/scroll-jepa-3d-v2`](https://huggingface.co/brettmichaelgreen/scroll-jepa-3d-v2)
- **3D Ink Detection Prize Submission (Separate Peeling Pipeline):** [`greenbrettmichael/vesuvius-3d-ink`](https://github.com/greenbrettmichael/vesuvius-3d-ink)

![Scroll-JEPA-3D v2 Architecture and POC Results](figures/scroll_jepa3d_v2_poc.png)

> **Honest Scope:** We pivoted to in-crop sheet peeling for our 3D Ink Detection Prize submission and did **not** spend the compute (`~$150+`) to scale `Scroll-JEPA-3D v2` up to `DinoVol`'s full `65M–300M / 640k`-step regime. Everything here is shared cleanly so anyone training fresh 3D CT foundation backbones (e.g., on new `vctomo` or `2.4 µm` reconstructions) can reuse the speed and anti-collapse techniques or test ensembling our POC weights directly.

---

## 4 Key Optimizations (Zero EMA Teacher, Zero Multi-Crop Overhead)

1. **Octant-Stratified 75% Sparse 3D Window Dropping (`src/scroll_jepa3d/backbone.py`):** Drops 75% of 3D sub-blocks inside both unshifted and `shift=4` `8³` attention windows with an **exact** `K` visible token budget per window (`0` padding, `0` window leakage, 100% shared weights with dense inference) → **`3.63×` faster SSL**.
2. **Epps–Pulley `SIGReg` (`--no-ema` Single Encoder):** Cramér–Wold + characteristic-function isotropic Gaussian regularizer replaces EMA teacher / stop-gradient / centering heuristics with a single forward pass (`15.1×` closer to $\mathcal{N}(0, I)$).
3. **Exact SPD Cholesky `SADL` Supply–Demand Regularizer:** Prevents silent pre-norm encoder rank collapse via $\log\det(A_Z + \gamma \Sigma_{HZ}^\top A_H^{-1} \Sigma_{HZ}) - \log\det(A_Z)$ (`torch.linalg.solve` + `slogdet`, zero `NaN`s, `erank(H) +83%`, `100%` active dims).
4. **2-Level Hierarchical `H-JEPA` + Unsupervised 3D Sheet-Manifold Geometry:** Predicts fine `ps4` (`35 µm`) + coarse `ps16` (`140 µm`) macro blocks alongside a structure-tensor tangent-vs-normal separation loss (`0.892` surface-normal cos and `0.0%` blank-scroll FP from scratch).

---

## Quickstart: Load Pretrained / Downstream Weights from HuggingFace

```bash
pip install -e .
```

```python
import torch
from scroll_jepa3d import load_ssl_backbone_from_hub, load_dualstream_from_hub

# 1. Load pretrained 29.8M 3D SSL backbone (0% DinoVol weights)
ssl_model, _ = load_ssl_backbone_from_hub("ssl_base_ps4_v2_jepa_best.pt", device="cuda")

# 2. Load 29.8M 192^3 downstream ink + normal model (ready for ensembling)
ink_model, _ = load_dualstream_from_hub("base_ps4_v2_192_tangentslab.pt", device="cuda")

with torch.no_grad():
    ct_cube = torch.randn(1, 1, 128, 128, 128, device="cuda")  # raw or normalized CT
    out = ink_model(ct_cube)
    # out.ink_logits, out.recto_normal, out.recto_sdf
```

---

## Benchmarks

### 1. Solo Head-to-Head vs. 3D EMA-DINOv2 & Official `65.4M` `DinoVol_ps192` *(Zero Ensembling)*

![3D DINO / DinoVol vs Scroll-JEPA-3D v2 Solo Head-to-Head](figures/dinovol_vs_scroll_jepa_solo.png)

#### Controlled 18.6-Min SSL Race *(Exact Same `6.47M` Encoder, Same `128³` 14-Scroll Pool, Same RTX 4080, `eff_bs=8`)*
Reproducible via [`scripts/benchmark_dino3d_vs_jepa3d.py`](scripts/benchmark_dino3d_vs_jepa3d.py):

| Model (Solo Frozen Encoder) | SSL Budget | Opt Steps (Cubes Seen) | Val Rank `erank(H)` | Frozen 3D Sheet Normal `Q \|cos\|` | Mean Normal Error (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Random Init` *(untrained)* | `0 min` | `0` | `5.2` | `0.9063` | `21.3°` |
| `3D EMA-DINOv2 / iBOT` *(Student / Teacher)* | `18.6 min` | `139` (`1,112`) | `7.1` / `5.7` | `0.9024` / `0.8985` | `21.5°` / `22.2°` |
| **`Scroll-JEPA-3D v2 Small`** *(75% sparse, no EMA)* | **`18.6 min`** | **`750` (`6,000` = `5.4×`)** | **`77.5` (`10.9×`)** | **`0.9641`** | **`13.0°` (`-40%` err!)** |
| **`Scroll-JEPA-3D v2 Base`** *(`21.6M` enc, `192³`)* | `~5 hr` (1× H200) | `7,344` | `54.7` | `0.9530` | `15.3°` (`signed_cos 0.289`) |

#### Solo Unseen-Scroll Ink Benchmark vs. Official `65.4M` `640k`-Step `DinoVol_ps192` *(Zero Ensembling)*

Even at small POC scale (zero `DinoVol` weights), `Scroll-JEPA-3D v2` **beats `65.4M` `640k`-step `DinoVol_ps192` solo on unseen `8.64 µm` `PHerc0009B`** and reaches within `2.9` ROC on `PHerc0814` after just **18.6 minutes** of single-GPU SSL:

| Model (Solo — No Ensemble) | Params | SSL Compute | `PHerc0009B` (`8.64 µm`, unseen) PR / ROC | `PHerc0814` (`9.36 µm`, unseen) PR / ROC | `PHerc0800_blank` (`>0.50`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `DinoVol_ps192` (official `640k` steps) | `65.4M` | 4× H100 (~2 wks) | `0.583 / 0.704` | **`0.484 / 0.752`** | — |
| **`Scroll-JEPA-3D v2 Small`** (`128³`) | **`10.96M`** | **18.7 min (1 GPU)** | **`0.588 / 0.728`** | `0.446 / 0.723` | `1.1%` |
| **`Scroll-JEPA-3D v2 Base`** (`128³`) | **`29.84M`** | **~5h (1× H200)** | **`0.588 / 0.730`** | — | **`0.0%`** |
| **`Scroll-JEPA-3D v2 Base`** (`192³`) | **`29.84M`** | **~5h (1× H200)** | `0.582 / 0.723` | `0.375 / 0.650` | **`0.2%`** |
| `Scroll-JEPA-3D v1 Base` (`192³`) | `44.7M` | 5.5h (1× A100) | **`0.610 / 0.758`** | `0.343 / 0.644` | **`0.0%`** |

*(Note: `DinoVol_ps8` remains stronger solo on `PHerc0814` (`0.980` ROC) and `PHerc1447` (`0.71` ROC). When ensembled with `DinoVol`, `Scroll-JEPA-3D` adds **`+1.2 to +4.2` ROC** across unseen scrolls: `60% DinoVol_ps192 + 40% JEPA v2` lifts `PHerc0009B` `0.692 → 0.734` and `PHerc0814` `0.754 → 0.766`; `50/50 DinoVol_ps8 + JEPA-192` reaches `0.669 PR / 0.793 ROC` on `PHerc0009B`.)*

### 2. Controlled `v1 → v2` SSL A/B *(Exact Matched 14-Scroll Pool & 750 Steps, 1 GPU)*

| Metric | `Scroll-JEPA-3D v1` | **`Scroll-JEPA-3D v2`** | Gain |
| :--- | :---: | :---: | :---: |
| **SSL Wall-Clock Time** | `67.8 min` | **`18.7 min`** | **`3.63×` faster** |
| **Pre-Norm Effective Rank `erank(H)`** | `38.0` | **`69.5`** | **`+83%`** |
| **Active Feature Variance `varH`** | `78.8%` | **`99.3%`** | **`+20.5 pts`** |
| **Gaussianity `EP-SIGReg(Z)` (↓)** | `0.1210` | **`0.0080`** | **`15.1×` cleaner** |
| **Sheet-Manifold `geom_sep`** | `+0.2313` | **`+0.3099`** | **`+34%`** |

---

## Pretraining Command & Scaling to 4× H100

```bash
python scripts/pretrain.py \
  --data-dir /path/to/192_cubes \
  --out-dir runs/SSL_ScrollJEPA3D_v2_BasePS4 \
  --arch-version v2 \
  --embed-dim 384 --depth 12 --num-heads 12 --patch-size 4 \
  --sparse-window-drop 0.75 \
  --sigreg-mode epps_pulley --sadl-weight 0.10 \
  --no-ema \
  --epochs 55 --batch-size 4 --bf16
```

With 75% sparse windows + single-encoder `SIGReg`, scaling to `~65M` params (`--embed-dim 512 --depth 16`) for `~50k` steps across balanced `8.64 + 9.36 µm` volumes projects to **~6–10 hours on 4× H100**.

## Running Unit Tests

```bash
pip install -e ".[dev]"
pytest
```

## License

MIT ([`LICENSE`](LICENSE)).
