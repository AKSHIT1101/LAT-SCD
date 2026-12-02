# LAT-SCD: Latent-Agreement Transitions for Semantic Change Detection

LAT-SCD is a semantic change detection (SCD) model for bi-temporal aerial images, evaluated on the **SECOND** dataset. It extends **PerASCD** (the current state of the art on SECOND) with two ideas:

1. **LATH: Latent-Agreement Transition Head.** The three independent output heads (land cover at T1, land cover at T2, binary change) are replaced by **one 31-way softmax per pixel**: "unchanged" or one of the 30 ordered transitions a → b. The "unchanged" score marginalises a hidden land cover shared by both dates. So the three output maps can never contradict each other, and the baseline's pseudo-label threshold, margin and temperature are no longer needed.
2. **AGG: Agreement-Guided Gating.** The decoder's change-aware gate (CAGM) gets two explicit cues: **pseudo-change** (features differ, land cover agrees, e.g. a shadow) and **real change** (both differ). They're added with stop-gradient and zero-initialised weights, so training starts exactly from the original gate.

Deep Learning course project, Plaksha University.

---

## Task

| | Shape | Meaning |
|---|---|---|
| Input | X¹, X² ∈ ℝ^(3×512×512) | co-registered RGB images of the same area at two dates |
| Output | Ŝ¹, Ŝ² ∈ {0,…,6}^(512×512) | land cover at each date (0 = unchanged) |
| | Ĉ ∈ {0,1}^(512×512) | binary change map |

With 6 land-cover classes (water, ground, low vegetation, tree, building, playground), each pixel has **31 joint outcomes**: unchanged, or one of 6 × 6 − 6 = 30 transitions.

---

## Architecture

```
X¹ ─┐                         ┌─ x_A ─┐
    ├─ ResNet-50 (shared) ──► │  x_B  ├─► CG-Decoder (3 blocks, 1/32 → 1/4) ─► ℓ¹, ℓ², d, U·V ─► LATH ─► Ŝ¹, Ŝ², Ĉ
X² ─┘   F1..F4 per date        └─ x_C ─┘        CAGM gate + AGG cues                31-way softmax
```

| Stage | Output (per image) |
|---|---|
| ResNet-50, ImageNet weights, Siamese (shared weights) | F₁ 256×128², F₂ 512×64², F₃ 1024×32², F₄ 2048×16² |
| Seed streams: x_A, x_B = FC(F₄); x_C = FC(\|x_A − x_B\|) (FC = CBAM + 1×1 conv) | 3 × 128 × 16 × 16 |
| CG block 1 / 2 / 3 (skips F₃ / F₂ / F₁) | 3 × 128 × 32² → 64² → 128² |
| Heads: shared semantic head → ℓ¹, ℓ²; change head → d; 1×1 conv on x_C → U, V (rank R = 2) | 6, 6, 1, 24 channels at 128², upsampled ×4 |
| LATH | 31 × 512 × 512 |

**CG block.** This re-implements PerASCD's equations at decoder width d = 128.
- **Deep path:** DoubleConv on each stream, then upsample ×2.
- **Shallow path:** z_A, z_B = FC(skip feature); z_C = FC(\|z_A − z_B\|).
- **CAGM gate:**
  - W = (1 + σ(W_global)) ⊙ σ(W_local);
  - split into W_z and W_h;
  - z′_i = Conv(W_z ⊙ z_i + W_h ⊙ h′_i) for i ∈ {A, B, C}.

**LATH.**

```
J(a→b) = ℓ¹(a) + ℓ²(b) + Σ_r U_r(a)·V_r(b) + B(a,b) + d        (30 transitions)
J(∘)   = log Σ_c exp(ℓ¹(c) + ℓ²(c)) + b₀                         (unchanged)
P(o|x) = softmax_o J(o|x),   L = −w_y log P(y|x),  w = 2 on changed pixels
```

Decoding is an argmax over the 31 outcomes:
- ∘ gives Ŝ¹ = Ŝ² = 0, Ĉ = 0;
- a→b gives Ŝ¹ = a, Ŝ² = b, Ĉ = 1.

At an unchanged pixel, the gradient on ℓ²(c) is −r(c)(1 − P(∘)) + Σ_a P(a→c), where r(c) = softmax_c(ℓ¹ + ℓ²). The loss itself produces a soft pseudo-label, with no threshold. LATH adds about 3.1k parameters (U,V conv, the 6×6 prior B, and b₀).

**AGG** (in every CG block):
- A = Σ_c p^A(c)·p^B(c), from 1×1 conv "level heads" on the deep features.
- D = tanh(‖z_A − z_B‖₁ / its per-image mean).
- Π = A·D (pseudo-change) and Γ = (1 − A)·D (real change).
- The cues are computed under `no_grad` and enter the gate's local and global branches through zero-initialised convs. The level heads are deep-supervised with the LATH loss (weights 0.4 / 0.2 / 0.1, coarse → fine).

**Total loss:**
- LATH weighted cross-entropy;
- + 0.2 × binary change BCE on d;
- + level losses.

---

## Repository contents

| File | What it is |
|---|---|
| `latscd.py` | Everything in one module: SECOND loading (index or RGB labels), model (backbone, CG-Decoder, AGG, LATH, and a PerASCD-style baseline head), losses, metrics (OA, mIoU, SeK, F_scd, contradictory pixels), resumable training, testing with TTA, and a smoke test |
| `LAT-SCD_SECOND_Colab_v2.ipynb` | Colab notebook: downloads SECOND, writes `latscd.py`, trains with checkpoints on Google Drive, tests, calibrates the unchanged/changed decision on validation, visualises predictions, runs ablations and compares results |
| `LAT-SCD_SECOND_Colab.ipynb` | Earlier version of the notebook (no calibration cell) |

---

## Quick start (Google Colab)

1. Open `LAT-SCD_SECOND_Colab_v2.ipynb` in Colab with a GPU runtime (a T4 works).
2. Run the cells in order:
   1. **GPU and Drive.** Mounts Google Drive. Everything persistent goes to `MyDrive/LAT-SCD/` (`data/` and `runs/`).
   2. **Data.** Gets SECOND from the HuggingFace mirror `SathShen/PerASCD-datasets` (`SECONDbi.zip`). If that fails, it falls back to the original Google Drive release. The zip is cached on Drive after the first download.
   3. **Write `latscd.py`.**
   4. **Smoke test.** Random tensors through both heads, the losses, backward, TTA and metrics, in about a minute.
   5. **Train.** Resumes automatically from the last checkpoint after a disconnect.
   6. **Test.** Best-validation checkpoint on the test set with 4-flip test-time augmentation.
3. If you run out of GPU memory, set `batch=4, accum=2` in `CFG`.

### Local use

```bash
pip install torch torchvision numpy pillow
```

```python
import latscd
latscd.smoke_test()                                   # sanity check, no data needed

cfg = dict(run_name='F_latscd_full_s0', head='lat', agg=True, rank=2, prior='zero',
           epochs=50, batch=8, lr=1e-4, seed=0)
run_dir = latscd.train(cfg, data_root='/path/to/SECOND', out_root='runs')
metrics = latscd.test(run_dir, '/path/to/SECOND', tta=True, which='best.pt')
print(metrics)
```

`data_root` should contain the SECOND folders (`im1`, `im2`, `label1`, `label2` for train and test). The loader finds them automatically and accepts index or RGB labels.

### Main settings (`DEFAULT_CFG` in `latscd.py`)

| Key | Default | Meaning |
|---|---|---|
| `head` | `'lat'` | `'lat'` = LATH; `'perascd'` = 3 heads + SSCLoss baseline |
| `agg` | `True` | use the AGG cues in every CG block |
| `rank` | `2` | rank R of the U·V coupling (0 = off) |
| `prior` | `'zero'` | transition prior B: `'zero'`, `'freq'` (centred log-frequencies) or `'none'` |
| `epochs`, `batch`, `lr`, `wd` | 50, 8, 1e-4, 1e-2 | AdamW, 500 warm-up iterations, then polynomial decay (0.9) |
| `change_w` | 2.0 | cross-entropy weight on changed pixels |
| `aux_change_w` | 0.2 | weight of the binary change loss on d |
| `level_w` | (0.4, 0.2, 0.1) | deep-supervision weights, coarse → fine |
| `d` | 128 | decoder width |
| `val_frac` | 0.1 | share of training pairs held out for validation |

Other details: mixed precision, gradient clipping at 5, and a checkpoint every 20 minutes and every epoch. Augmentation applies the same flips and 90° rotations to both dates, plus separate brightness/contrast jitter per date.

---

## Data

**SECOND:**
- 4,662 pairs of 512 × 512 aerial images over Hangzhou, Chengdu and Shanghai, at 0.5–3 m per pixel;
- standard split: 2,968 train / 1,694 test;
- we hold out 10% of training (297 pairs) for validation, so the test set is used only once.

Labels: 0 = unchanged, 1–6 = land cover inside changed regions. About 80% of pixels are unchanged. Unchanged pixels are never given a land-cover label.

---

## Results (SECOND test set, 1,694 pairs)

| Model | Backbone | Params | SeK | F_scd | mIoU | OA | Contradictory px |
|---|---|---|---|---|---|---|---|
| PerASCD (paper) | PerA ViT-G/16 | 548M | 26.11 | 66.41 | 74.33 | 88.70 | not reported |
| PerASCD (paper, ResNet-50 row) | ResNet-50 | – | 24.63 | 64.81 | 73.63 | 87.77 | not reported |
| **LAT-SCD (ours, run F)** | ResNet-50 (ImageNet) | **31.5M** | **23.66** | **64.45** | **73.04** | **88.22** | **0.00%** |

How we got these:
- trained for 27 of 50 planned epochs on one T4 (about 316 s per epoch);
- best validation SeK 23.62 at epoch 23;
- tested once with 4-flip TTA.

**This is not a controlled comparison.** The paper numbers come from different code, optimiser (SGD vs AdamW), schedule and hardware. We ran a single seed.

---

## Ablations (planned)

Same code and seed for every run; repeat with seeds 1 and 2. On SECOND the top methods are within about 1 SeK point of each other, so only differences larger than the seed-to-seed spread count.

| Run | Config | Question |
|---|---|---|
| A | `head='perascd', agg=False` | baseline in our code |
| B | `head='lat', agg=False, rank=0, prior='none'` | does the agreement formulation alone help? |
| C | `head='lat', agg=False, rank=2, prior='zero'` | coupling + prior |
| C2 | `head='lat', agg=False, rank=2, prior='none'` | does the prior B matter? |
| C3 | `head='lat', agg=False, rank=2, prior='freq'` | frequency-initialised prior |
| E | `head='perascd', agg=True` | AGG without LATH |
| F | `head='lat', agg=True, rank=2, prior='zero'` | full LAT-SCD ✅ (results above) |

---

## Notes and limitations

- **Decoder:** the CG-Decoder is re-implemented from the PerASCD paper's equations. The paper doesn't state the channel width, CBAM ratio or kernel sizes, so those are our choices.
- **Baseline head:** the `'perascd'` head uses semantic cross-entropy, a change loss and SSCLoss, but leaves out SCanNet's pseudo-label loss to keep it simple.
- **Untuned settings:** the change weight (×2), auxiliary weight (0.2) and level weights (0.4/0.2/0.1) are starting values.
- **Backbone:** we use a ResNet-50 because the 548M PerA backbone doesn't train on a free T4.

---

## References

- **PerASCD:** foundation-model encoder and Cascaded Gated Decoder for semantic change detection, arXiv:2602.13780 (JSTARS 2026).
- **SECOND:** Yang et al., "Asymmetric Siamese Networks for Semantic Change Detection in Aerial Images", IEEE TGRS 2021.
- **SCanNet:** Ding et al., joint spatio-temporal modelling for semantic change detection (source of the base loss set).
- **MaskSCD:** reports output contradictions in multi-task SCD models.
- **CBAM:** Woo et al., ECCV 2018. **ResNet:** He et al., CVPR 2016.
