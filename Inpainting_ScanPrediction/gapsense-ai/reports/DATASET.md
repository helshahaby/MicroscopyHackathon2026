# Dataset audit: Zenodo record 24306933

Inspected file by file (`experiments/prepare_data.py`, `src/gapsense/data/catalog.py`). Nothing below is assumed.

**Record.** "SICM images dataset", open-source SICM images, LBNI, IBI, EPFL. One archive, `Images.zip` (44.4 MB,
593 entries: 589 images, `Thumbs.db`, an unrelated `Untitled.ipynb`, never executed).

**Modality.** All 590 images are SICM (scanning ion-conductance microscopy) topography of cells. **No STEM image
and no other SPM modality is present.** SICM is a scanning-probe technique, so the SPM constraints in the
challenge (physically plausible topography, realistic texture) apply directly. STEM is covered with
clearly labelled synthetic lattices only.

| Group | Files | Stored as | Content |
|---|---|---|---|
| `YYYY-MM-DD_HH-MM-SS__NNNN*.gwy16bit.png` | 391 | 200×300 uint16 PNG | four live-cell **time-lapse sequences**; consecutive frames ≈8 min apart (305 gaps of 8 min, 65 of 17 min, …); gaps > 40 min split sequences |
| `NNN.gwy.tiff` | 80 | 200×300 uint16 TIFF | numbered series A (consecutive frames r≈0.96-0.99) |
| `NNN.gwy (2).tiff` | 46 | 200×300 uint16 TIFF | numbered series B, **different** from series A (e.g. `002` vs `002 (2)`: r = −0.09) |
| `NN.gwy.tiff` | 27 | 256×256 uint16 TIFF | numbered series |
| `2022-*.tiff/.tif` | 46 | 256×256×3 uint8 TIFF | 13 sessions; **R = G = B in all 46 files** (greyscale stored as RGB) → channel 0 used |

Values are Gwyddion exports normalised per image (uint16 0-65535 or uint8 0-255), so absolute heights in nm are
not recoverable. All metrics are computed on the stored (original) scale with the official `evaluate.py`;
PSNR/SSIM use the per-image ground-truth range.

**One exact duplicate**: `2022-04-22_15-40-51__0002r.tiff` = `2022-04-22_15-40-56__0003r.tiff` (same session,
same split, harmless).

## Leakage-safe split (by sequence/session)

| split | sequences | images |
|---|---|---|
| train | png_2020-06-09 (270), png_2020-06-16 (57), num200_a (80), rgb 2022-01-25 … 04-14 (26) | 433 |
| val | png_2020-06-05 (21), rgb_2022-04-19 (4) | 25 |
| test | png_2020-06-04 (43, unseen time-lapse), num200_b (46), num256 (27, unseen image size), rgb 2022-04-20 … 04-26 (16, unseen period) | 132 |

Cross-split near-duplicate check (`data/leakage_report.csv`; 48×48 down-sampled normalised correlation):
max train↔val 0.938, train↔test 0.861, val↔test 0.798. No pair above 0.95. Within a sequence, consecutive
frames reach r≈0.99, which is why splitting by frame or by patch would leak.

The test split was used only for final evaluation: training, model selection (best validation checkpoint),
loss/recipe choices and the uncertainty calibration scale all used train/val only.
