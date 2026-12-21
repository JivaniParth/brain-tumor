# Patient-Disjoint Splits & Preprocessing Pipeline Report

**Project:** Brain Tumor Detection, Classification and MRI Image Segmentation Using Hybrid Deep Learning  
**Dataset:** Cheng et al. Brain Tumor Dataset (`10.6084/m9.figshare.1512427.v8`, `3,064` slices / `233` patients)  
**Target Spatial Resolution:** `256 x 256` | **Random Seed:** `42` | **Normalization:** `per_slice_robust_then_train_zscore`

---

## 1. Summary of Deliverables

| Deliverable | File Path | Key Contents |
| :--- | :--- | :--- |
| **Reusable Pipeline Module** | `../scripts/preprocessing_pipeline.py` | HDF5 loader (`.T`), paired resize, robust scaling, train-only normalization fitter/saver, paired spatial affine transform, image-only intensity augmentation, PyTorch `BrainTumorMRIDataset` |
| **Split & Export Runner** | `../scripts/create_splits_and_preprocess.py` | Patient-disjoint stratified `70/15/15` splitter, train-only fitting, lossless `256x256` PNG exporter, visual verification grids |
| **Verification Suite** | `../scripts/verify_splits_and_pipeline.py` | Automated `pytest` checks for zero leakage, invariance, binary masks, exact transform geometry, reproducibility, and `DataLoader` shapes |
| **Split Manifests** | `../manifests/splits_manifest.csv`, `train_manifest.csv`, `val_manifest.csv`, `test_manifest.csv`, `patient_splits.csv`, `split_summary.json` | Full slice- and patient-level split assignments with resized image/mask paths, coverage, bounding boxes, and hospital cohort tags |
| **Fitted Normalization Artifact** | `../artifacts/normalization_stats.json` | Statistics fitted **strictly on training scans** (`163` patients / `2,140` slices) with SHA-256 hash of training patient IDs |
| **Preprocessed `256x256` Data** | `../data/preprocessed_256/{images,masks}/{train,val,test}/<class>/` | `3,064` lossless `uint16` `[0, 1]` MRI PNGs + `3,064` lossless binary `{0, 255}` mask PNGs |

---

## 2. Patient-Disjoint Stratified Splitting (70 / 15 / 15)

### Why Grouping & Dual-Key Stratification Matter
1. **Zero Adjacent-Slice Leakage:** All slices belonging to a given `patient_id` are grouped **before** splitting (`patient_manifest.csv` → `233` unique patients). No patient appears in more than one split.
2. **Composite Stratification Key `(tumor_type, pid_cohort)`:** Week 01's deep study discovered that all `67` `MR`-prefixed patients (`1,221` slices) are **100% glioma** with ~2x higher raw `int16` peak intensity than the `166` numeric-only patients. Stratifying on `tumor_type + pid_cohort` ensures all 4 cohorts (`meningioma_Numeric`: 82, `pituitary_Numeric`: 62, `glioma_Numeric`: 22, `glioma_MR_prefixed`: 67) stay proportionally balanced across `train`, `val`, and `test`.
3. **Single Resolution-Flagged Patient (`PID 108931`):** All `15` native `256x256` pituitary slices stay together inside **`train`**.

### Final Split Distribution

| Split | Patients (% Total) | Slices (% Total) | Meningioma Slices (Pts) | Glioma Slices (Pts) | Pituitary Slices (Pts) | Numeric / `MR`-Prefixed Pts | Empty Resized Masks |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **train** | 163 (69.96%) | 2,140 (69.84%) | 478 (57) | 1,027 (63) | 635 (43) | 116 / 47 | 0 |
| **val** | 35 (15.02%) | 464 (15.14%) | 115 (12) | 191 (13) | 158 (10) | 25 / 10 | 0 |
| **test** | 35 (15.02%) | 460 (15.01%) | 115 (13) | 208 (13) | 137 (9) | 25 / 10 | 0 |
| **Total** | **233 (100.0%)** | **3,064 (100.0%)** | **708 (82)** | **1,426 (89)** | **930 (62)** | **166 / 67** | **0** |

**Leakage Checks:** `train ∩ val = 0`, `train ∩ test = 0`, `val ∩ test = 0`. Every patient's full `slice_count` resides in a single split.

![Patient-Disjoint Split Overview](figures/split_distribution_overview.png)

---

## 3. Scan Resizing & Train-Only Intensity Normalization

### 3.1 Synchronized Resizing (`256 x 256`)
- Loaded directly from **raw `int16` `.mat` scans** (`data/mat/<slice_id>.mat`, transposed `.T` to correct HDF5 column-major order) to avoid any 8-bit quantization loss.
- **MRI Image:** `PIL.Image.resize((256, 256), BILINEAR)` in `float32` (`mode="F"`).
- **Binary Mask:** `PIL.Image.resize((256, 256), NEAREST)` in `uint8` (`mode="L"`), keeping masks strictly binary `{0, 1}` with **zero empty masks** across all `3,064` slices and `< 1.0 px` centroid drift (`0.0 px` exact for `PID 108931`).
- Exported as lossless `uint16` PNGs (`[0, 1]` mapped to `[0, 65535]`, precision `~1.5e-5`) and binary `{0, 255}` mask PNGs under `data/preprocessed_256/`.

### 3.2 Two-Stage Leakage-Free Intensity Normalization
1. **Stage 1 — Per-Slice Robust Foreground Scaling (Zero Cross-Slice Leakage):** Clips each slice's non-zero pixels at its own `[p0.5, p99.5]` percentiles and scales to `[0, 1]`, keeping `0`-valued background at `0.0`. This completely eliminates the ~2x raw scanner gain gap between `Numeric` and `MR`-prefixed hospital cohorts.
2. **Stage 2 — Train-Only Global Foreground Z-Score (`artifacts/normalization_stats.json`):** Fitted **strictly on the `2,140` training slices (`163` patients)**; `fit_normalization_on_train()` raises a `ValueError` if any `val`/`test` row is passed in.
   - `train_fg_mean = 0.25515662`, `train_fg_std = 0.23251926`
   - `train_patient_ids_sha256 = 60e317dc8028fac7667e5d5b6105855b3ba325af55ceee92d613eea43e62364b`
   - Auxiliary raw `int16` training stats (`train_raw_fg_p1 = 0.14`, `p99 = 2892.81`, `mean = 540.53`, `std = 647.15`) are also stored for ablation experiments.
   - Z-score `(x - train_fg_mean) / train_fg_std` is applied uniformly across the full image so `0.0` background maps smoothly to dark negative space (`≈ -1.10`) without any gray-moat or checkerboard border artifacts.

**Sampled Post-Normalization Foreground Diagnostics:**
- `train`: `μ = 0.0205`, `σ = 1.0011`
- `val`: `μ = -0.0021`, `σ = 0.9863`
- `test`: `μ = -0.0401`, `σ = 0.9905`

![Intensity Normalization Before vs After](figures/normalization_distribution_before_after.png)

---

## 4. Reproducible Paired Augmentation Pipeline

Applied **strictly during training** (`BrainTumorMRIDataset` raises a `ValueError` if `augment=True` on `val` or `test`):

- **Paired Spatial Transform (Identical Affine Matrix for Image & Mask):**
  - Horizontal flip (`p = 0.50`) — *vertical flip intentionally disabled to preserve clinical cranial-caudal anatomy*
  - Rotation (`[-15°, +15°]`), isotropic scale (`[0.90, 1.10]`), translation (`±6%` of width/height)
  - Single inverse affine coefficients `(a, b, c, d, e, f)` applied with `BILINEAR` for the MRI image and `NEAREST` for the binary mask, with bounding boxes recomputed from the transformed mask.
- **Image-Only Intensity Augmentations (Never Touches Mask):**
  - Multiplicative foreground gain (`[0.90, 1.10]`), gamma (`[0.85, 1.15]`), additive Gaussian noise (`σ ∈ [0.0, 0.015]`), clipped to `[0, 1]` before applying the train-fitted z-score.
- **Determinism:** Every training sample uses `item_seed = base_seed * 1_000_003 + epoch * 100_003 + slice_id` with `np.random.default_rng(item_seed)`. Re-running the same seed yields **`max |diff| = 0.0` (bit-identical)**.

### Before / After Visual Grids
![Before/After Preprocessing and Paired Augmentation Grid](figures/preprocess_before_after_grid.png)

![Reproducibility and Paired Mask-Border Geometric Proof](figures/augmentation_reproducibility_check.png)

---

## 5. PyTorch Usage Example (Ready for Week 03+ Modeling)

```python
from pathlib import Path
from torch.utils.data import DataLoader
from scripts.preprocessing_pipeline import BrainTumorMRIDataset, NormalizationStats

root = Path(".")
stats = NormalizationStats.load(root / "artifacts/normalization_stats.json")

train_ds = BrainTumorMRIDataset(root / "manifests/train_manifest.csv", stats, root_dir=root, augment=True, base_seed=42)
val_ds = BrainTumorMRIDataset(root / "manifests/val_manifest.csv", stats, root_dir=root, augment=False)
test_ds = BrainTumorMRIDataset(root / "manifests/test_manifest.csv", stats, root_dir=root, augment=False)

train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
```
