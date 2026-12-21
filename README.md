# Brain Tumor Detection, Classification and MRI Image Segmentation Using Hybrid Deep Learning

End-to-end M.Tech CSE internship project (BrainyBeam) building a reproducible, leakage-free pipeline for **tumor localization/detection**, **3-class tumor classification** (`meningioma`, `glioma`, `pituitary`), and **pixel-level MRI segmentation**.

---

## Progress Summary

| Milestone                                                      | Status                 | Key Deliverables                                                                                                                                                                                                                                         |
| :------------------------------------------------------------- | :--------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Week 01 — Dataset Acquisition, Inventory & Audit**           | Completed & Verified   | Selected & MD5-verified Figshare dataset (`3,064` slices / `233` patients), fixed HDF5 `.T` orientation, exported PNG image-mask pairs, built slice/patient manifests, logged exclusions & quality flags, delivered audit report                         |
| **Deep Dataset Study**                                         | Completed & Verified   | Structural, intensity, contrast, morphology, archive-partitioning, and anatomical localization analysis; identified dual-hospital `Numeric` vs `MR`-prefixed dynamic-range confounder                                                                    |
| **Week 02 — Patient-Disjoint Splits & Preprocessing Pipeline** | Completed & Verified   | Stratified patient-disjoint `70/15/15` splits (`train`/`val`/`test`), train-only intensity normalization, synchronized `256x256` resizing, reproducible paired spatial + intensity-only augmentation, PyTorch `BrainTumorMRIDataset`, before/after grids |
| **Automated Verification**                                     | `11 / 11` Tests Passed | `pytest -B -p no:cacheprovider -v scripts/verify_audit.py scripts/verify_splits_and_pipeline.py`                                                                                                                                                         |

---

## Dataset Overview & Provenance

- **Dataset:** Cheng et al. Brain Tumor Dataset (Figshare [Article 1512427](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427))
- **DOI:** `10.6084/m9.figshare.1512427.v8`
- **Citations:**
  1. Jun Cheng et al., _"Enhanced Performance of Brain Tumor Classification via Tumor Region Augmentation and Partition,"_ **PLOS ONE**, 10(10), 2015.
  2. Jun Cheng et al., _"Retrieval of Brain Tumors by Adaptive Spatial Pooling and Fisher Vector Representation,"_ **PLOS ONE**, 11(6), 2016.
- **Modality & Acquisition:** 2D T1-weighted contrast-enhanced MRI (Gd-DTPA `0.1 mmol/kg`, `0.49 × 0.49 mm²` in-plane pixel spacing, `6 mm` slice thickness, `1 mm` gap), collected at Nanfang Hospital (Guangzhou) and General Hospital, Tianjin Medical University (2005–2010). Mixed axial/coronal/sagittal views.
- **Format:** `3,064` MATLAB v7.3 (HDF5) `.mat` files (`cjdata.{PID, label, image, tumorMask, tumorBorder}`) plus official 5-fold patient-disjoint CV index file (`cvind.mat`).
- **Why Chosen:** Simultaneously provides explicit patient IDs (`cjdata.PID`), 3-class tumor labels, pixel-wise segmentation masks, manual polygon borders (for bounding-box localization & alignment checks), and official 5-fold patient-disjoint CV indices.

---

## Repository Structure

```text
.
├── artifacts/
│   └── normalization_stats.json                 # Train-only normalization statistics + patient ID SHA-256
├── data/                                        # Local dataset storage (not committed to git)
│   ├── raw/                                     # cvind.mat, figshare_metadata.json, README 2024.txt
│   ├── mat/                                     # 3,064 raw MATLAB v7.3 (.mat) files (1.mat .. 3064.mat)
│   ├── processed/                               # 3,064 native-size uint8 MRI PNGs & binary {0,255} masks
│   └── preprocessed_256/                        # 3,064 resized 256x256 lossless uint16 PNGs & binary masks
│       ├── images/{train,val,test}/<class>/
│       └── masks/{train,val,test}/<class>/
├── manifests/
│   ├── slice_manifest.csv                       # Master 3,064-row inventory (file_path, patient_id, tumor_type, slice_count, mask_path, ...)
│   ├── patient_manifest.csv                     # 233-row patient-level summary & integrity table
│   ├── exclusions.csv                           # Formal hard-exclusion log (0 rows)
│   ├── quality_flags.csv                        # Resolution flag log (15 rows: PID 108931, 256x256)
│   ├── splits_manifest.csv                      # All 3,064 rows with train/val/test split & resized paths
│   ├── train_manifest.csv                       # 2,140 train rows (163 patients)
│   ├── val_manifest.csv                         # 464 val rows (35 patients)
│   ├── test_manifest.csv                        # 460 test rows (35 patients)
│   ├── patient_splits.csv                       # 233-row patient-to-split mapping
│   └── split_summary.json                       # Machine-readable split counts & leakage checks
├── reports/
│   ├── dataset_audit.md / dataset_audit.json
│   ├── dataset_deep_study_report.md / deep_study_metrics.json
│   ├── preprocessing_and_splits_report.md
│   └── figures/
│       ├── alignment_samples_by_class.png
│       ├── alignment_edge_cases.png
│       ├── dataset_audit_distributions.png
│       ├── deep_study_anatomical_heatmaps.png
│       ├── deep_study_intensity_morphology.png
│       ├── split_distribution_overview.png
│       ├── preprocess_before_after_grid.png
│       ├── normalization_distribution_before_after.png
│       └── augmentation_reproducibility_check.png
├── scripts/
│   ├── download_dataset.py                      # Figshare API v2 download & MD5 verification
│   ├── audit_and_build_manifest.py              # HDF5 audit, .T orientation fix, PNG export, manifests
│   ├── generate_audit_report.py                 # Audit markdown & distribution figure generator
│   ├── deep_data_study.py                       # Intensity, cohort, morphology & heatmap analysis
│   ├── write_deep_study_report.py               # Deep study markdown report generator
│   ├── preprocessing_pipeline.py                # Reusable resize, normalize, augment & PyTorch Dataset module
│   ├── create_splits_and_preprocess.py          # Patient-disjoint 70/15/15 splitter, export & visual grids
│   ├── verify_audit.py                          # Week 01 pytest verification (5 tests)
│   └── verify_splits_and_pipeline.py            # Week 02 pytest verification (6 tests)
├── .gitignore
└── README.md
```

---

## Week 01 — Inventory, Audit & Deep Study Summary

### Key Technical Findings

1. **HDF5 Orientation Correction (`.T`):** MATLAB v7.3 `.mat` files store 2D arrays in column-major order. Applying `.T` to both `image` and `tumorMask` aligns them with `tumorBorder` `(x, y)` coordinates, lifting mean mask-vs-border IoU from **`0.1250`** (raw) to **`0.9615`** (min `0.8491`, median `0.9658`, max `0.9880`).
2. **Integrity & Leakage Checks:**
   - `3,064 / 3,064` contiguous slices (`1..3064`) with 100% presence of `PID`, `label`, `image`, `tumorMask`, `tumorBorder`, and `cvind`.
   - `233` unique patients; `0` cross-class patients; `0` cross-fold patients; `0` duplicate image/mask SHA-256 hashes.
   - `100%` image-mask shape equality, strictly binary `{0, 1}` masks, `0` empty/degenerate masks (`0.0973%`–`9.7126%` coverage), `0` masks touching image borders.
3. **Dual-Hospital Dynamic-Range Confounder:**
   - `Numeric` PIDs (`166` patients, `1,843` slices) cover all 3 tumor classes (`median image_max = 2,319`).
   - `MR`-prefixed PIDs (`67` patients, `1,221` slices) are **100% glioma** (`median image_max = 4,760`, ~2× brighter). Per-slice normalization is therefore required to prevent scanner-scale shortcut learning.
4. **Morphology & Contrast Profiles:**
   - **Meningioma:** Highest Gd-DTPA contrast ratio (median `2.49×`), median area `957.3 mm²`, `82` patients (`6` single-slice).
   - **Glioma:** Largest tumors (median `1,155.5 mm²`, max `6,113.2 mm²`), widest contrast heterogeneity (median `1.54×`), `89` patients (`0` single-slice).
   - **Pituitary:** Smallest tumors (median `422.3 mm²`), tightly localized around the central sella turcica, `62` patients (`1` single-slice).
   - `35` slices have 2–3 disconnected mask components and `27` have interior holes.
5. **Exclusions & Resolution Flag:** `0` hard exclusions; `15` pituitary slices belonging to `PID 108931` (`cv_fold = 4`) are native `256×256` instead of `512×512` (perfectly aligned, `border_iou` `0.8491–0.9592`).
6. **Detection Scope Note:** All `3,064` slices contain annotated tumors (`0` healthy/no-tumor slices). Bounding-box tumor detection is supported natively; binary tumor-vs-healthy screening requires pairing with a matched healthy control MRI cohort.

### Usable Counts per Category

| Tumor Category | Total Raw Slices | Usable Slices (All) | Hard Excluded | Native `512×512` Slices | Usable Patients | Native `512×512` Patients |
| :------------- | ---------------: | ------------------: | ------------: | ----------------------: | --------------: | ------------------------: |
| Meningioma     |              708 |                 708 |             0 |                     708 |              82 |                        82 |
| Glioma         |            1,426 |               1,426 |             0 |                   1,426 |              89 |                        89 |
| Pituitary      |              930 |                 930 |             0 |                     915 |              62 |                        61 |
| **Total**      |        **3,064** |           **3,064** |         **0** |               **3,049** |         **233** |                   **232** |

---

## Week 02 — Patient-Disjoint Splits & Preprocessing Pipeline

### 1. Stratified Patient-Disjoint Splits (`70 / 15 / 15`, Seed `42`)

All slices are grouped by `patient_id` **before** splitting (`patient_manifest.csv` → `233` patients) and stratified on the composite key `(tumor_type, pid_cohort)` so both tumor types and hospital cohorts remain balanced across splits:

| Split     | Patients (% Total) | Slices (% Total) | Meningioma (Pts) |   Glioma (Pts) | Pituitary (Pts) | Numeric / `MR` Pts | Empty Resized Masks |
| :-------- | -----------------: | ---------------: | ---------------: | -------------: | --------------: | :----------------: | ------------------: |
| **train** |       163 (69.96%) |   2,140 (69.84%) |         478 (57) |     1,027 (63) |        635 (43) |      116 / 47      |                   0 |
| **val**   |        35 (15.02%) |     464 (15.14%) |         115 (12) |       191 (13) |        158 (10) |      25 / 10       |                   0 |
| **test**  |        35 (15.02%) |     460 (15.01%) |         115 (13) |       208 (13) |         137 (9) |      25 / 10       |                   0 |
| **Total** |     **233 (100%)** | **3,064 (100%)** |     **708 (82)** | **1,426 (89)** |    **930 (62)** |    **166 / 67**    |               **0** |

- Zero overlap verified: `train ∩ val = 0`, `train ∩ test = 0`, `val ∩ test = 0`.
- All `15` native `256×256` slices of `PID 108931` remain intact in `train`.

### 2. Resizing, Train-Only Normalization & Paired Augmentation

- **Resizing (`256×256` from raw `int16` `.mat` files):** `BILINEAR` (`float32`, mode `"F"`) for MRI scans and `NEAREST` (`uint8`, strictly `{0, 1}`) for masks on the identical PIL grid. Saved as lossless `uint16` PNGs + binary `{0, 255}` masks in `data/preprocessed_256/`.
- **Two-Stage Leakage-Free Normalization (`artifacts/normalization_stats.json`):**
  1. Per-slice foreground robust percentile scaling (`[p0.5, p99.5] → [0, 1]`, zero cross-slice leakage) removes the ~2× hospital dynamic-range shift.
  2. Global foreground z-score fitted **strictly on `train`** (`163` patients / `2,140` slices; `train_fg_mean = 0.25515662`, `train_fg_std = 0.23251926`, runtime guard rejects non-train rows). Uniform application keeps `0.0` background dark (`≈ -1.10`) with no border artifacts.
  3. Post-normalization foreground alignment: `train` `μ = 0.02, σ = 1.00` | `val` `μ = -0.00, σ = 0.99` | `test` `μ = -0.04, σ = 0.99`.
- **Reproducible Paired Augmentation (train-only):**
  - Single seeded inverse affine transform (horizontal flip `p=0.5`, rotation `±15°`, scale `[0.90, 1.10]`, translation `±6%`; vertical flip omitted to preserve cranial-caudal anatomy) with PIL half-pixel center correction so image (`BILINEAR`), mask (`NEAREST`), and analytical coordinates align to `< 0.02 px`.
  - Image-only gain (`[0.90, 1.10]`), gamma (`[0.85, 1.15]`), and mild Gaussian noise (`σ ≤ 0.015`) applied after spatial transforms.
  - Bit-identical reproducibility verified: same seed gives `max |diff| = 0.0`.

### PyTorch Dataset Usage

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

---

## Visual Verification Figures

| Audit & Alignment                                          | Deep Study                                                        | Splits & Preprocessing                                               |
| :--------------------------------------------------------- | :---------------------------------------------------------------- | :------------------------------------------------------------------- |
| ![Samples](reports/figures/alignment_samples_by_class.png) | ![Heatmaps](reports/figures/deep_study_anatomical_heatmaps.png)   | ![Splits](reports/figures/split_distribution_overview.png)           |
| ![Edge Cases](reports/figures/alignment_edge_cases.png)    | ![Intensity](reports/figures/deep_study_intensity_morphology.png) | ![Norm](reports/figures/normalization_distribution_before_after.png) |
| ![Audit](reports/figures/dataset_audit_distributions.png)  |                                                                   | ![Before/After](reports/figures/preprocess_before_after_grid.png)    |
|                                                            |                                                                   | ![Repro](reports/figures/augmentation_reproducibility_check.png)     |

---

## Reproducing the Pipeline & Running Tests

Requirements: `numpy`, `scipy`, `h5py`, `pandas`, `pillow`, `matplotlib`, `scikit-learn`, `torch`, `requests`, `pytest`.

```bash
# 1. Download & MD5-verify dataset from Figshare (optional if data/mat already exists)
python -B scripts/download_dataset.py

# 2. Week 01: Audit all 3,064 .mat files, export aligned PNGs, build manifests & reports
python -B scripts/audit_and_build_manifest.py
python -B scripts/generate_audit_report.py

# 3. Deep dataset study & report
python -B scripts/deep_data_study.py
python -B scripts/write_deep_study_report.py

# 4. Week 02: Create patient-disjoint splits, fit train-only normalization, export 256x256 PNGs & grids
python -B scripts/create_splits_and_preprocess.py --image-size 256 --seed 42

# 5. Run full verification suite (11 tests)
python -B -m pytest -p no:cacheprovider -v scripts/verify_audit.py scripts/verify_splits_and_pipeline.py
```
