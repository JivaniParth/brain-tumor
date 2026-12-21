# Deep Study & Audit Report — Brain Tumor MRI Dataset

**Project:** Brain Tumor Detection, Classification and MRI Image Segmentation Using Hybrid Deep Learning  
**Dataset:** Cheng et al. Brain Tumor Dataset (Figshare DOI: `10.6084/m9.figshare.1512427.v8`)  
**Total Records Audited:** `3,064` 2D T1-weighted contrast-enhanced MRI slices from `233` patients

---

## 1. Executive Summary

This report provides an end-to-end technical study of the selected dataset, explains **every structural and clinical component** inside the raw MATLAB `.mat` containers and cross-validation index file, documents **how every manifest file was constructed**, and delivers the **complete dataset audit with usable counts per category**.

### Key Findings at a Glance
- **100% Data & Annotation Completeness:** All `3,064` slices and `233` patients contain verified `PID`, tumor `label`, 2D `image`, binary `tumorMask`, manual `tumorBorder`, and 5-fold `cvind` assignments (`0` hard exclusions).
- **Critical HDF5 Orientation Rule:** Because MATLAB v7.3 `.mat` files store matrices in column-major order, reading with Python `h5py` without transposing (`.T`) misaligns masks against `tumorBorder` (`mean IoU = 0.1250` raw vs **`0.9615` transposed**). Our pipeline applies `.T` consistently.
- **Hidden Hospital-Cohort Dynamic Range Confounder:** Patient IDs split into two distinct formats—`166` numeric-only IDs (`1,843` slices across all 3 tumor classes) and `67` `MR`-prefixed IDs (`1,221` slices, **100% glioma**)—with ~2x higher peak `int16` intensities in the `MR`-prefixed cohort (median `4,760` vs `2,319`). **Per-slice intensity normalization is mandatory** to prevent scanner-scale shortcut learning.
- **Single Resolution Anomaly (`256x256`):** `3,049` slices (`232` patients) are native `512x512`, while `15` slices (`PID 108931`, pituitary, Fold 4) are `256x256` with perfectly aligned `256x256` masks (`border_iou` `0.8491–0.9592`).
- **Scope Boundary for Detection:** All `3,064` slices contain an annotated tumor (`0` healthy/no-tumor slices). Bounding-box tumor detection/localization is supported directly; binary tumor-vs-healthy screening requires pairing with a matched healthy control MRI cohort.

---

## 2. Dataset Provenance, Acquisition Protocol & Storage Layout

### 2.1 Source & Academic Citations
- **Repository:** Figshare Academic Data Repository — [Article 1512427](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427) (`10.6084/m9.figshare.1512427.v8`)
- **Primary Literature:**
  1. Jun Cheng et al., *"Enhanced Performance of Brain Tumor Classification via Tumor Region Augmentation and Partition,"* **PLOS ONE**, 10(10), 2015.
  2. Jun Cheng et al., *"Retrieval of Brain Tumors by Adaptive Spatial Pooling and Fisher Vector Representation,"* **PLOS ONE**, 11(6), 2016.
- **Clinical Acquisition (`data/raw/README 2024.txt`):**
  - **Sequence:** 2D T1-weighted contrast-enhanced MRI (after Gd-DTPA injection at `0.1 mmol/kg`, `2 ml/s`).
  - **Geometry:** Native `512 x 512` in-plane matrix (except `PID 108931` at `256 x 256`), `0.49 x 0.49 mm^2` pixel spacing, `6 mm` slice thickness, `1 mm` inter-slice gap.
  - **Hospitals & Period:** Nanfang Hospital (Guangzhou, China) and General Hospital, Tianjin Medical University (China), acquired September 2005 – October 2010.
  - **Planes:** Mixed anatomical orientations (Axial, Coronal, and Sagittal slices—note that plane is not explicitly tagged as a metadata field in `cjdata`).

### 2.2 Archive Partitioning & Workspace Directory Structure
Originally, Figshare splits the `3,064` `.mat` files across 4 `.zip` archives (`766` slices each) alongside `cvind.mat` and `README 2024.txt`. Our deep inspection revealed that these 4 archives are **not** class-pure or patient-isolated:

| Original Figshare Archive | Total Slices | Unique Patients | Meningioma | Glioma | Pituitary | `MR`-Prefixed Slices |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `brainTumorDataPublic_1-766.zip` | 766 | 89 | 705 | 54 | 7 | 0 |
| `brainTumorDataPublic_767-1532.zip` | 766 | 83 | 0 | 151 | 615 | 0 |
| `brainTumorDataPublic_1533-2298.zip` | 766 | 94 | 0 | 458 | 308 | 458 |
| `brainTumorDataPublic_2299-3064.zip` | 766 | 69 | 3 | 763 | 0 | 763 |

Because patients (`slice_id` sequences) span archive boundaries, all 4 archives were verified by MD5 checksum, extracted into `data/mat/`, and unified before auditing and manifest construction:

```text
Project/
├── data/
│   ├── raw/                  # cvind.mat, figshare_metadata.json, README 2024.txt
│   ├── mat/                  # 3,064 raw MATLAB v7.3 (.mat) files: 1.mat .. 3064.mat
│   └── processed/
│       ├── images/<class>/   # 3,064 lossless 8-bit grayscale MRI PNGs (0001.png .. 3064.png)
│       └── masks/<class>/    # 3,064 lossless binary mask PNGs (0=background, 255=tumor)
├── manifests/
│   ├── slice_manifest.csv    # Master 3,064-row slice inventory & alignment manifest
│   ├── patient_manifest.csv  # 233-row patient-level aggregation & CV integrity table
│   ├── exclusions.csv        # Formal hard-exclusion log (0 rows)
│   └── quality_flags.csv     # Quality/resolution warning log (15 rows for PID 108931)
├── reports/
│   ├── dataset_audit.json    # Machine-readable audit metrics
│   ├── dataset_audit.md      # Concise audit summary
│   ├── deep_study_metrics.json
│   ├── dataset_deep_study_report.md  # This comprehensive deep study & audit report
│   └── figures/              # 5 visual verification & analytical figures
└── scripts/                  # Reproducible download, audit, study, report, and pytest scripts
```

---

## 3. Deep Explanation of Every Part of the Dataset

Every slice file (`1.mat` through `3064.mat`) is a **MATLAB 7.3 MAT-file (HDF5 container)** holding a top-level HDF5 group named `cjdata` with 5 datasets (`PID`, `label`, `image`, `tumorMask`, `tumorBorder`), paired with `cvind.mat` at the dataset root.

### 3.1 `cjdata.PID` — Patient Identifiers & Dual-Hospital Cohort Discovery
- **Raw Storage:** `uint16` HDF5 array of shape `(N, 1)` storing UTF-16 character codes (length 5 to 9 characters). Decoded cleanly as strings (`"".join(chr(int(c)) for c in arr.flatten() if int(c) != 0)`).
- **Why String Handling Matters:** Two distinct identifier formats exist across the `233` patients:

| PID Format Cohort | Patients | Slices | Meningioma Slices (Patients) | Glioma Slices (Patients) | Pituitary Slices (Patients) | Raw `image_max` (Min / Med / Max) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Numeric-only (e.g., `100360`) | 166 | 1843 | 708 (82) | 205 (22) | 930 (62) | 238 / 2319 / 7315 |
| `MR`-prefixed (e.g., `MR049453B`) | 67 | 1221 | 0 (0) | 1221 (67) | 0 (0) | 1529 / 4760 / 12728 |

- **Critical Insight:** Every single `MR`-prefixed patient (`67` patients, `1,221` slices) belongs to the **glioma** class, and their raw `int16` MRI signal ceiling is more than **2x brighter** (`median image_max = 4,760`) than the numeric-PID cohort (`median image_max = 2,319`, which itself is bimodal). Never cast `PID` to integer and **always normalize slice intensities per image** before training classifiers.
- **Slices per Patient (`slice_count`):** Ranges from `1` to `38` slices per patient (overall median `13.0`, mean `13.15`). Exactly `7` patients have only `1` slice (`6` meningioma, `1` pituitary, `0` glioma).

### 3.2 `cjdata.label` — Tumor Classification Labels
- **Raw Storage:** `float64` scalar `(1, 1)` with integer values `{1, 2, 3}`:
  - `1` → `meningioma` (`708` slices, `23.1%` | `82` patients)
  - `2` → `glioma` (`1,426` slices, `46.5%` | `89` patients)
  - `3` → `pituitary` (`930` slices, `30.4%` | `62` patients)
- **Class Imbalance:** At the slice level, glioma has `2.01x` as many slices as meningioma and `1.53x` as many as pituitary—largely because glioma patients average `16.02` annotated slices vs `8.63` for meningioma. At the patient level, the cohort is much closer to balanced (`89 : 82 : 62`).

### 3.3 `cjdata.image` — T1-CE MRI Scan Matrix
- **Raw Storage:** `int16` 2D matrix stored column-major in HDF5 (`(W, H)` on disk in `h5py`; transposed `.T` yields `(H, W)` matching anatomical orientation).
- **Pixel Value Range:** Strictly non-negative (`0` minimum across all `3,064` slices; max `238` to `12,728`, median peak `2,950`). Zero-valued background outside the FOV/head padding averages `14.53%` of pixels per slice (range `1.19%`–`34.73%`).
- **Gd-DTPA Contrast Enhancement Profile (Tumor vs. Non-Tumor Brain):**
  - **Meningioma** exhibits the strongest relative enhancement (median tumor-to-brain intensity ratio **`2.49x`**, 10th percentile `2.07x`), matching classic uniform extra-axial dural contrast uptake.
  - **Pituitary** shows moderate-high enhancement (median **`1.94x`**, 10th percentile `1.51x`).
  - **Glioma** shows the widest variance and lowest median enhancement (**`1.54x`**, 10th percentile `1.11x`), reflecting necrotic/cystic non-enhancing cores and infiltrative margins.

### 3.4 `cjdata.tumorMask` — Pixel-Wise Binary Segmentation Mask
- **Raw Storage:** `uint8` 2D matrix of identical shape to `cjdata.image`, containing strictly `{0, 1}` (`0` = background/normal tissue, `1` = tumor).
- **Morphology Across All 3,064 Masks:**
  - `35` slices (`1.14%`) contain **disconnected multi-component tumor masks** (up to 3 components: `20` glioma, `14` pituitary, `1` meningioma).
  - `27` slices (`0.88%`) contain **interior holes** inside the binary mask (`13` glioma, `13` pituitary, `1` meningioma).
  - `0` slices touch the outer image boundary.
- **Anatomical Localization & Physical Size:**
  - **Pituitary** tumors are tightly clustered around the central sella turcica (`centroid x = 0.47 ± 0.04, y = 0.50 ± 0.08`) and are the smallest (`median 422.3 mm²` / `0.67%` of image area).
  - **Meningioma** tumors are dispersed broadly near meningeal/cortical boundaries (`median 957.3 mm²` / `1.52%` coverage).
  - **Glioma** tumors span the cerebral hemispheres and are the largest (`median 1,155.5 mm²`, max `6,113.2 mm²` / `9.71%` coverage).

### 3.5 `cjdata.tumorBorder` — Manual Polygon Boundary Coordinates
- **Raw Storage:** `float64` 1D vector of shape `(1, 2K)` storing interleaved 1-based planar coordinates `[x1, y1, x2, y2, ..., xK, yK]`.
- **Complexity:** Between `5` and `67` vertices per slice (median `20` vertices; meningiomas average `27.2` vertices vs `20.8` for gliomas and `18.5` for pituitary).
- **Verification Role:** Rasterizing `tumorBorder` (after converting 1-based coordinates via `coord - 1.0`) and measuring IoU against `tumorMask` verifies both spatial alignment and HDF5 transpose correctness across every slice (`mean IoU = 0.9615`).

### 3.6 `cvind.mat` — Official 5-Fold Patient-Disjoint Split
- **Raw Storage:** HDF5 `float64` array `cvind` of shape `(1, 3064)` assigning each `slice_id` (`1..3064`) to fold `1, 2, 3, 4,` or `5`.
- **Patient-Disjoint Guarantee:** Verified across all `233` patients—`0` patients appear in more than one fold, preventing 2D adjacent-slice data leakage between training and validation/test sets.

### Category-Level Deep Profile Summary

| Category | Slices (% Total) | Patients (Single-Slice) | Slices / Patient (Min / Med / Mean / Max) | Mask Coverage % Med (Min–Max) | Area mm² @512 Med (Min–Max) | Contrast Ratio Med (Mean) | Border Vertices (Min / Med / Max) |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| Meningioma | 708 (23.1%) | 82 (6 single-slice) | 1 / 6.5 / 8.63 / 21 | 1.52% (0.10%–5.81%) | 957.3 (61.2–3654.3) | 2.49x (mean 2.62x) | 5 / 25 / 65 |
| Glioma | 1426 (46.5%) | 89 (0 single-slice) | 2 / 17.0 / 16.02 / 38 | 1.84% (0.11%–9.71%) | 1155.5 (69.9–6113.2) | 1.54x (mean 1.64x) | 6 / 19 / 67 |
| Pituitary | 930 (30.4%) | 62 (1 single-slice) | 1 / 15.0 / 15.00 / 25 | 0.67% (0.12%–4.46%) | 422.3 (72.8–2805.3) | 1.94x (mean 1.94x) | 7 / 17 / 54 |

![Anatomical Spatial Localization Heatmaps](file:///d:/MTech%20CSE/Internships/BrainyBeam/Project/reports/figures/deep_study_anatomical_heatmaps.png)

![Intensity, Cohort and Morphological Profiles](file:///d:/MTech%20CSE/Internships/BrainyBeam/Project/reports/figures/deep_study_intensity_morphology.png)

---

## 4. How the Manifest Files Were Created

The manifest generation pipeline is implemented reproducibly in two scripts: [download_dataset.py](file:///d:/MTech%20CSE/Internships/BrainyBeam/Project/scripts/download_dataset.py) and [audit_and_build_manifest.py](file:///d:/MTech%20CSE/Internships/BrainyBeam/Project/scripts/audit_and_build_manifest.py).

### 4.1 Step-by-Step Pipeline Logic
1. **Verified Acquisition (`download_dataset.py`):** Queries Figshare API v2 (`articles/1512427`), saves `figshare_metadata.json`, downloads all 6 files, validates exact byte sizes and MD5 digests, and extracts all `3,064` `.mat` files into `data/mat/`.
2. **HDF5 Extraction & Orientation Correction (`audit_and_build_manifest.py`):** Iterates `1.mat .. 3064.mat` in numeric order, reads `cjdata.{PID, label, image, tumorMask, tumorBorder}` via `h5py`, looks up `cvind[slice_id - 1]`, and applies `.T` transposition to `image` and `tumorMask` so NumPy `(row, col)` matches MATLAB `(y, x)` orientation.
3. **Validation & Alignment Scoring:** Checks field presence, finite/non-constant pixels, `image.shape == mask.shape`, binary `(0, 1)` mask values, non-empty/non-degenerate coverage (`0 < cov < 95%`), tight bounding boxes `[x_min, y_min, x_max, y_max]`, and polygon-vs-mask `border_iou` (both transposed and untransposed).
4. **Lossless PNG Export:** For every valid slice (`is_usable == True`), exports:
   - MRI image normalized to `uint8` (`round((img - min) / (max - min) * 255)`) → `data/processed/images/<tumor_type>/<slice_id:04d>.png`
   - Binary mask scaled `{0, 1} -> {0, 255}` `uint8` → `data/processed/masks/<tumor_type>/<slice_id:04d>.png`
5. **Cross-Slice Aggregation & Hashing:** Computes SHA-256 hashes on raw image and mask byte arrays to detect exact duplicates, counts `slice_count` and `usable_slice_count` per `patient_id`, and checks whether any `patient_id` spans multiple classes or CV folds.
6. **Manifest Output:** Writes `slice_manifest.csv`, `patient_manifest.csv`, `exclusions.csv`, and `quality_flags.csv`.

### 4.2 Manifest Schema Reference

#### A. [slice_manifest.csv](file:///d:/MTech%20CSE/Internships/BrainyBeam/Project/manifests/slice_manifest.csv) (`3,064` rows × `32` columns)
| Column Group | Columns & Meaning |
| :--- | :--- |
| **Core Required Inventory** | `file_path` (exported PNG path), `patient_id` (decoded `PID` string), `tumor_type` (`meningioma`/`glioma`/`pituitary`), `slice_count` (total slices belonging to this `patient_id`), `mask_path` (exported PNG mask path) |
| **Traceability & Split** | `slice_id` (`1..3064`), `raw_mat_path` (`data/mat/<id>.mat`), `label_id` (`1/2/3`), `usable_slice_count` (usable slices for this patient), `cv_fold` (`1..5` from `cvind.mat`) |
| **Image Properties** | `image_height`, `image_width`, `image_dtype` (`int16`), `image_min`, `image_max` |
| **Mask & Detection Geometry** | `mask_height`, `mask_width`, `mask_unique_values` (`0;1`), `mask_pixel_count`, `mask_coverage_pct`, `bbox_x_min`, `bbox_y_min`, `bbox_x_max`, `bbox_y_max` |
| **Alignment & Integrity** | `border_point_count` (vertices in `tumorBorder`), `border_iou` (transposed polygon IoU), `border_iou_untransposed`, `image_sha256`, `mask_sha256` |
| **Audit Status** | `is_usable` (`True`/`False`), `exclusion_reason`, `quality_flags` |

#### B. [patient_manifest.csv](file:///d:/MTech%20CSE/Internships/BrainyBeam/Project/manifests/patient_manifest.csv) (`233` rows × `12` columns)
Aggregates one row per unique `patient_id`: `patient_id`, `tumor_types`, `tumor_type_count` (verifies `== 1`), `cv_folds`, `cv_fold_count` (verifies `== 1`), `slice_count`, `usable_slice_count`, `excluded_slice_count`, `resolutions`, `mean_mask_coverage_pct`, `min_border_iou`, and `slice_ids`.

#### C. [exclusions.csv](file:///d:/MTech%20CSE/Internships/BrainyBeam/Project/manifests/exclusions.csv) & [quality_flags.csv](file:///d:/MTech%20CSE/Internships/BrainyBeam/Project/manifests/quality_flags.csv)
Same 32-column schema as `slice_manifest.csv`, filtered to `is_usable == False` (`0` rows) and non-empty `quality_flags` (`15` rows for `PID 108931`), respectively.

---

## 5. Dataset Audit & Usable Counts per Category

### 5.1 Audit Verification Results
1. **File & Schema Completeness:** `3,064 / 3,064` contiguous slices (`1..3064`) present with all 5 `cjdata` keys and valid `cvind` fold (`100.0%`).
2. **Patient ID & CV Integrity:** `233` unique patients; `0` cross-class patients; `0` cross-fold patients; `0` duplicate image/mask hashes.
3. **Image-Mask-Border Alignment:** `3,064 / 3,064` (`100.0%`) pass shape equality, binary mask integrity `{0, 1}`, non-empty coverage, and `border_iou >= 0.8491` (mean `0.9615`).
4. **Hard Exclusions:** **`0` slices excluded**.
5. **Non-Standard Resolution Flag:** **`15` slices** (`slice_id` `955–957`, `1070–1076`, `1203–1207`) from **`PID 108931`** (`pituitary`, `cv_fold = 4`) have `256 x 256` resolution instead of `512 x 512`. Because both image and mask are `256 x 256` and aligned, they are **usable with uniform resizing** (or excludable via `image_width == 512` if native `512x512` resolution is strictly enforced).

### 5.2 Usable Counts per Category

| Tumor Category | Total Raw Slices | Usable Slices (All Validated) | Hard Excluded | Usable Slices (Native `512x512` Only) | Total / Usable Patients | Native `512x512` Patients | Border IoU (Min / Mean) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Meningioma | 708 | 708 | 0 | 708 | 82 | 82 | 0.8654 / 0.9662 |
| Glioma | 1426 | 1426 | 0 | 1426 | 89 | 89 | 0.8720 / 0.9662 |
| Pituitary | 930 | 930 | 0 | 915 | 62 | 61 | 0.8491 / 0.9507 |
| **Total** | **3064** | **3064** | **0** | **3049** | **233** | **232** | **0.8491 / 0.9615** |

### 5.3 Patient-Disjoint 5-Fold Cross-Validation Breakdown

| CV Fold | Patients | Total Usable Slices | Meningioma | Glioma | Pituitary | `MR`-Prefixed Glioma Slices | `256x256` Flagged Slices |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fold 1 | 45 | 542 | 112 | 245 | 185 | 221 | 0 |
| Fold 2 | 46 | 679 | 167 | 338 | 174 | 292 | 0 |
| Fold 3 | 48 | 572 | 139 | 231 | 202 | 174 | 0 |
| Fold 4 | 47 | 628 | 124 | 325 | 179 | 289 | 15 |
| Fold 5 | 47 | 643 | 166 | 287 | 190 | 245 | 0 |

![Dataset Audit Overview](file:///d:/MTech%20CSE/Internships/BrainyBeam/Project/reports/figures/dataset_audit_distributions.png)

### 5.4 Visual Alignment Verification Sheets
- [alignment_samples_by_class.png](file:///d:/MTech%20CSE/Internships/BrainyBeam/Project/reports/figures/alignment_samples_by_class.png) — Representative slices across all 3 tumor classes overlaying mask, polygon contour, and bounding box.
- [alignment_edge_cases.png](file:///d:/MTech%20CSE/Internships/BrainyBeam/Project/reports/figures/alignment_edge_cases.png) — Inspection of `256x256` `PID 108931` slices and the lowest `border_iou` slice (`0.8491`).

---

## 6. Key Recommendations for Hybrid Deep Learning Pipelines

1. **Apply Per-Slice Intensity Normalization:** Always normalize each MRI slice individually (e.g., min-max to `[0, 1]` or foreground z-score) rather than global scaling across raw `int16` values, eliminating the ~2x dynamic range gap between the `MR`-prefixed (glioma-only) and numeric hospital cohorts.
2. **Harmonize Spatial Resolution Properly:** Resize `PID 108931` (`15` slices at `256x256`) using bilinear interpolation for MRI scans and nearest-neighbor interpolation for binary masks (or filter `image_width == 512` for `3,049` native `512x512` slices).
3. **Train & Evaluate Strictly by `cv_fold` or `patient_id`:** Never split slices randomly; adjacent slices within a patient share nearly identical anatomy and background structure.
4. **Address Class Imbalance & Multi-Task Scope:** Account for the `1 : 2.01 : 1.31` slice imbalance (or use patient-balanced sampling / focal + Dice loss), and note that tumor-vs-healthy classification requires adding an external healthy T1-CE brain MRI dataset if binary screening is part of the final system.
