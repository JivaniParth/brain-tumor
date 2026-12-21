# Dataset Audit Report — Brain Tumor Detection, Classification & MRI Segmentation

## 1. Selected Dataset & Provenance

| Attribute | Value |
| :--- | :--- |
| **Dataset Name** | Cheng et al. Brain Tumor Dataset (Figshare) |
| **Trusted Source** | Figshare Academic Repository ([Article 1512427](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427)) |
| **DOI** | `10.6084/m9.figshare.1512427.v8` |
| **Associated Publications** | Cheng et al., *PLOS ONE* 10(10), 2015; Cheng et al., *PLOS ONE* 11(6), 2016 |
| **Imaging Modality** | 2D T1-weighted Contrast-Enhanced MRI (Gd-DTPA, 0.49 x 0.49 mm^2 in-plane, 6 mm thickness, 1 mm gap) |
| **Clinical Sites** | Nanfang Hospital (Guangzhou) & General Hospital, Tianjin Medical University (2005–2010) |
| **Supported Hybrid DL Tasks** | 3-Class Tumor Classification (`meningioma`, `glioma`, `pituitary`), Pixel-Level Segmentation (`tumorMask`), Tumor Localization/Detection (derived bounding boxes & `tumorBorder` contours) |

### Why This Dataset Was Selected
Compared against alternative public benchmarks (e.g., BRISC 2025, which lacks public individual Patient IDs; and MSD Task01/BraTS, which lacks multi-type tumor classification labels across meningioma/glioma/pituitary), the **Cheng et al. Figshare dataset** is the strongest verified public benchmark that simultaneously provides:
1. **Explicit patient identifiers (`cjdata.PID`)** enabling leak-free patient-disjoint splitting,
2. **Multi-class diagnostic labels (`cjdata.label`)** across three major brain tumor categories,
3. **Expert-delineated pixel masks (`cjdata.tumorMask`) and polygon borders (`cjdata.tumorBorder`)** for segmentation and bounding-box detection, and
4. **Official 5-fold patient-disjoint cross-validation indices (`cvind.mat`)**.

### Download & Checksum Verification
All 6 archive/metadata files from Figshare API v2 were downloaded and verified against Figshare's published byte lengths and MD5 checksums:

| File | Size (bytes) | Published MD5 | Status |
| :--- | ---: | :--- | :--- |
| `README 2024.txt` | 3,303 | `4188f7c30957e9673c3611613071bd6e` | Verified |
| `brainTumorDataPublic_1-766.zip` | 214,401,279 | `74b949ad33f042e6e103523091cd1428` | Verified |
| `brainTumorDataPublic_1533-2298.zip` | 215,563,856 | `8227bf6080cb71f15a88be8d25c79ae7` | Verified |
| `brainTumorDataPublic_2299-3064.zip` | 231,679,762 | `b378a80d6174e5317d59eb28430c6652` | Verified |
| `brainTumorDataPublic_767-1532.zip` | 217,848,429 | `7e8a875500d2c8a346f270538e29890e` | Verified |
| `cvind.mat` | 5,736 | `5ea82eb3212c9fcb84290ccf0beb486d` | Verified |

---

## 2. Inventory & Annotation Coverage

- **Total `.mat` files extracted:** `3064` (slice IDs contiguous `1..3064`: `True`)
- **Official CV index coverage (`cvind.mat`):** `3,064 / 3,064` (`100.0%`)
- **Required `cjdata` fields present (`PID`, `label`, `image`, `tumorMask`, `tumorBorder`):** `3,064 / 3,064` (`100.0%`)
- **Exported aligned lossless PNG pairs (`data/processed/images/` and `data/processed/masks/`):** `3,064` image-mask pairs (`uint8` grayscale MRI + binary `0/255` mask)
- **Intensity sanity:** `0` slices have negative minimum intensities (`image_min < 0` count = `0`); slice peak intensities (`image_max`) span `238` (min), `2950` (median), `12728` (max), stored natively as `int16`.

---

## 3. Patient Identifier & Cross-Validation Integrity

- **Unique Patients (`cjdata.PID`):** `233` patients total (`82` meningioma + `89` glioma + `62` pituitary = `233`).
- **Patient ID Format Cohorts:** `166` numeric-only IDs (e.g., `100360`) and `67` `MR`-prefixed alphanumeric IDs (e.g., `MR049453B`), `0` other formats — consistent with dual-hospital sourcing. All IDs are preserved strictly as strings in manifests.
- **Cross-Class Patient Leakage Check:** `0` patients appear in more than one tumor category (`PASS`).
- **Cross-Fold Patient Leakage Check:** `0` patients span more than one official CV fold (`PASS` — every patient's slices stay strictly within a single fold).
- **Exact Duplicate Check (SHA-256 on raw image & mask arrays):** `0` duplicate MRI slice arrays and `0` duplicate masks (`PASS`).

### Official 5-Fold Cross-Validation Distribution (Patient-Disjoint)

| CV Fold | Patients | Total Slices | Meningioma | Glioma | Pituitary |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Fold 1 | 45 | 542 | 112 | 245 | 185 |
| Fold 2 | 46 | 679 | 167 | 338 | 174 |
| Fold 3 | 48 | 572 | 139 | 231 | 202 |
| Fold 4 | 47 | 628 | 124 | 325 | 179 |
| Fold 5 | 47 | 643 | 166 | 287 | 190 |

---

## 4. Image-Mask Alignment Inspection & Exclusions

### Critical HDF5 Orientation Verification
All 3,064 `.mat` files are stored in MATLAB v7.3 (HDF5) column-major format. Rasterizing the `(x, y)` polygon coordinates in `cjdata.tumorBorder` and comparing against `cjdata.tumorMask` proves:
- **Transposed (`.T`, standard MATLAB orientation):** Mean IoU = **`0.9615`**, Median IoU = **`0.9658`**, Min IoU = **`0.8491`**, Max IoU = **`0.9880`**.
- **Untransposed (raw `h5py` read without `.T`):** Mean IoU = **`0.1250`** (misaligned!).

Therefore, `scripts/audit_and_build_manifest.py` applies `.T` consistently when reading both `image` and `tumorMask` prior to PNG export and bounding-box extraction.

### Spatial & Mask Checks Performed Across All 3,064 Slices
1. **Image-Mask Shape Equality:** `3,064 / 3,064` (`100.0%`) match (`3,049` at `512x512` and `15` at `256x256`).
2. **Binary Mask Integrity:** `3,064 / 3,064` (`100.0%`) contain strictly binary values `{0, 1}`.
3. **Non-Empty / Non-Degenerate Masks:** `0` empty masks and `0` degenerate (`>=95%` coverage) masks. Tumor mask coverage ranges from `0.0973%` to `9.7126%` (median `1.2855%`, mean `1.6901%`).
4. **Mask vs. Border Polygon Alignment:** `3,064 / 3,064` (`100.0%`) achieve `border_iou >= 0.849` (well above the `0.50` hard-exclusion threshold and `0.80` quality-warning threshold).

### Exclusions & Quality Flags
- **Hard Exclusions (`manifests/exclusions.csv`):** **`0`** slices excluded for corruption, missing fields/PID, shape mismatch, non-binary/empty masks, or image-mask misalignment.
- **Quality Flags (`manifests/quality_flags.csv`):** **`15`** slices flagged with `non_standard_resolution:256x256`:
  - All `15` slices (`slice_id` `955–957`, `1070–1076`, `1203–1207`) belong to a single pituitary patient (**`PID = 108931`**, `cv_fold = 4`).
  - Both the MRI image and segmentation mask are `256x256` and visually/geometrically aligned (`border_iou` between `0.8491` and `0.9592`), so all `15` slices are **usable** if your preprocessing pipeline resizes/normalizes spatial dimensions (e.g., to `256x256` or `512x512`), or can be cleanly filtered out (`image_width == 512`) if strict native `512x512` resolution is required.

---

## 5. Usable Counts per Category

| Tumor Category | Total Slices | Usable Slices (All) | Hard Excluded | Usable (Native 512x512) | Usable Patients | Slices/Patient (Min / Med / Mean / Max) | Mean Mask Coverage | Mean Border IoU |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- | ---: | ---: |
| Meningioma | 708 | 708 | 0 | 708 | 82 (82 native 512x512) | 1 / 6.5 / 8.63 / 21 | 1.78% | 0.9662 |
| Glioma | 1426 | 1426 | 0 | 1426 | 89 (89 native 512x512) | 2 / 17.0 / 16.02 / 38 | 2.20% | 0.9662 |
| Pituitary | 930 | 930 | 0 | 915 | 62 (61 native 512x512) | 1 / 15.0 / 15.00 / 25 | 0.84% | 0.9507 |
| **Total** | **3064** | **3064** | **0** | **3049** | **233 (232 native 512x512)** | **1 / 13.0 / 13.15 / 38** | **1.69%** | **0.9615** |

---

## 6. Visual Verification & Downstream Modeling Notes

### Visual Verification Figures
- [alignment_samples_by_class.png](file:///d:/MTech%20CSE/Internships/BrainyBeam/Project/reports/figures/alignment_samples_by_class.png) — Two representative samples per class (`meningioma`, `glioma`, `pituitary`) overlaying `tumorMask` (red), `tumorBorder` (green), and derived bounding boxes (cyan).
- [alignment_edge_cases.png](file:///d:/MTech%20CSE/Internships/BrainyBeam/Project/reports/figures/alignment_edge_cases.png) — Edge-case inspection of `256x256` `PID 108931` slices and the dataset's lowest `border_iou` slices (`>= 0.849`).
- [dataset_audit_distributions.png](file:///d:/MTech%20CSE/Internships/BrainyBeam/Project/reports/figures/dataset_audit_distributions.png) — Category counts, patient slice-count distributions, IoU vs. coverage scatter, and 5-fold CV class balance.

### Important Modeling Considerations
1. **Detection Task Scope:** Every slice in Cheng et al. contains an annotated tumor (`0` healthy/no-tumor slices). For **tumor localization/object detection**, use the manifest's `bbox_x_min, bbox_y_min, bbox_x_max, bbox_y_max` coordinates directly. If **binary tumor vs. healthy screening** is also required in the hybrid architecture, pair this corpus with a verified healthy T1-CE brain MRI cohort (matching contrast/plane protocol carefully to avoid domain shift shortcuts).
2. **Resolution Harmonization:** Resize `PID 108931` (`256x256`, `15` slices) alongside `512x512` slices using bilinear interpolation for MRI images and nearest-neighbor interpolation for binary masks (or filter `image_width == 512` for `3,049` native `512x512` slices).
3. **Strict Patient-Level Splitting:** Always split using `cv_fold` or `patient_id` (never random slice-level splitting) to avoid 2D adjacent-slice leakage.

---

## 7. Generated Artifacts

- [slice_manifest.csv](file:///d:/MTech%20CSE/Internships/BrainyBeam/Project/manifests/slice_manifest.csv) — 3,064-row slice manifest (`file_path`, `patient_id`, `tumor_type`, `slice_count`, `mask_path`, bounding boxes, IoU, fold, and flags).
- [patient_manifest.csv](file:///d:/MTech%20CSE/Internships/BrainyBeam/Project/manifests/patient_manifest.csv) — 233-row patient-level inventory.
- [exclusions.csv](file:///d:/MTech%20CSE/Internships/BrainyBeam/Project/manifests/exclusions.csv) — Formal hard-exclusion log (`0` records).
- [quality_flags.csv](file:///d:/MTech%20CSE/Internships/BrainyBeam/Project/manifests/quality_flags.csv) — Quality/resolution flag log (`15` records for `PID 108931`).
- [dataset_audit.json](file:///d:/MTech%20CSE/Internships/BrainyBeam/Project/reports/dataset_audit.json) — Machine-readable audit summary.
