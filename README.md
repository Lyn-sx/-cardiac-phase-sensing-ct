# Cardiac Phase Sensing from Non-Contrast Chest CT

Fully automated cardiac phase classification and phase-specific chamber volumetry from routine non-contrast chest CT, as described in:

> **AI-Driven Cardiac Phase Sensing on Postoperative Chest CT for Predicting Delayed Extubation after Lung Transplantation**
>
> Shuangxiang Lin\*, Xiaodan Feng\*, Fei Zeng, Peipei Gu, Kexin Wang, Jiaxing Wu, Meijuan Lan†, Xinhong Wang†
>
> Department of Radiology & Nursing Department, The Second Affiliated Hospital, Zhejiang University School of Medicine

## Overview

This repository provides the core analysis pipeline for automated cardiac phase sensing on non-ECG-gated chest CT:

1. **Cardiac segmentation** — TotalSegmentator (heartchambers_highres) extracts binary masks for myocardium, left/right atrium, and left/right ventricle
2. **Feature extraction** — 9 physiologically motivated volume-derived features
3. **Phase classification** — Logistic regression classifier trained on ECG-gated CCTA to distinguish end-diastole (ED) from end-systole (ES)
4. **Phase-specific volumetry** — Chamber volumes labeled by cardiac phase for downstream clinical analysis

![Pipeline Overview](docs/pipeline_overview.png)

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/cardiac-phase-sensing-ct.git
cd cardiac-phase-sensing-ct
pip install -r requirements.txt
```

### Dependencies

- Python >= 3.9
- [TotalSegmentator](https://github.com/wasserth/TotalSegmentator) >= 2.0
- scikit-learn >= 1.3
- SimpleITK >= 2.3
- nibabel >= 5.0
- numpy, pandas, joblib

GPU is recommended for TotalSegmentator segmentation.

## Usage

### 1. Train the Phase Classifier (CCTA Reference Data)

Prepare a CSV file with columns: `myocardium`, `left_atrium`, `right_atrium`, `left_ventricle`, `right_ventricle` (volumes in mm³), and `phase` (ED or ES).

```bash
python phase_classifier.py train ccta_volumes.csv -o models/phase_classifier.joblib
```

### 2. Run the Full Pipeline

```bash
# Single NIfTI scan
python pipeline.py scan.nii.gz -o output/

# Multiple scans
python pipeline.py scan1.nii.gz scan2.nii.gz scan3.nii.gz -o output/

# DICOM input
python pipeline.py /path/to/dicom_series --dicom -o output/

# Use CPU (if no GPU available)
python pipeline.py scan.nii.gz --device cpu -o output/
```

### 3. Inference Only (Pre-extracted Volumes)

```bash
python phase_classifier.py infer volumes.csv -m models/phase_classifier.joblib -o results.csv
```

### Output

The pipeline produces a CSV file with the following columns:

| Column | Description |
|--------|-------------|
| `scan_id` | Input filename |
| `phase_label` | Predicted cardiac phase (ED or ES) |
| `P_ED` | Probability of end-diastole |
| `P_ES` | Probability of end-systole |
| `myocardium_ml` | Myocardial volume (mL) |
| `left_atrium_ml` | Left atrial volume (mL) |
| `right_atrium_ml` | Right atrial volume (mL) |
| `left_ventricle_ml` | Left ventricular volume (mL) |
| `right_ventricle_ml` | Right ventricular volume (mL) |

## Project Structure

```
cardiac-phase-sensing-ct/
├── segmentation.py          # TotalSegmentator cardiac segmentation interface
├── feature_extraction.py    # Volume-derived feature computation (9 features)
├── phase_classifier.py      # Logistic regression phase classifier (train/infer)
├── pipeline.py              # End-to-end pipeline (DICOM→NIfTI→seg→features→phase)
├── models/                  # Trained model storage
├── requirements.txt         # Python dependencies
├── LICENSE                  # Apache 2.0
└── README.md
```

## Features

The classifier uses 9 volume-derived features:

| Feature | Description |
|---------|-------------|
| `lv_volume` | Left ventricular cavity volume (mL) |
| `rv_volume` | Right ventricular cavity volume (mL) |
| `la_volume` | Left atrial volume (mL) |
| `ra_volume` | Right atrial volume (mL) |
| `myo_volume` | Total myocardial volume (mL) |
| `lv_cavity_ratio` | LV cavity / (LV cavity + myocardium) |
| `rv_lv_ratio` | RV / LV cavity volume ratio |
| `atrial_ventr_ratio` | (LA + RA) / (LV + RV) |
| `total_cardiac_volume` | Sum of all chambers + myocardium (mL) |

## Methods

The phase classifier was developed using 211 retrospectively ECG-gated CCTA datasets with known end-diastolic and end-systolic frames as reference labels. A logistic regression model was trained with 5-fold stratified cross-validation and L2 regularization. The trained model is then applied to non-contrast chest CT scans processed through the same segmentation and feature extraction pipeline.

For full methodological details, please refer to the paper.

## Data Availability

De-identified clinical data and imaging-derived feature tables are available from the corresponding author upon reasonable request, subject to institutional and regulatory restrictions.

## Citation

If you use this code in your research, please cite:

```bibtex
@article{lin2025cardiac,
  title={AI-Driven Cardiac Phase Sensing on Postoperative Chest CT for Predicting Delayed Extubation after Lung Transplantation},
  author={Lin, Shuangxiang and Feng, Xiaodan and Zeng, Fei and Gu, Peipei and Wang, Kexin and Wu, Jiaxing and Lan, Meijuan and Wang, Xinhong},
  journal={},
  year={2025}
}
```

## Acknowledgements

We thank the Lung Transplant Center of the Second Affiliated Hospital of Zhejiang University School of Medicine and all the donors for their generous acts.

This study was funded by the Medical Science and Technology Project of Zhejiang Province, China (Grant No. 2021KY1376) and the National Key Research and Development Program of China (Grant No. 2018YFE0198400).

## License

This project is licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.
