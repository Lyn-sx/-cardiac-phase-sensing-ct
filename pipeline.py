"""
End-to-end cardiac phase sensing pipeline.

DICOM → NIfTI → TotalSegmentator segmentation → feature extraction
→ phase classification → phase-specific volumes CSV output.

Reproduces the core algorithm described in the paper:
  "AI-Driven Cardiac Phase Sensing on Postoperative Chest CT
   for Predicting Delayed Extubation after Lung Transplantation"
"""

import argparse
import os
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import SimpleITK as sitk

from segmentation import segment_and_quantify
from feature_extraction import (
    extract_features,
    features_to_vector,
    mm3_to_ml,
)
from phase_classifier import PhaseClassifier, DEFAULT_MODEL_PATH


# ---------------------------------------------------------------------------
# Step 1: DICOM to NIfTI conversion
# ---------------------------------------------------------------------------

def dicom_to_nifti(dicom_dir: str, output_path: str) -> str:
    """Convert a DICOM series to NIfTI format using SimpleITK."""
    reader = sitk.ImageSeriesReader()
    dicom_files = reader.GetGDCMSeriesFileNames(dicom_dir)
    if not dicom_files:
        raise FileNotFoundError(f"No DICOM series found in {dicom_dir}")
    reader.SetFileNames(dicom_files)
    image = reader.Execute()

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    sitk.WriteImage(image, output_path)
    print(f"DICOM → NIfTI: {output_path}")
    return output_path


# ---------------------------------------------------------------------------
# Single scan processing
# ---------------------------------------------------------------------------

def process_single_scan(
    input_path: str,
    seg_output_dir: str,
    classifier: PhaseClassifier,
    device: str = "gpu",
    is_dicom: bool = False,
) -> Dict:
    """Process one CT scan with the basic (9-feature) pipeline."""
    scan_id = Path(input_path).stem

    if is_dicom:
        nifti_path = os.path.join(seg_output_dir, f"{scan_id}.nii.gz")
        dicom_to_nifti(input_path, nifti_path)
    else:
        nifti_path = input_path

    masks, volumes_mm3 = segment_and_quantify(nifti_path, seg_output_dir, device=device)
    features = extract_features(volumes_mm3, convert_to_ml=True)
    feature_vec = features_to_vector(features)
    phase_label, p_ed, p_es = classifier.predict(feature_vec)

    volumes_ml = {k: mm3_to_ml(v) for k, v in volumes_mm3.items()}
    return {
        "scan_id": scan_id,
        "phase_label": phase_label,
        "P_ED": round(p_ed, 4),
        "P_ES": round(p_es, 4),
        "myocardium_ml": round(volumes_ml["myocardium"], 2),
        "left_atrium_ml": round(volumes_ml["left_atrium"], 2),
        "right_atrium_ml": round(volumes_ml["right_atrium"], 2),
        "left_ventricle_ml": round(volumes_ml["left_ventricle"], 2),
        "right_ventricle_ml": round(volumes_ml["right_ventricle"], 2),
    }


# ---------------------------------------------------------------------------
# Batch processing
# ---------------------------------------------------------------------------

def process_batch(
    input_paths: List[str],
    output_dir: str,
    model_path: str = DEFAULT_MODEL_PATH,
    device: str = "gpu",
    is_dicom: bool = False,
) -> pd.DataFrame:
    """
    Process multiple CT scans and output phase-specific volumes.

    Parameters
    ----------
    input_paths : list of str
        Paths to NIfTI files or DICOM directories.
    output_dir : str
        Base output directory.
    model_path : str
        Path to trained phase classifier joblib.
    device : str
        'gpu' or 'cpu'.
    is_dicom : bool
        If True, inputs are DICOM directories.

    Returns
    -------
    pd.DataFrame
        Results with phase labels and volumes for all scans.
    """
    classifier = PhaseClassifier()
    classifier.load(model_path)

    results = []
    for i, path in enumerate(input_paths):
        scan_name = Path(path).stem
        seg_dir = os.path.join(output_dir, "segmentations", scan_name)
        print(f"[{i+1}/{len(input_paths)}] Processing: {scan_name}")

        try:
            result = process_single_scan(
                path, seg_dir, classifier, device=device, is_dicom=is_dicom
            )
            results.append(result)
        except Exception as e:
            print(f"  ERROR: {e}")
            results.append({"scan_id": scan_name, "error": str(e)})

    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cardiac phase sensing pipeline for chest CT"
    )
    parser.add_argument(
        "input", nargs="+",
        help="Input NIfTI files (.nii/.nii.gz) or DICOM directories",
    )
    parser.add_argument(
        "-o", "--output-dir", default="output",
        help="Output directory (default: output/)",
    )
    parser.add_argument(
        "-m", "--model", default=DEFAULT_MODEL_PATH,
        help="Path to trained phase classifier (.joblib)",
    )
    parser.add_argument(
        "--device", default="gpu", choices=["gpu", "cpu"],
        help="Device for TotalSegmentator",
    )
    parser.add_argument(
        "--dicom", action="store_true",
        help="Inputs are DICOM directories (will convert to NIfTI first)",
    )
    parser.add_argument(
        "--csv", default="phase_volumes.csv",
        help="Output CSV filename (default: phase_volumes.csv)",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    df = process_batch(
        input_paths=args.input,
        output_dir=args.output_dir,
        model_path=args.model,
        device=args.device,
        is_dicom=args.dicom,
    )

    csv_path = os.path.join(args.output_dir, args.csv)
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
