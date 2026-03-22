"""
Cardiac chamber segmentation using TotalSegmentator.

Runs TotalSegmentator (task: heartchambers_highres) on a NIfTI CT volume
and returns binary masks + volumes (mm³) for 5 cardiac structures:
  myocardium, left atrium, right atrium, left ventricle, right ventricle.
"""

import os
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Tuple

import nibabel as nib  # type: ignore[attr-defined]
import numpy as np


# TotalSegmentator label IDs for heartchambers_highres task
CARDIAC_LABELS = {
    "myocardium": "heart_myocardium",
    "left_atrium": "heart_atrium_left",
    "right_atrium": "heart_atrium_right",
    "left_ventricle": "heart_ventricle_left",
    "right_ventricle": "heart_ventricle_right",
}


def run_totalsegmentator(
    input_nifti: str,
    output_dir: str,
    task: str = "heartchambers_highres",
    device: str = "gpu",
) -> str:
    """
    Run TotalSegmentator on a NIfTI CT volume.

    Parameters
    ----------
    input_nifti : str
        Path to input NIfTI file (.nii or .nii.gz).
    output_dir : str
        Directory to store segmentation output.
    task : str
        TotalSegmentator task name.
    device : str
        'gpu' or 'cpu'.

    Returns
    -------
    str
        Path to the output segmentation directory.
    """
    os.makedirs(output_dir, exist_ok=True)
    cmd = [
        "TotalSegmentator",
        "-i", str(input_nifti),
        "-o", str(output_dir),
        "--task", task,
        "--device", device,
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return output_dir


def extract_binary_masks(
    seg_dir: str,
) -> Dict[str, np.ndarray]:
    """
    Load individual cardiac structure masks from TotalSegmentator output.

    TotalSegmentator heartchambers_highres outputs one NIfTI per structure.

    Parameters
    ----------
    seg_dir : str
        Path to TotalSegmentator output directory.

    Returns
    -------
    dict
        {structure_name: binary_mask_ndarray}
    """
    masks = {}
    seg_path = Path(seg_dir)
    for name, filename in CARDIAC_LABELS.items():
        nifti_path = seg_path / f"{filename}.nii.gz"
        if not nifti_path.exists():
            raise FileNotFoundError(
                f"Segmentation mask not found: {nifti_path}"
            )
        img = nib.load(str(nifti_path))
        mask = (img.get_fdata() > 0).astype(np.uint8)
        masks[name] = mask
    return masks


def compute_voxel_volume_mm3(nifti_path: str) -> float:
    """
    Compute single voxel volume in mm³ from NIfTI header spacing.

    Parameters
    ----------
    nifti_path : str
        Path to any NIfTI file from the same scan (for header info).

    Returns
    -------
    float
        Voxel volume in mm³.
    """
    img = nib.load(str(nifti_path))
    voxel_dims = img.header.get_zooms()[:3]
    return float(np.prod(voxel_dims))


def compute_chamber_volumes(
    masks: Dict[str, np.ndarray],
    voxel_volume_mm3: float,
) -> Dict[str, float]:
    """
    Compute absolute volume (mm³) for each cardiac structure.

    volume_mm3 = num_labeled_voxels * voxel_volume

    Parameters
    ----------
    masks : dict
        {structure_name: binary_mask_ndarray}
    voxel_volume_mm3 : float
        Volume of a single voxel in mm³.

    Returns
    -------
    dict
        {structure_name: volume_mm3}
    """
    volumes = {}
    for name, mask in masks.items():
        num_voxels = int(np.sum(mask > 0))
        volumes[name] = num_voxels * voxel_volume_mm3
    return volumes


def segment_and_quantify(
    input_nifti: str,
    output_dir: str = "",
    device: str = "gpu",
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    """
    End-to-end: run segmentation and compute chamber volumes.

    Parameters
    ----------
    input_nifti : str
        Path to input NIfTI CT volume.
    output_dir : str, optional
        Output directory for segmentation masks. If None, uses a temp dir.
    device : str
        'gpu' or 'cpu'.

    Returns
    -------
    masks : dict
        {structure_name: binary_mask_ndarray}
    volumes : dict
        {structure_name: volume_mm3}
    """
    if not output_dir:
        output_dir = tempfile.mkdtemp(prefix="cardiac_seg_")

    run_totalsegmentator(input_nifti, output_dir, device=device)
    masks = extract_binary_masks(output_dir)

    # Get voxel volume from any output mask (same geometry as input)
    first_mask_path = Path(output_dir) / f"{list(CARDIAC_LABELS.values())[0]}.nii.gz"
    voxel_vol = compute_voxel_volume_mm3(str(first_mask_path))

    volumes = compute_chamber_volumes(masks, voxel_vol)
    return masks, volumes


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Cardiac chamber segmentation from CT using TotalSegmentator"
    )
    parser.add_argument("input", help="Input NIfTI CT volume (.nii/.nii.gz)")
    parser.add_argument("-o", "--output", default=None, help="Output directory")
    parser.add_argument("--device", default="gpu", choices=["gpu", "cpu"])
    args = parser.parse_args()

    _, vols = segment_and_quantify(args.input, args.output, args.device)
    print("Cardiac chamber volumes (mm³):")
    for name, vol in vols.items():
        print(f"  {name}: {vol:.1f}")
