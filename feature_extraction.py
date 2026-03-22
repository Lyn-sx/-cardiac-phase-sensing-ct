"""
Feature extraction for cardiac phase classification.

Derives 9 physiologically motivated features from 5 primary chamber volumes
(myocardium, left atrium, right atrium, left ventricle, right ventricle)
as described in the paper's Methods section 2.3.
"""

from typing import Dict, List

import numpy as np

# Canonical feature ordering — must match classifier training
FEATURE_NAMES: List[str] = [
    "lv_volume",           # Left ventricular cavity volume
    "rv_volume",           # Right ventricular cavity volume
    "la_volume",           # Left atrial volume
    "ra_volume",           # Right atrial volume
    "myo_volume",          # Total myocardial volume
    "lv_cavity_ratio",     # LV cavity / (LV cavity + myocardium)
    "rv_lv_ratio",         # RV cavity / LV cavity
    "atrial_ventr_ratio",  # (LA + RA) / (LV + RV)
    "total_cardiac_volume", # Sum of all chambers + myocardium
]


def mm3_to_ml(volume_mm3: float) -> float:
    """Convert mm³ to mL (1 mL = 1000 mm³)."""
    return volume_mm3 / 1000.0


def extract_features(
    volumes_mm3: Dict[str, float],
    convert_to_ml: bool = True,
) -> Dict[str, float]:
    """
    Compute 9 physiologically motivated features from raw chamber volumes.

    Parameters
    ----------
    volumes_mm3 : dict
        Raw volumes in mm³ from segmentation module. Expected keys:
        'myocardium', 'left_atrium', 'right_atrium',
        'left_ventricle', 'right_ventricle'.
    convert_to_ml : bool
        If True, convert mm³ to mL before feature computation.

    Returns
    -------
    dict
        {feature_name: value} with keys matching FEATURE_NAMES ordering.
    """
    required = {"myocardium", "left_atrium", "right_atrium",
                "left_ventricle", "right_ventricle"}
    missing = required - set(volumes_mm3.keys())
    if missing:
        raise ValueError(f"Missing volume keys: {missing}")

    if convert_to_ml:
        myo = mm3_to_ml(volumes_mm3["myocardium"])
        la = mm3_to_ml(volumes_mm3["left_atrium"])
        ra = mm3_to_ml(volumes_mm3["right_atrium"])
        lv = mm3_to_ml(volumes_mm3["left_ventricle"])
        rv = mm3_to_ml(volumes_mm3["right_ventricle"])
    else:
        myo = volumes_mm3["myocardium"]
        la = volumes_mm3["left_atrium"]
        ra = volumes_mm3["right_atrium"]
        lv = volumes_mm3["left_ventricle"]
        rv = volumes_mm3["right_ventricle"]

    # Derived ratios (guard against division by zero)
    lv_plus_myo = lv + myo
    lv_cavity_ratio = lv / lv_plus_myo if lv_plus_myo > 0 else 0.0

    rv_lv_ratio = rv / lv if lv > 0 else 0.0

    ventr_sum = lv + rv
    atrial_ventr_ratio = (la + ra) / ventr_sum if ventr_sum > 0 else 0.0

    total_cardiac = myo + la + ra + lv + rv

    return {
        "lv_volume": lv,
        "rv_volume": rv,
        "la_volume": la,
        "ra_volume": ra,
        "myo_volume": myo,
        "lv_cavity_ratio": lv_cavity_ratio,
        "rv_lv_ratio": rv_lv_ratio,
        "atrial_ventr_ratio": atrial_ventr_ratio,
        "total_cardiac_volume": total_cardiac,
    }


def features_to_vector(features: Dict[str, float]) -> np.ndarray:
    """
    Convert feature dict to numpy array in canonical FEATURE_NAMES order.

    This ordering must match the classifier's training feature order.

    Parameters
    ----------
    features : dict
        Output of extract_features().

    Returns
    -------
    np.ndarray
        1-D array of shape (9,).
    """
    return np.array([features[name] for name in FEATURE_NAMES], dtype=np.float64)


def batch_extract(
    volumes_list: List[Dict[str, float]],
    convert_to_ml: bool = True,
) -> np.ndarray:
    """
    Extract features for a batch of scans.

    Parameters
    ----------
    volumes_list : list of dict
        Each dict contains raw chamber volumes from one scan.
    convert_to_ml : bool
        Convert mm³ to mL.

    Returns
    -------
    np.ndarray
        Feature matrix of shape (n_scans, 9).
    """
    vectors = []
    for vol in volumes_list:
        feats = extract_features(vol, convert_to_ml=convert_to_ml)
        vectors.append(features_to_vector(feats))
    return np.stack(vectors, axis=0)
