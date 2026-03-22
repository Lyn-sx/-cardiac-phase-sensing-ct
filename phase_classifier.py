"""
Cardiac phase classifier: ED (end-diastole) vs ES (end-systole).

Trains a logistic regression model on ECG-gated CCTA-derived features
and applies it to non-contrast chest CT scans to infer cardiac phase.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

from feature_extraction import FEATURE_NAMES, batch_extract, features_to_vector, extract_features


# Phase label encoding
PHASE_MAP = {"ED": 0, "ES": 1}
PHASE_INV = {0: "ED", 1: "ES"}
DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "phase_classifier.joblib")


class PhaseClassifier:
    """
    Logistic regression classifier for cardiac phase (ED vs ES).

    Trained on volume-derived features from ECG-gated CCTA with known
    cardiac phase labels. Applied to non-contrast chest CT features
    for phase inference.
    """

    def __init__(self) -> None:
        self.scaler: Optional[StandardScaler] = None
        self.model: Optional[LogisticRegression] = None
        self.feature_names: List[str] = FEATURE_NAMES
        self.is_fitted: bool = False

    def train(
        self,
        feature_matrix: np.ndarray,
        labels: np.ndarray,
        C_values: Optional[List[float]] = None,
        n_folds: int = 5,
        random_state: int = 42,
    ) -> Dict[str, float]:
        """
        Train the phase classifier with 5-fold CV for hyperparameter tuning.

        Parameters
        ----------
        feature_matrix : np.ndarray
            Shape (n_samples, 9). Feature vectors from CCTA scans.
        labels : np.ndarray
            Shape (n_samples,). 0=ED, 1=ES.
        C_values : list of float, optional
            Regularization strengths to search. Default: [0.01, 0.1, 1, 10, 100].
        n_folds : int
            Number of CV folds for hyperparameter tuning.
        random_state : int
            Random seed for reproducibility.

        Returns
        -------
        dict
            Training metrics: best_C, mean_cv_accuracy, std_cv_accuracy.
        """
        if C_values is None:
            C_values = [0.01, 0.1, 1.0, 10.0, 100.0]

        # Standardize features
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(feature_matrix)

        # Grid search over regularization strength via CV
        cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
        best_c = C_values[0]
        best_score = -1.0

        for c in C_values:
            lr = LogisticRegression(
                C=c, solver="lbfgs", max_iter=1000, random_state=random_state
            )
            scores = cross_val_score(lr, X_scaled, labels, cv=cv, scoring="accuracy")
            mean_score = float(np.mean(scores))
            if mean_score > best_score:
                best_score = mean_score
                best_c = c

        # Refit on full training data with best C
        self.model = LogisticRegression(
            C=best_c, solver="lbfgs", max_iter=1000, random_state=random_state
        )
        self.model.fit(X_scaled, labels)
        self.is_fitted = True

        # Final CV score with best C
        final_scores = cross_val_score(self.model, X_scaled, labels, cv=cv, scoring="accuracy")

        return {
            "best_C": best_c,
            "mean_cv_accuracy": float(np.mean(final_scores)),
            "std_cv_accuracy": float(np.std(final_scores)),
        }

    def predict(
        self, feature_vector: np.ndarray
    ) -> Tuple[str, float, float]:
        """
        Predict cardiac phase for a single scan.

        Parameters
        ----------
        feature_vector : np.ndarray
            Shape (9,) or (1, 9).

        Returns
        -------
        phase_label : str
            'ED' or 'ES'.
        p_ed : float
            Probability of end-diastole.
        p_es : float
            Probability of end-systole.
        """
        if not self.is_fitted:
            raise RuntimeError("Classifier not fitted. Call train() or load() first.")

        x = feature_vector.reshape(1, -1)
        x_scaled = self.scaler.transform(x)  # type: ignore[union-attr]
        proba = self.model.predict_proba(x_scaled)[0]  # type: ignore[union-attr]
        pred = int(self.model.predict(x_scaled)[0])  # type: ignore[union-attr]

        return PHASE_INV[pred], float(proba[0]), float(proba[1])

    def predict_batch(
        self, feature_matrix: np.ndarray
    ) -> pd.DataFrame:
        """
        Predict cardiac phase for multiple scans.

        Parameters
        ----------
        feature_matrix : np.ndarray
            Shape (n_samples, 9).

        Returns
        -------
        pd.DataFrame
            Columns: phase_label, P_ED, P_ES.
        """
        if not self.is_fitted:
            raise RuntimeError("Classifier not fitted. Call train() or load() first.")

        X_scaled = self.scaler.transform(feature_matrix)  # type: ignore[union-attr]
        probas = self.model.predict_proba(X_scaled)  # type: ignore[union-attr]
        preds = self.model.predict(X_scaled)  # type: ignore[union-attr]

        return pd.DataFrame({
            "phase_label": [PHASE_INV[int(p)] for p in preds],
            "P_ED": probas[:, 0],
            "P_ES": probas[:, 1],
        })

    def save(self, path: str = DEFAULT_MODEL_PATH) -> None:
        """Serialize classifier + scaler + feature ordering to joblib."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save unfitted classifier.")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        artifact = {
            "model": self.model,
            "scaler": self.scaler,
            "feature_names": self.feature_names,
        }
        joblib.dump(artifact, path)
        print(f"Model saved to {path}")

    def load(self, path: str = DEFAULT_MODEL_PATH) -> None:
        """Load serialized classifier."""
        artifact = joblib.load(path)
        self.model = artifact["model"]
        self.scaler = artifact["scaler"]
        self.feature_names = artifact["feature_names"]
        self.is_fitted = True
        print(f"Model loaded from {path}")


def prepare_ccta_training_data(
    ccta_volumes_list: List[Dict[str, float]],
    phase_labels: List[str],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Prepare CCTA data for classifier training.

    Parameters
    ----------
    ccta_volumes_list : list of dict
        Raw chamber volumes (mm³) for each CCTA scan.
    phase_labels : list of str
        'ED' or 'ES' for each scan.

    Returns
    -------
    X : np.ndarray, shape (n, 9)
    y : np.ndarray, shape (n,)
    """
    X = batch_extract(ccta_volumes_list, convert_to_ml=True)
    y = np.array([PHASE_MAP[label] for label in phase_labels], dtype=np.int32)
    return X, y


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train or infer cardiac phase classifier")
    sub = parser.add_subparsers(dest="command")

    # Train subcommand
    train_p = sub.add_parser("train", help="Train classifier from CCTA CSV")
    train_p.add_argument("csv", help="CSV with columns: myocardium,left_atrium,right_atrium,left_ventricle,right_ventricle,phase")
    train_p.add_argument("-o", "--output", default=DEFAULT_MODEL_PATH, help="Output model path")

    # Infer subcommand
    infer_p = sub.add_parser("infer", help="Infer phase from volumes")
    infer_p.add_argument("csv", help="CSV with volume columns (no phase column needed)")
    infer_p.add_argument("-m", "--model", default=DEFAULT_MODEL_PATH, help="Model path")
    infer_p.add_argument("-o", "--output", default="phase_results.csv", help="Output CSV")

    args = parser.parse_args()

    if args.command == "train":
        df = pd.read_csv(args.csv)
        vol_cols = ["myocardium", "left_atrium", "right_atrium", "left_ventricle", "right_ventricle"]
        records = df[vol_cols].to_dict(orient="records")  # type: ignore[call-overload]
        volumes_list: List[Dict[str, float]] = [
            {str(k): float(v) for k, v in rec.items()} for rec in records
        ]
        labels = df["phase"].tolist()

        X, y = prepare_ccta_training_data(volumes_list, labels)
        clf = PhaseClassifier()
        metrics = clf.train(X, y)
        print(f"Training complete: {metrics}")
        clf.save(args.output)

    elif args.command == "infer":
        df = pd.read_csv(args.csv)
        vol_cols = ["myocardium", "left_atrium", "right_atrium", "left_ventricle", "right_ventricle"]
        records_infer = df[vol_cols].to_dict(orient="records")  # type: ignore[call-overload]
        volumes_list_infer: List[Dict[str, float]] = [
            {str(k): float(v) for k, v in rec.items()} for rec in records_infer
        ]

        X = batch_extract(volumes_list_infer, convert_to_ml=True)
        clf = PhaseClassifier()
        clf.load(args.model)
        results = clf.predict_batch(X)

        out = pd.concat([df, results], axis=1)
        out.to_csv(args.output, index=False)
        print(f"Results saved to {args.output}")
