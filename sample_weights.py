import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_sample_weight


def equal_sample_weights(length: int) -> np.ndarray:
    """Return unit weights, treating each row as one independent sample."""
    if length < 1:
        raise ValueError("Sample weights require at least one row.")
    return np.ones(length, dtype=float)


def balanced_patient_weights(
    labels: np.ndarray,
) -> np.ndarray:
    """Return normalized sklearn class-balanced weights for patient rows."""
    labels_array = np.asarray(labels)
    if labels_array.ndim != 1 or labels_array.size == 0:
        raise ValueError("Labels must be a non-empty one-dimensional array.")
    weights = compute_sample_weight("balanced", y=labels_array)
    weights *= labels_array.size / weights.sum()
    return weights


def sample_weights_for_training(
    labels: np.ndarray,
    mode: str = "equal",
) -> np.ndarray:
    """Build sample weights for a patient-level or image-level training set."""
    normalized_mode = str(mode).casefold().replace("-", "_").replace(" ", "_")
    if normalized_mode == "equal":
        return equal_sample_weights(len(labels))
    if normalized_mode in {"balanced", "balanced_class", "class_balanced"}:
        return balanced_patient_weights(labels)
    raise ValueError(
        "Unsupported sample_weight_mode "
        f"{mode!r}; choose 'equal' or 'balanced'."
    )


def patient_inverse_tile_weights(
    patient_ids: pd.Series,
    indices: np.ndarray | None = None,
) -> np.ndarray:
    """Deprecated compatibility helper for inverse-tile-count weighting.

    New patient-level workflows should use ``equal_sample_weights`` or
    ``balanced_patient_weights`` instead.
    """
    training_patient_ids = (
        patient_ids.iloc[indices].astype(str).reset_index(drop=True)
        if indices is not None
        else patient_ids.astype(str).reset_index(drop=True)
    )
    tile_counts = training_patient_ids.value_counts()
    weights = training_patient_ids.map(
        lambda patient_id: 1.0 / tile_counts.loc[patient_id]
    ).to_numpy(dtype=float, copy=True)

    weights *= len(weights) / weights.sum()
    return weights


def is_xgboost_model(model_name: str) -> bool:
    normalized_name = model_name.casefold().replace(" ", "").replace("_", "")
    return normalized_name in {"xgboost", "xgbclassifier"}
