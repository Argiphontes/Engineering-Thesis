import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


NormalizationMethod = Literal["none", "reinhard", "macenko"]
SegmentationMethod = Literal[
    "instanseg", "watershed", "otsu_thresholding", "canny"
]
SampleUnit = Literal["patient", "image"]
SampleWeightMode = Literal["equal", "balanced"]

_BASE_DIR = Path(__file__).resolve().parent


def _disabled_feature_selection() -> dict[str, bool]:
    """Catalog of every feature supported by FeatureExtractor, all disabled.

    Enable a feature by setting its name to True, e.g.
    ``config.feature_selection["area_mean"] = True``.
    """
    from features import FeatureExtractor

    return dict.fromkeys(FeatureExtractor.all_feature_names(), False)


@dataclass
class PipelineConfig:
    """All data and modeling options for one pipeline run."""

    # Dataset: one directory of images per class plus its label encoding.
    class_directories: dict[str, Path] = field(
        default_factory=lambda: {
            "LGITL": _BASE_DIR / "Datasets" / "LGITL_anonymised" / "LGITL_anonymised",
            "LPE": _BASE_DIR / "Datasets" / "LPE_anonymised" / "LPE_anonymised",
        }
    )
    class_label_mapping: dict[str, int] = field(
        default_factory=lambda: {"LGITL": 0, "LPE": 1}
    )
    patient_id_prefix_length: int = 3
    image_extensions: tuple[str, ...] = (
        ".png",
        ".jpg",
        ".jpeg",
        ".tif",
        ".tiff",
        ".bmp",
    )
    # "patient" aggregates images per patient; "image" trains per image.
    sample_unit: SampleUnit = "image"
    num_workers: int = 1

    # Preprocessing and stain normalization.
    normalization_method: NormalizationMethod = "none"
    reference_image_path: Path | None = None
    smoothing_kernel: tuple[int, int] = (3, 3)
    smoothing_sigma: float = 0.0
    reinhard_target_mean: tuple[float, float, float] = (180.0, 128.0, 128.0)
    reinhard_target_std: tuple[float, float, float] = (25.0, 8.0, 8.0)
    macenko_od_threshold: float = 0.15
    macenko_angle_percentiles: tuple[float, float] = (1.0, 99.0)
    pixel_size_um: float = 0.5

    # Segmentation of individual nuclei.
    segmentation_method: SegmentationMethod = "instanseg"
    contour_l_min: float = 20.0
    canny_thresholds: tuple[int, int] = (50, 150)
    watershed_foreground_ratio: float = 0.35
    watershed_min_distance: int = 10

    # Feature catalog: every supported feature, disabled by default.
    feature_selection: dict[str, bool] = field(
        default_factory=_disabled_feature_selection
    )

    # Classification models and grouped cross-validation.
    classification_models: list[str] = field(
        default_factory=lambda: ["LogisticRegression"]
    )
    sample_weight_mode: SampleWeightMode = "equal"
    n_splits: int = 5
    random_state: int = 67
    svm_kernel: str = "linear"
    random_forest_n_estimators: int = 200

    def __post_init__(self) -> None:
        normalized_weight_mode = (
            str(self.sample_weight_mode).casefold().replace("-", "_").replace(" ", "_")
        )
        if normalized_weight_mode not in {"equal", "balanced", "balanced_class", "class_balanced"}:
            raise ValueError(
                "sample_weight_mode must be 'equal' or 'balanced'."
            )
        self.sample_weight_mode = (
            "equal" if normalized_weight_mode == "equal" else "balanced"
        )
        self.class_directories = {
            name: Path(directory)
            for name, directory in self.class_directories.items()
        }
        if self.reference_image_path is not None:
            self.reference_image_path = Path(self.reference_image_path)
        self.classification_models = list(self.classification_models)
        if not self.class_directories:
            raise ValueError("class_directories must not be empty.")
        if set(self.class_directories) != set(self.class_label_mapping):
            raise ValueError(
                "class_label_mapping must contain exactly the configured class names."
            )
        if set(self.class_label_mapping.values()) != {0, 1}:
            raise ValueError("Class labels must map to 0 and 1.")
        if self.patient_id_prefix_length < 1:
            raise ValueError("patient_id_prefix_length must be positive.")
        if self.sample_unit not in {"patient", "image"}:
            raise ValueError("sample_unit must be 'patient' or 'image'.")
        if not isinstance(self.num_workers, int) or isinstance(self.num_workers, bool):
            raise ValueError("num_workers must be a positive integer.")
        if self.num_workers < 1:
            raise ValueError("num_workers must be a positive integer.")
        if self.normalization_method not in {"none", "reinhard", "macenko"}:
            raise ValueError(f"Unsupported normalization method: {self.normalization_method}")
        if (
            not isinstance(self.pixel_size_um, (int, float))
            or isinstance(self.pixel_size_um, bool)
            or not math.isfinite(self.pixel_size_um)
            or self.pixel_size_um <= 0
        ):
            raise ValueError("pixel_size_um must be a positive finite number.")
        if self.segmentation_method not in {
            "instanseg",
            "watershed",
            "otsu_thresholding",
            "canny",
        }:
            raise ValueError(f"Unsupported segmentation method: {self.segmentation_method}")
        if any(size <= 0 or size % 2 == 0 for size in self.smoothing_kernel):
            raise ValueError("Smoothing kernel dimensions must be positive odd numbers.")
        if self.contour_l_min < 0:
            raise ValueError("contour_l_min must be non-negative.")
        if not 0 < self.watershed_foreground_ratio <= 1:
            raise ValueError("watershed_foreground_ratio must be in (0, 1].")
        if self.watershed_min_distance < 1:
            raise ValueError("watershed_min_distance must be positive.")
        if self.random_forest_n_estimators < 1:
            raise ValueError("random_forest_n_estimators must be positive.")
        if self.n_splits < 2:
            raise ValueError("n_splits must be at least 2.")
        if not self.classification_models:
            raise ValueError("At least one classification model must be selected.")
        if any(not isinstance(enabled, bool) for enabled in self.feature_selection.values()):
            raise ValueError("Feature selection values must be True or False.")
