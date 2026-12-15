import math
from collections.abc import Mapping, Sequence

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage import measure
from skimage.feature import local_binary_pattern

from preprocessing import ImagePreprocessor


class FeatureExtractor:
    """Extract object-level features and aggregate them per patient."""

    METRICS = (
        "area",
        "perimeter",
        "circularity",
        "solidity",
        "aspect_ratio",
        "eccentricity",
    )
    COLOR_TEXTURE_METRICS = (
        "blue_mean",
        "green_mean",
        "red_mean",
        "blue_std",
        "green_std",
        "red_std",
        "hematoxylin_mean",
        "hematoxylin_std",
        "eosin_mean",
        "eosin_std",
        "he_ratio",
        "halo_eosin_mean",
        "halo_hematoxylin_mean",
        "halo_he_ratio",
        *(f"lbp_{index}" for index in range(10)),
        *(
            f"dtcwt_s{scale}_o{orientation}"
            for scale in range(1, 4)
            for orientation in range(6)
        ),
        *(f"dtcwt_mag_s{scale}" for scale in range(1, 4)),
        *(f"dtcwt_aniso_s{scale}" for scale in range(1, 4)),
        "loe",
        "loe_mean",
        "loe_std",
        "mfs_alpha_min",
        "mfs_alpha_max",
        "mfs_width",
        "mfs_f_max",
    )
    TOPOLOGY_METRICS = ("nn_dist_1", "nn_dist_5", "local_density_r60")
    BURDEN_FEATURES = (
        "object_count",
        "total_object_area",
        "object_density_per_megapixel",
        "tissue_fraction",
        "valid_tissue_fraction",
        "nuclei_to_tissue_ratio",
        "true_object_density_per_megapixel",
    )
    NUCLEAR_FEATURES = (
        "nuclear_density_per_mm2",
        "nuclear_eccentricity_median",
        "nuclear_size_variability",
    )
    STATISTICS = ("mean", "std", "min", "max", "p90")
    DISTRIBUTION_STATISTICS = (
        "median",
        "p25",
        "p75",
        "iqr",
        "cv",
        "iqr_ratio",
    )

    FEATURE_GROUPS = (
        "morphology",
        "distribution",
        "color_texture",
        "topology",
        "burden",
        "nuclear",
        "image_level",
    )

    def __init__(
        self,
        feature_selection: Mapping[str, bool] | None = None,
        pixel_size_um: float = 0.5,
    ) -> None:
        self.feature_groups = self.FEATURE_GROUPS
        self.feature_selection = dict(feature_selection or {})
        if (
            not isinstance(pixel_size_um, (int, float))
            or isinstance(pixel_size_um, bool)
            or not math.isfinite(pixel_size_um)
            or pixel_size_um <= 0
        ):
            raise ValueError("pixel_size_um must be a positive finite number.")
        self.pixel_size_um = float(pixel_size_um)
        if any(not isinstance(enabled, bool) for enabled in self.feature_selection.values()):
            raise ValueError("Feature selection values must be True or False.")
        available_features = set(self._all_feature_names())
        unknown_features = set(self.feature_selection).difference(available_features)
        if unknown_features:
            raise ValueError(
                "Unknown feature names: " + ", ".join(sorted(unknown_features))
            )
        self._selected_features = set(self.feature_names())
        self._required_object_metrics = self._get_required_object_metrics()
        if "circularity" in self._required_object_metrics:
            self._required_object_metrics.update(("area", "perimeter"))
        self.requires_color_texture = bool(
            self._required_object_metrics.intersection(self.COLOR_TEXTURE_METRICS)
        )
        self.requires_hematoxylin = bool(
            self._required_object_metrics.intersection(
                (
                    "hematoxylin_mean",
                    "hematoxylin_std",
                    "eosin_mean",
                    "eosin_std",
                    "he_ratio",
                    "halo_eosin_mean",
                    "halo_hematoxylin_mean",
                    "halo_he_ratio",
                )
            )
        )
        self._required_halo_metrics = tuple(
            metric
            for metric in (
                "halo_eosin_mean",
                "halo_hematoxylin_mean",
                "halo_he_ratio",
            )
            if metric in self._required_object_metrics
        )
        self._required_topology_metrics = tuple(
            metric
            for metric in self.TOPOLOGY_METRICS
            if metric in self._required_object_metrics
        )
        self.requires_topology = bool(self._required_topology_metrics)
        self._required_tissue_metrics = self._selected_features.intersection(
            (
                "valid_tissue_fraction",
                "nuclei_to_tissue_ratio",
                "true_object_density_per_megapixel",
                "nuclear_density_per_mm2",
            )
        )
        self.requires_tissue_mask = bool(
            self._required_tissue_metrics
            or "image_loe_spectrum_width" in self._selected_features
        )
        self._required_lbp_bins = tuple(
            index
            for index in range(10)
            if f"lbp_{index}" in self._required_object_metrics
        )
        self.requires_lbp = bool(self._required_lbp_bins)
        self._required_dtcwt_metrics = tuple(
            metric
            for metric in self.COLOR_TEXTURE_METRICS
            if metric.startswith("dtcwt_")
            and metric in self._required_object_metrics
        )
        self.requires_dtcwt = bool(self._required_dtcwt_metrics)
        self.requires_loe = bool(
            {"loe", "loe_mean", "loe_std"}.intersection(
                self._required_object_metrics
            )
        )
        self.requires_loe_map = bool(
            self.requires_loe
            or "image_loe_spectrum_width" in self._selected_features
        )
        self._required_mfs_metrics = tuple(
            metric
            for metric in ("mfs_alpha_min", "mfs_alpha_max", "mfs_width", "mfs_f_max")
            if metric in self._required_object_metrics
        )
        self.requires_mfs = bool(self._required_mfs_metrics)
        channels = {"blue": 0, "green": 1, "red": 2}
        self._required_color_channels = {
            channel_name: channel_index
            for channel_name, channel_index in channels.items()
            if any(
                f"{channel_name}_{statistic}" in self._required_object_metrics
                for statistic in ("mean", "std")
            )
        }
        self._single_feature_cache_requirements: dict[
            str, tuple[set[str], set[str]]
        ] | None = None

    def feature_names(self) -> list[str]:
        return [
            name
            for name in self._all_feature_names()
            if self.feature_selection.get(name, True)
        ]

    @classmethod
    def all_feature_names(cls) -> list[str]:
        """Return every feature name this extractor can produce."""
        return cls()._all_feature_names()

    def missing_feature_selection(
        self,
        cached_features: pd.DataFrame,
    ) -> dict[str, bool]:
        """Return selected output features whose cached inputs are incomplete."""
        if self._single_feature_cache_requirements is None:
            requirements: dict[str, tuple[set[str], set[str]]] = {}
            for feature in self._selected_features:
                single_feature_selection = {
                    name: name == feature for name in self.feature_selection
                }
                extractor = FeatureExtractor(
                    single_feature_selection,
                    pixel_size_um=self.pixel_size_um,
                )
                required_attributes = set(
                    extractor._selected_features.intersection(
                        self.NUCLEAR_FEATURES
                    )
                )
                if extractor.requires_tissue_mask:
                    required_attributes.add("valid_tissue_area")
                if "image_loe_spectrum_width" in extractor._selected_features:
                    required_attributes.add("image_loe_spectrum_width")
                requirements[feature] = (
                    set(extractor._required_object_metrics),
                    required_attributes,
                )
            self._single_feature_cache_requirements = requirements

        cached_columns = set(cached_features.columns)
        cached_attributes = set(cached_features.attrs)
        missing_features = {
            feature
            for feature, (required_columns, required_attributes)
            in self._single_feature_cache_requirements.items()
            if not required_columns.issubset(cached_columns)
            or not required_attributes.issubset(cached_attributes)
        }
        return {
            name: name in missing_features for name in self.feature_selection
        }

    def _all_feature_names(self) -> list[str]:
        names: list[str] = []
        if "morphology" in self.feature_groups:
            names.extend(self._summary_names(self.METRICS, self.STATISTICS))
        if "distribution" in self.feature_groups:
            names.extend(
                self._summary_names(self.METRICS, self.DISTRIBUTION_STATISTICS)
            )
        if "color_texture" in self.feature_groups:
            names.extend(
                self._summary_names(self.COLOR_TEXTURE_METRICS, self.STATISTICS)
            )
        if "topology" in self.feature_groups:
            names.extend(self._summary_names(self.TOPOLOGY_METRICS, self.STATISTICS))
        if "burden" in self.feature_groups:
            names.extend(self.BURDEN_FEATURES)
        if "nuclear" in self.feature_groups:
            names.extend(self.NUCLEAR_FEATURES)
        if "image_level" in self.feature_groups:
            image_metrics = list(self.METRICS)
            if "color_texture" in self.feature_groups:
                image_metrics.extend(self.COLOR_TEXTURE_METRICS)
            if "topology" in self.feature_groups:
                image_metrics.extend(self.TOPOLOGY_METRICS)
            names.extend(
                self._summary_names(
                    [f"image_{metric}" for metric in image_metrics]
                    + ["objects_per_image", "object_area_per_image"],
                    self.STATISTICS,
                )
            )
            names.append("image_loe_spectrum_width")
        return names

    @staticmethod
    def _summary_names(metrics: Sequence[str], statistics: Sequence[str]) -> list[str]:
        return [
            f"{metric}_{statistic}"
            for metric in metrics
            for statistic in statistics
        ]

    @staticmethod
    def _statistics(
        values: np.ndarray,
        statistics: Sequence[str] = STATISTICS,
    ) -> dict[str, float]:
        if values.size == 0:
            return dict.fromkeys(statistics, 0.0)
        summary: dict[str, float] = {}
        if "mean" in statistics:
            summary["mean"] = float(values.mean())
        if "std" in statistics:
            summary["std"] = float(values.std())
        if "min" in statistics:
            summary["min"] = float(values.min())
        if "max" in statistics:
            summary["max"] = float(values.max())
        if "p90" in statistics:
            summary["p90"] = float(np.percentile(values, 90))
        return summary

    @staticmethod
    def _distribution_statistics(
        values: np.ndarray,
        statistics: Sequence[str],
    ) -> dict[str, float]:
        if values.size == 0:
            return dict.fromkeys(statistics, 0.0)
        summary: dict[str, float] = {}
        if "median" in statistics:
            summary["median"] = float(np.median(values))
        percentiles: dict[int, float] = {}
        if {"p25", "p75", "iqr", "iqr_ratio"}.intersection(statistics):
            requested = sorted(
                percentile
                for percentile, name in ((25, "p25"), (75, "p75"))
                if name in statistics
                or "iqr" in statistics
                or "iqr_ratio" in statistics
            )
            values_at_percentiles = np.percentile(values, requested)
            percentiles = dict(zip(requested, values_at_percentiles))
        if "p25" in statistics:
            summary["p25"] = float(percentiles[25])
        if "p75" in statistics:
            summary["p75"] = float(percentiles[75])
        if "iqr" in statistics:
            summary["iqr"] = float(percentiles[75] - percentiles[25])
        if "cv" in statistics:
            mean = float(values.mean())
            summary["cv"] = float(values.std() / (abs(mean) + 1e-8))
        if "iqr_ratio" in statistics:
            median = float(np.median(values))
            summary["iqr_ratio"] = float(
                (percentiles[75] - percentiles[25]) / (abs(median) + 1e-8)
            )
        return summary

    def _get_required_object_metrics(self) -> set[str]:
        selected = self._selected_features
        metrics: set[str] = set()
        for metric in (
            *self.METRICS,
            *self.COLOR_TEXTURE_METRICS,
            *self.TOPOLOGY_METRICS,
        ):
            if any(
                f"{metric}_{statistic}" in selected
                or f"image_{metric}_{statistic}" in selected
                for statistic in (*self.STATISTICS, *self.DISTRIBUTION_STATISTICS)
            ):
                metrics.add(metric)
        required_metrics = set(metrics)
        if {
            "total_object_area",
            "tissue_fraction",
            "nuclei_to_tissue_ratio",
        }.intersection(selected) or any(
            f"object_area_per_image_{statistic}" in selected
            for statistic in self.STATISTICS
        ):
            required_metrics.add("area")
        if "true_object_density_per_megapixel" in selected:
            required_metrics.update(("area",))
        return required_metrics

    def _selected_statistics(
        self,
        feature: str,
        statistics: Sequence[str],
    ) -> list[str]:
        return [
            statistic
            for statistic in statistics
            if f"{feature}_{statistic}" in self._selected_features
        ]

    @staticmethod
    def _dtcwt_maps(
        grayscale: np.ndarray,
        metrics: Sequence[str],
    ) -> dict[str, np.ndarray]:
        from dtcwt import Transform2d

        height, width = grayscale.shape
        pad_height = max(0, 8 - height)
        pad_width = max(0, 8 - width)
        padded = np.pad(
            grayscale.astype(np.float32) / 255.0,
            ((0, pad_height), (0, pad_width)),
            mode="edge",
        )
        coefficients = Transform2d(
            biort="near_sym_b",
            qshift="qshift_b",
        ).forward(padded, nlevels=3)
        maps: dict[str, np.ndarray] = {}
        for scale, highpass in enumerate(coefficients.highpasses, start=1):
            orientation_maps: list[np.ndarray] = []
            for orientation in range(6):
                metric = f"dtcwt_s{scale}_o{orientation}"
                magnitude = cv2.resize(
                    np.abs(highpass[:, :, orientation]).astype(np.float32),
                    (width, height),
                    interpolation=cv2.INTER_LINEAR,
                )
                orientation_maps.append(magnitude)
                if metric in metrics:
                    maps[metric] = np.square(magnitude)
            magnitude_metric = f"dtcwt_mag_s{scale}"
            anisotropy_metric = f"dtcwt_aniso_s{scale}"
            if magnitude_metric in metrics or anisotropy_metric in metrics:
                directional = np.stack(orientation_maps)
                mean_magnitude = directional.mean(axis=0)
                if magnitude_metric in metrics:
                    maps[magnitude_metric] = mean_magnitude
                if anisotropy_metric in metrics:
                    maps[anisotropy_metric] = directional.std(axis=0) / (
                        mean_magnitude + 1e-8
                    )
        return maps

    @staticmethod
    def _local_oscillation_exponent(grayscale: np.ndarray) -> np.ndarray:
        """Return a pixel-wise Local Oscillation Exponent map.

        The map is a morphological box-counting slope: for each pixel, the
        regression slope of log(local intensity range) over window sizes
        3/5/9/17 px against log window size.
        """
        image = grayscale.astype(np.float32)
        radii = (1, 2, 4, 8)
        log_sizes = np.log(np.asarray([2 * radius + 1 for radius in radii]))
        centered_sizes = log_sizes - log_sizes.mean()
        ranges = np.stack(
            [
                ndimage.maximum_filter(image, size=2 * radius + 1)
                - ndimage.minimum_filter(image, size=2 * radius + 1)
                for radius in radii
            ],
            axis=0,
        )
        log_ranges = np.log(np.maximum(ranges, 1e-8))
        return (
            centered_sizes[:, None, None]
            * (log_ranges - log_ranges.mean(axis=0))
        ).sum(axis=0) / np.square(centered_sizes).sum()

    @staticmethod
    def _compute_tissue_mask(image: np.ndarray) -> np.ndarray:
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Expected a three-channel BGR image.")
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        return (hsv[:, :, 1] > 18) | (hsv[:, :, 2] < 225)

    @staticmethod
    def _topology_features(centroids: np.ndarray) -> dict[str, np.ndarray]:
        count = len(centroids)
        features: dict[str, np.ndarray] = {}
        if count < 2:
            features["nn_dist_1"] = np.zeros(count, dtype=float)
        else:
            distances = cKDTree(centroids).query(centroids, k=2)[0]
            features["nn_dist_1"] = distances[:, 1]
        if count < 6:
            features["nn_dist_5"] = np.zeros(count, dtype=float)
        else:
            distances = cKDTree(centroids).query(centroids, k=6)[0]
            features["nn_dist_5"] = distances[:, 5]
        if count:
            tree = cKDTree(centroids)
            features["local_density_r60"] = np.asarray(
                [len(neighbors) - 1 for neighbors in tree.query_ball_point(centroids, 60)],
                dtype=float,
            )
        else:
            features["local_density_r60"] = np.zeros(0, dtype=float)
        return features

    @staticmethod
    def _multifractal_spectrum(
        grayscale: np.ndarray,
        object_pixels: np.ndarray,
    ) -> dict[str, float]:
        """Summarize the box-counting spectrum of object grayscale intensities."""
        q_values = np.linspace(-2.0, 2.0, 9)
        patch = np.where(object_pixels, grayscale.astype(np.float64) + 1.0, 0.0)
        max_block_size = 8
        pad_height = (-patch.shape[0]) % max_block_size
        pad_width = (-patch.shape[1]) % max_block_size
        patch = np.pad(patch, ((0, pad_height), (0, pad_width)))

        log_scales: list[float] = []
        log_partition_functions: list[list[float]] = [[] for _ in q_values]
        for block_size in (1, 2, 4, 8):
            block_masses = patch.reshape(
                patch.shape[0] // block_size,
                block_size,
                patch.shape[1] // block_size,
                block_size,
            ).sum(axis=(1, 3))
            masses = block_masses[block_masses > 0]
            if masses.size == 0:
                continue
            probabilities = masses / masses.sum()
            log_scales.append(np.log(block_size / max(patch.shape)))
            for index, q_value in enumerate(q_values):
                partition = (
                    float(np.log(probabilities.size))
                    if q_value == 0
                    else float(np.log(np.sum(probabilities**q_value)))
                )
                log_partition_functions[index].append(partition)

        if len(log_scales) < 2:
            return {
                "mfs_alpha_min": 0.0,
                "mfs_alpha_max": 0.0,
                "mfs_width": 0.0,
                "mfs_f_max": 0.0,
            }

        tau_values = np.asarray(
            [
                np.polyfit(log_scales, partition_values, deg=1)[0]
                for partition_values in log_partition_functions
            ]
        )
        alpha_values = np.gradient(tau_values, q_values)
        spectrum = q_values * alpha_values - tau_values
        alpha_min = float(np.min(alpha_values))
        alpha_max = float(np.max(alpha_values))
        return {
            "mfs_alpha_min": alpha_min,
            "mfs_alpha_max": alpha_max,
            "mfs_width": alpha_max - alpha_min,
            "mfs_f_max": float(np.max(spectrum)),
        }

    def extract(
        self,
        masks: Sequence[np.ndarray] | np.ndarray,
        image: np.ndarray | None = None,
        hematoxylin: np.ndarray | None = None,
        eosin: np.ndarray | None = None,
    ) -> pd.DataFrame:
        """Return object-level measurements for one image's segmented masks."""
        if isinstance(masks, np.ndarray):
            object_masks = [masks]
        else:
            object_masks = masks
        if self.requires_color_texture and image is None:
            raise ValueError("Color and texture features require the source image.")
        if image is not None and (image.ndim != 3 or image.shape[2] != 3):
            raise ValueError("Expected a three-channel BGR image.")
        if hematoxylin is not None and (
            hematoxylin.ndim != 2
            or image is None
            or hematoxylin.shape != image.shape[:2]
        ):
            raise ValueError("Hematoxylin channel must match the image dimensions.")
        if eosin is not None and (
            eosin.ndim != 2 or image is None or eosin.shape != image.shape[:2]
        ):
            raise ValueError("Eosin channel must match the image dimensions.")

        lbp_image = None
        grayscale = None
        dtcwt_maps: dict[str, np.ndarray] = {}
        loe_map = None
        tissue_mask = None
        if self.requires_tissue_mask and image is None:
            raise ValueError("Tissue-burden features require the source image.")
        if image is not None and self.requires_tissue_mask:
            tissue_mask = self._compute_tissue_mask(image)
        if image is not None and (
            self.requires_color_texture or self.requires_loe_map
        ):
            if self.requires_hematoxylin and (
                hematoxylin is None or eosin is None
            ):
                extracted_hematoxylin, extracted_eosin = (
                    ImagePreprocessor.deconvolve_stains(image)
                )
                if hematoxylin is None:
                    hematoxylin = extracted_hematoxylin
                if eosin is None:
                    eosin = extracted_eosin
            if (
                self.requires_lbp
                or self.requires_dtcwt
                or self.requires_mfs
                or self.requires_loe_map
            ):
                grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            if self.requires_lbp:
                assert grayscale is not None
                lbp_image = local_binary_pattern(
                    grayscale,
                    P=8,
                    R=1,
                    method="uniform",
                )
            if self.requires_dtcwt:
                assert grayscale is not None
                dtcwt_maps = self._dtcwt_maps(
                    grayscale,
                    self._required_dtcwt_metrics,
                )
            if self.requires_loe_map:
                assert grayscale is not None
                loe_map = self._local_oscillation_exponent(grayscale)

        all_object_mask = np.zeros(
            image.shape[:2] if image is not None else object_masks[0].shape,
            dtype=bool,
        ) if object_masks else None
        regions: list[measure._regionprops.RegionProperties] = []
        if all_object_mask is not None:
            for mask in object_masks:
                mask_array = np.asarray(mask)
                if mask_array.ndim != 2:
                    raise ValueError("Each object mask must be a two-dimensional array.")
                if image is not None and mask_array.shape != image.shape[:2]:
                    raise ValueError(
                        "Object masks must have the same dimensions as the image."
                    )
                binary_mask = mask_array > 0
                all_object_mask |= binary_mask
                regions.extend(
                    measure.regionprops(measure.label(binary_mask, connectivity=2))
                )

        topology_values: dict[str, np.ndarray] = {}
        if self.requires_topology:
            centroids = np.asarray([region.centroid for region in regions], dtype=float)
            topology_values = self._topology_features(centroids)
        rows: list[dict[str, float]] = []
        for region_index, region in enumerate(regions):
            row: dict[str, float] = {}
            if "area" in self._required_object_metrics:
                row["area"] = float(region.area)
            if "perimeter" in self._required_object_metrics:
                row["perimeter"] = float(region.perimeter)
            if "circularity" in self._required_object_metrics:
                perimeter = row["perimeter"]
                row["circularity"] = (
                    float(4.0 * np.pi * row["area"] / perimeter**2)
                    if perimeter > 0
                    else 0.0
                )
            if "solidity" in self._required_object_metrics:
                row["solidity"] = float(region.solidity)
            if "aspect_ratio" in self._required_object_metrics:
                minor_axis = float(region.axis_minor_length)
                row["aspect_ratio"] = (
                    float(region.axis_major_length / minor_axis)
                    if minor_axis > 0
                    else 1.0
                )
            if "eccentricity" in self._required_object_metrics:
                row["eccentricity"] = float(region.eccentricity)
            if self.requires_topology:
                for metric in self._required_topology_metrics:
                    row[metric] = float(topology_values[metric][region_index])
            if self.requires_color_texture and image is not None:
                object_pixels = region.image
                row_slice, column_slice = region.slice
                if self._required_color_channels:
                    color_pixels = image[row_slice, column_slice][object_pixels]
                    for channel_name, channel_index in (
                        self._required_color_channels.items()
                    ):
                        channel_values = color_pixels[:, channel_index].astype(float)
                        if f"{channel_name}_mean" in self._required_object_metrics:
                            row[f"{channel_name}_mean"] = float(channel_values.mean())
                        if f"{channel_name}_std" in self._required_object_metrics:
                            row[f"{channel_name}_std"] = float(channel_values.std())

                if self.requires_hematoxylin:
                    assert hematoxylin is not None
                    assert eosin is not None
                    hematoxylin_values = hematoxylin[
                        row_slice, column_slice
                    ][object_pixels]
                    eosin_values = eosin[row_slice, column_slice][object_pixels]
                    hematoxylin_mean = float(hematoxylin_values.mean())
                    eosin_mean = float(eosin_values.mean())
                    if "hematoxylin_mean" in self._required_object_metrics:
                        row["hematoxylin_mean"] = hematoxylin_mean
                    if "hematoxylin_std" in self._required_object_metrics:
                        row["hematoxylin_std"] = float(hematoxylin_values.std())
                    if "eosin_mean" in self._required_object_metrics:
                        row["eosin_mean"] = eosin_mean
                    if "eosin_std" in self._required_object_metrics:
                        row["eosin_std"] = float(eosin_values.std())
                    if "he_ratio" in self._required_object_metrics:
                        row["he_ratio"] = hematoxylin_mean / (eosin_mean + 1e-6)

                if self._required_halo_metrics:
                    assert image is not None
                    assert hematoxylin is not None
                    assert eosin is not None
                    assert all_object_mask is not None
                    image_height, image_width = image.shape[:2]
                    row_start, column_start, row_end, column_end = (
                        max(region.slice[0].start - 6, 0),
                        max(region.slice[1].start - 6, 0),
                        min(region.slice[0].stop + 6, image_height),
                        min(region.slice[1].stop + 6, image_width),
                    )
                    object_crop = np.zeros(
                        (row_end - row_start, column_end - column_start),
                        dtype=np.uint8,
                    )
                    object_crop[
                        region.slice[0].start - row_start : region.slice[0].stop
                        - row_start,
                        region.slice[1].start - column_start : region.slice[1].stop
                        - column_start,
                    ] = region.image
                    kernel = cv2.getStructuringElement(
                        cv2.MORPH_ELLIPSE,
                        (13, 13),
                    )
                    dilated = cv2.dilate(object_crop, kernel) > 0
                    other_objects = all_object_mask[
                        row_start:row_end, column_start:column_end
                    ]
                    halo = dilated & ~other_objects
                    hematoxylin_halo = hematoxylin[
                        row_start:row_end, column_start:column_end
                    ][halo]
                    eosin_halo = eosin[row_start:row_end, column_start:column_end][
                        halo
                    ]
                    halo_hematoxylin_mean = (
                        float(hematoxylin_halo.mean()) if halo.any() else 0.0
                    )
                    halo_eosin_mean = float(eosin_halo.mean()) if halo.any() else 0.0
                    if "halo_eosin_mean" in self._required_halo_metrics:
                        row["halo_eosin_mean"] = halo_eosin_mean
                    if "halo_hematoxylin_mean" in self._required_halo_metrics:
                        row["halo_hematoxylin_mean"] = halo_hematoxylin_mean
                    if "halo_he_ratio" in self._required_halo_metrics:
                        row["halo_he_ratio"] = halo_hematoxylin_mean / (
                            halo_eosin_mean + 1e-6
                        )

                if self.requires_lbp:
                    assert lbp_image is not None
                    lbp_values = lbp_image[row_slice, column_slice][object_pixels].astype(
                        np.intp
                    )
                    counts = np.bincount(lbp_values, minlength=10)
                    for index in self._required_lbp_bins:
                        row[f"lbp_{index}"] = float(counts[index] / len(lbp_values))

                if self.requires_dtcwt:
                    for metric in self._required_dtcwt_metrics:
                        wavelet_values = dtcwt_maps[metric][
                            row_slice, column_slice
                        ][object_pixels]
                        row[metric] = float(wavelet_values.mean())

                if self.requires_loe:
                    assert loe_map is not None
                    object_loe = loe_map[row_slice, column_slice][object_pixels]
                    if "loe" in self._required_object_metrics:
                        row["loe"] = float(object_loe.mean())
                    if "loe_mean" in self._required_object_metrics:
                        row["loe_mean"] = float(object_loe.mean())
                    if "loe_std" in self._required_object_metrics:
                        row["loe_std"] = float(object_loe.std())

                if self.requires_mfs:
                    assert grayscale is not None
                    spectrum = self._multifractal_spectrum(
                        grayscale[row_slice, column_slice],
                        object_pixels,
                    )
                    row.update(
                        {
                            metric: value
                            for metric, value in spectrum.items()
                            if metric in self._required_mfs_metrics
                        }
                    )
            rows.append(row)

        columns = [
            metric
            for metric in (
                *self.METRICS,
                *self.COLOR_TEXTURE_METRICS,
                *self.TOPOLOGY_METRICS,
            )
            if metric in self._required_object_metrics
        ]
        result = pd.DataFrame(
            rows,
            columns=columns,
            dtype=float,
            index=range(len(rows)),
        )
        if tissue_mask is not None:
            result.attrs["valid_tissue_area"] = int(np.count_nonzero(tissue_mask))
        if "nuclear_density_per_mm2" in self._selected_features:
            valid_tissue_area = (
                int(np.count_nonzero(tissue_mask)) if tissue_mask is not None else 0
            )
            tissue_area_mm2 = valid_tissue_area * (
                self.pixel_size_um / 1000
            ) ** 2
            result.attrs["nuclear_density_per_mm2"] = (
                len(regions) / tissue_area_mm2 if tissue_area_mm2 > 0 else 0.0
            )
        if "nuclear_eccentricity_median" in self._selected_features:
            result.attrs["nuclear_eccentricity_median"] = (
                float(np.median([region.eccentricity for region in regions]))
                if regions
                else 0.0
            )
        if "nuclear_size_variability" in self._selected_features:
            areas = np.asarray([region.area for region in regions], dtype=float)
            median_area = float(np.median(areas)) if areas.size else 0.0
            result.attrs["nuclear_size_variability"] = (
                float(
                    (np.percentile(areas, 75) - np.percentile(areas, 25))
                    / median_area
                )
                if median_area > 0
                else 0.0
            )
        if "image_loe_spectrum_width" in self._selected_features:
            assert loe_map is not None
            assert tissue_mask is not None
            tissue_loe = loe_map[tissue_mask]
            result.attrs["image_loe_spectrum_width"] = (
                float(np.percentile(tissue_loe, 90) - np.percentile(tissue_loe, 10))
                if tissue_loe.size
                else 0.0
            )
        return result

    def aggregate_patient_features(
        self,
        patient_objects: Mapping[str, Sequence[pd.DataFrame]],
        patient_labels: Mapping[str, int],
        patient_image_areas: Mapping[str, Sequence[int]] | None = None,
    ) -> pd.DataFrame:
        """Aggregate per-image object features into one row per patient."""
        if set(patient_objects) != set(patient_labels):
            raise ValueError("Patient features and labels must have matching IDs.")
        if patient_image_areas is not None and set(patient_image_areas) != set(
            patient_objects
        ):
            raise ValueError("Patient image areas and features must have matching IDs.")

        rows: list[dict[str, str | int | float]] = []
        for patient_id, image_features in patient_objects.items():
            columns = [
                metric
                for metric in (
                    *self.METRICS,
                    *self.COLOR_TEXTURE_METRICS,
                    *self.TOPOLOGY_METRICS,
                )
                if metric in self._required_object_metrics
            ]
            frames = [frame.loc[:, columns] for frame in image_features]
            objects = (
                pd.concat(frames, ignore_index=True)
                if frames
                else pd.DataFrame(columns=columns, dtype=float)
            )
            row: dict[str, str | int | float] = {
                "patient_id": patient_id,
                "label": patient_labels[patient_id],
            }

            for metric in (
                *self.METRICS,
                *self.COLOR_TEXTURE_METRICS,
                *self.TOPOLOGY_METRICS,
            ):
                summary_statistics = self._selected_statistics(
                    metric,
                    self.STATISTICS,
                )
                if summary_statistics:
                    self._add_object_summaries(
                        row,
                        objects,
                        [metric],
                        summary_statistics,
                    )
                distribution_statistics = self._selected_statistics(
                    metric,
                    self.DISTRIBUTION_STATISTICS,
                )
                if distribution_statistics:
                    values = objects[metric].to_numpy(dtype=float)
                    summary = self._distribution_statistics(
                        values,
                        distribution_statistics,
                    )
                    row.update(
                        {
                            f"{metric}_{statistic}": value
                            for statistic, value in summary.items()
                        }
                    )

            for feature in self.NUCLEAR_FEATURES:
                if feature in self._selected_features:
                    tile_values = [
                        float(frame.attrs.get(feature, 0.0))
                        for frame in image_features
                    ]
                    row[feature] = float(np.mean(tile_values)) if tile_values else 0.0

            burden_features = self._selected_features.intersection(
                self.BURDEN_FEATURES
            )
            if burden_features:
                needs_object_count = bool(
                    {
                        "object_count",
                        "object_density_per_megapixel",
                        "true_object_density_per_megapixel",
                    }.intersection(burden_features)
                )
                object_count = len(objects) if needs_object_count else 0
                if needs_object_count and "object_count" in burden_features:
                    row["object_count"] = object_count
                needs_total_image_area = bool(
                    {
                        "object_density_per_megapixel",
                        "tissue_fraction",
                        "valid_tissue_fraction",
                    }.intersection(burden_features)
                )
                total_image_area = (
                    sum(patient_image_areas[patient_id])
                    if needs_total_image_area and patient_image_areas is not None
                    else 0
                )
                if "object_density_per_megapixel" in burden_features:
                    row["object_density_per_megapixel"] = (
                        object_count / (total_image_area / 1_000_000)
                        if total_image_area > 0
                        else 0.0
                    )
                if {"total_object_area", "tissue_fraction"}.intersection(
                    burden_features
                ):
                    total_object_area = float(objects["area"].sum())
                    if "total_object_area" in burden_features:
                        row["total_object_area"] = total_object_area
                    if "tissue_fraction" in burden_features:
                        row["tissue_fraction"] = (
                            total_object_area / total_image_area
                            if total_image_area > 0
                            else 0.0
                        )
                valid_tissue_area = sum(
                    int(frame.attrs.get("valid_tissue_area", 0))
                    for frame in image_features
                )
                if "valid_tissue_fraction" in burden_features:
                    row["valid_tissue_fraction"] = (
                        valid_tissue_area / total_image_area
                        if total_image_area > 0
                        else 0.0
                    )
                if "nuclei_to_tissue_ratio" in burden_features:
                    total_object_area = (
                        float(objects["area"].sum()) if len(objects) else 0.0
                    )
                    row["nuclei_to_tissue_ratio"] = (
                        total_object_area / valid_tissue_area
                        if valid_tissue_area > 0
                        else 0.0
                    )
                if "true_object_density_per_megapixel" in burden_features:
                    row["true_object_density_per_megapixel"] = (
                        object_count / (valid_tissue_area / 1_000_000)
                        if valid_tissue_area > 0
                        else 0.0
                    )
            if "image_loe_spectrum_width" in self._selected_features:
                widths = [
                    float(frame.attrs.get("image_loe_spectrum_width", 0.0))
                    for frame in image_features
                ]
                row["image_loe_spectrum_width"] = (
                    float(np.mean(widths)) if widths else 0.0
                )
            if any(
                name.startswith("image_")
                or name.startswith("objects_per_image_")
                or name.startswith("object_area_per_image_")
                for name in self._selected_features
            ):
                self._add_image_level_summaries(row, image_features)
            rows.append(row)

        aggregated = pd.DataFrame(
            rows,
            columns=["patient_id", "label", *self.feature_names()],
        )
        return aggregated

    @staticmethod
    def _add_object_summaries(
        row: dict[str, str | int | float],
        objects: pd.DataFrame,
        metrics: Sequence[str],
        statistics: Sequence[str],
    ) -> None:
        for metric in metrics:
            values = objects[metric].to_numpy(dtype=float)
            if set(statistics).intersection(FeatureExtractor.STATISTICS):
                summary = FeatureExtractor._statistics(values, statistics)
            else:
                summary = FeatureExtractor._distribution_statistics(
                    values,
                    statistics,
                )
            row.update(
                {
                    f"{metric}_{statistic}": summary[statistic]
                    for statistic in statistics
                }
            )

    def _add_image_level_summaries(
        self,
        row: dict[str, str | int | float],
        image_features: Sequence[pd.DataFrame],
    ) -> None:
        image_metric_statistics = {
            metric: self._selected_statistics(
                f"image_{metric}",
                self.STATISTICS,
            )
            for metric in (
                *self.METRICS,
                *self.COLOR_TEXTURE_METRICS,
                *self.TOPOLOGY_METRICS,
            )
        }
        image_metric_statistics = {
            metric: statistics
            for metric, statistics in image_metric_statistics.items()
            if statistics
        }
        objects_statistics = self._selected_statistics(
            "objects_per_image",
            self.STATISTICS,
        )
        object_area_statistics = self._selected_statistics(
            "object_area_per_image",
            self.STATISTICS,
        )
        per_image_values: dict[str, list[float]] = {
            **{f"image_{metric}": [] for metric in image_metric_statistics},
        }
        if objects_statistics:
            per_image_values["objects_per_image"] = []
        if object_area_statistics:
            per_image_values["object_area_per_image"] = []
        for objects in image_features:
            if objects_statistics:
                per_image_values["objects_per_image"].append(float(len(objects)))
            if object_area_statistics:
                per_image_values["object_area_per_image"].append(
                    float(objects["area"].sum()) if len(objects) else 0.0
                )
            for metric in image_metric_statistics:
                per_image_values[f"image_{metric}"].append(
                    float(objects[metric].mean()) if len(objects) else 0.0
                )
        for metric, image_values in per_image_values.items():
            statistics = (
                image_metric_statistics[metric.removeprefix("image_")]
                if metric.startswith("image_")
                else (
                    objects_statistics
                    if metric == "objects_per_image"
                    else object_area_statistics
                )
            )
            summary = FeatureExtractor._statistics(
                np.asarray(image_values),
                statistics,
            )
            row.update(
                {
                    f"{metric}_{statistic}": value
                    for statistic, value in summary.items()
                }
            )
