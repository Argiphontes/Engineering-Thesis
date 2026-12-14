import os
from collections.abc import Mapping
from pathlib import Path
from tempfile import gettempdir
from typing import Any

import cv2
import numpy as np
from filelock import FileLock
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.filters import threshold_otsu
from skimage.morphology import thin
from skimage.segmentation import watershed

from config import PipelineConfig
from preprocessing import ImagePreprocessor


class GlandSegmenter:
    def __init__(self, config: PipelineConfig | Mapping[str, Any]) -> None:
        self.config = config
        self._instanseg_model: Any | None = None

    def segment(
        self,
        image: np.ndarray,
        hematoxylin: np.ndarray | None = None,
    ) -> tuple[list[np.ndarray], np.ndarray]:
        """Return per-object binary masks and a BGR diagnostic image."""
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Expected a three-channel BGR image.")

        method = self._method()
        if method == "instanseg":
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            labels = self._get_instanseg_model().eval_small_image(
                rgb_image,
                pixel_size=self._setting("pixel_size_um", 0.25),
                target="nuclei",
                return_image_tensor=False,
            )
            masks = self._labels_to_masks(labels)
        elif method in {"watershed", "otsu_thresholding"}:
            if hematoxylin is None:
                hematoxylin, _ = ImagePreprocessor.deconvolve_stains(image)
            elif hematoxylin.shape != image.shape[:2]:
                raise ValueError("Hematoxylin channel must match the image dimensions.")
            binary = self._otsu_mask(hematoxylin)
            if method == "watershed":
                labels = self._watershed_labels(binary)
                masks = [
                    (labels == label).astype(np.uint8) * 255
                    for label in np.unique(labels)
                    if label > 0
                ]
            else:
                masks = self._component_masks(binary)
        else:
            masks = self._canny_masks(image)

        masks = self._filter_masks(masks)
        diagnostic = image.copy()
        contours = [
            contour
            for mask in masks
            for contour in self._mask_contours(mask)
        ]
        cv2.drawContours(diagnostic, contours, -1, (0, 0, 255), 2)
        return masks, diagnostic

    @staticmethod
    def combine_masks(masks: list[np.ndarray], shape: tuple[int, ...]) -> np.ndarray:
        combined = np.zeros(shape[:2], dtype=np.uint8)
        for mask in masks:
            combined = cv2.bitwise_or(combined, mask)
        return combined

    def _get_instanseg_model(self) -> Any:
        if self._instanseg_model is None:
            model_cache = os.environ.get("INSTANSEG_BIOIMAGEIO_PATH")
            if os.name == "nt" and model_cache is None:
                cache_parent = os.environ.get("LOCALAPPDATA", gettempdir())
                model_cache = str(
                    Path(cache_parent) / "InstanSeg" / "bioimageio_models"
                )
                if not model_cache.isascii():
                    raise ValueError(
                        "On Windows, InstanSeg model cache paths must contain "
                        "ASCII characters. Set INSTANSEG_BIOIMAGEIO_PATH to an "
                        "ASCII-only directory."
                    )
                os.environ["INSTANSEG_BIOIMAGEIO_PATH"] = model_cache
            elif (
                os.name == "nt"
                and model_cache is not None
                and not model_cache.isascii()
            ):
                raise ValueError(
                    "On Windows, INSTANSEG_BIOIMAGEIO_PATH must contain only "
                    "ASCII characters because TorchScript cannot load model "
                    "files from paths containing non-ASCII characters."
                )

            try:
                from instanseg import InstanSeg
            except ImportError as error:
                raise ImportError(
                    "InstanSeg is required for segmentation. Install dependencies "
                    "from requirements.txt (instanseg-torch)."
                ) from error
            model_lock = Path(gettempdir()) / "instanseg-brightfield_nuclei.lock"
            with FileLock(str(model_lock)):
                self._instanseg_model = InstanSeg(
                    "brightfield_nuclei",
                    verbosity=1,
                )
        return self._instanseg_model

    @staticmethod
    def _labels_to_masks(labels: Any) -> list[np.ndarray]:
        if hasattr(labels, "detach"):
            labels = labels.detach().cpu().numpy()
        label_array = np.asarray(labels)

        if label_array.ndim == 4:
            if label_array.shape[0] != 1 or label_array.shape[1] < 1:
                raise ValueError(
                    "InstanSeg output must contain one image and a nuclei channel."
                )
            label_array = label_array[0, 0]
        elif label_array.ndim == 3:
            if label_array.shape[0] < 1:
                raise ValueError("InstanSeg output has no nuclei channel.")
            label_array = label_array[0]
        elif label_array.ndim != 2:
            raise ValueError(
                "InstanSeg output must be a 2D label map or a batched label tensor."
            )

        if not np.issubdtype(label_array.dtype, np.number):
            raise ValueError("InstanSeg output labels must be numeric.")
        if not np.isfinite(label_array).all():
            raise ValueError("InstanSeg output contains non-finite labels.")

        return [
            (label_array == label).astype(np.uint8) * 255
            for label in np.unique(label_array)
            if label > 0
        ]

    def _setting(self, name: str, default: object) -> object:
        if isinstance(self.config, Mapping):
            return self.config.get(name, default)
        return getattr(self.config, name, default)

    def _method(self) -> str:
        configured = self._setting(
            "segmentation_method",
            self._setting("mode", "watershed"),
        )
        if not isinstance(configured, str):
            raise ValueError("segmentation_method must be a string.")
        method = {"A": "watershed", "B": "canny"}.get(configured, configured)
        if method not in {"instanseg", "watershed", "otsu_thresholding", "canny"}:
            raise ValueError(f"Unsupported segmentation method: {configured}")
        return method

    def _otsu_mask(self, hematoxylin: np.ndarray) -> np.ndarray:
        if not np.isfinite(hematoxylin).all():
            raise ValueError("Hematoxylin channel contains non-finite values.")
        if float(hematoxylin.max()) == float(hematoxylin.min()):
            return np.zeros(hematoxylin.shape, dtype=bool)
        return hematoxylin > threshold_otsu(hematoxylin)

    def _watershed_labels(self, binary: np.ndarray) -> np.ndarray:
        distance = ndi.distance_transform_edt(binary)
        if not np.any(distance):
            return np.zeros(binary.shape, dtype=np.int32)
        foreground_ratio = self._setting("watershed_foreground_ratio", 0.35)
        if not isinstance(foreground_ratio, (int, float)) or not 0 < foreground_ratio <= 1:
            raise ValueError("watershed_foreground_ratio must be in (0, 1].")
        min_distance = self._setting("watershed_min_distance", 10)
        if not isinstance(min_distance, int) or min_distance < 1:
            raise ValueError("watershed_min_distance must be a positive integer.")
        components, _ = ndi.label(binary)
        peaks = peak_local_max(
            distance,
            labels=components,
            min_distance=min_distance,
            exclude_border=False,
        )
        markers = np.zeros(binary.shape, dtype=np.int32)
        component_peaks = [
            (int(components[row, column]), float(distance[row, column]), row, column)
            for row, column in peaks
        ]
        component_maxima = {
            component: max(
                height
                for peak_component, height, _, _ in component_peaks
                if peak_component == component
            )
            for component, _, _, _ in component_peaks
        }
        marker = 1
        for component, height, row, column in component_peaks:
            if height < foreground_ratio * component_maxima[component]:
                continue
            markers[row, column] = marker
            marker += 1
        return watershed(-distance, markers, mask=binary)

    def _canny_masks(self, image: np.ndarray) -> list[np.ndarray]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        sigma = self._setting("smoothing_sigma", 0.0)
        if not isinstance(sigma, (int, float)) or sigma < 0:
            raise ValueError("smoothing_sigma must be non-negative.")
        blurred = cv2.GaussianBlur(gray, (3, 3), float(sigma))

        thresholds = self._setting("canny_thresholds", (50, 150))
        if (
            not isinstance(thresholds, (tuple, list))
            or len(thresholds) != 2
            or any(not isinstance(value, int) for value in thresholds)
        ):
            raise ValueError("canny_thresholds must be a pair of integers.")
        edges = cv2.Canny(blurred, *thresholds)
        dilated = cv2.dilate(edges, np.ones((3, 3), dtype=np.uint8), iterations=1)
        one_pixel_edges = thin(dilated > 0)
        return self._component_masks(one_pixel_edges)

    @staticmethod
    def _component_masks(binary: np.ndarray) -> list[np.ndarray]:
        contours, _ = cv2.findContours(
            binary.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        masks: list[np.ndarray] = []
        for contour in contours:
            mask = np.zeros(binary.shape, dtype=np.uint8)
            cv2.drawContours(mask, [contour], -1, 255, cv2.FILLED)
            masks.append(mask)
        return masks

    @staticmethod
    def _mask_contours(mask: np.ndarray) -> list[np.ndarray]:
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        return contours

    def _filter_masks(self, masks: list[np.ndarray]) -> list[np.ndarray]:
        minimum_perimeter = self._setting("contour_l_min", 20.0)
        if not isinstance(minimum_perimeter, (int, float)) or minimum_perimeter < 0:
            raise ValueError("contour_l_min must be non-negative.")
        return [
            mask
            for mask in masks
            if any(
                cv2.arcLength(contour, True) >= minimum_perimeter
                for contour in self._mask_contours(mask)
            )
        ]