from pathlib import Path

import cv2
import numpy as np
from skimage.color import hed_from_rgb, separate_stains
from skimage.util import img_as_float32

from config import PipelineConfig


class ImagePreprocessor:
    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self._reference_stains: tuple[np.ndarray, np.ndarray] | None = None
        if config.normalization_method == "macenko":
            if config.reference_image_path is None:
                raise ValueError("Macenko normalization requires reference_image_path.")
            reference = self._read_image(config.reference_image_path)
            self._reference_stains = self._estimate_stains(reference)

    def process(self, image_path: Path) -> np.ndarray:
        image = self._read_image(image_path)
        if self.config.normalization_method != "none":
            image = self.normalize_staining(
                image,
                method=self.config.normalization_method,
            )

        kernel = self.config.smoothing_kernel
        return cv2.GaussianBlur(image, kernel, self.config.smoothing_sigma)

    def normalize_staining(
        self,
        image: np.ndarray,
        method: str = "reinhard",
    ) -> np.ndarray:
        """Normalize an H&E image with Reinhard LAB or Macenko OD matching."""
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Expected a three-channel BGR image.")
        if method == "reinhard":
            return self._reinhard(image)
        if method == "macenko":
            if self._reference_stains is None:
                raise ValueError(
                    "Macenko normalization requires reference_image_path."
                )
            return self._macenko(image)
        raise ValueError(f"Unsupported stain-normalization method: {method}")

    @staticmethod
    def deconvolve_stains(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return hematoxylin and eosin concentrations from a BGR image."""
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Expected a three-channel BGR image.")
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        hed = separate_stains(img_as_float32(rgb), hed_from_rgb)
        return hed[:, :, 0], hed[:, :, 1]

    @staticmethod
    def _read_image(image_path: Path) -> np.ndarray:
        try:
            encoded_image = np.frombuffer(image_path.read_bytes(), dtype=np.uint8)
        except OSError as error:
            raise ValueError(f"Could not read image: {image_path}") from error
        image = cv2.imdecode(encoded_image, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not read image: {image_path}")
        return image

    def _reinhard(self, image: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
        means = lab.mean(axis=(0, 1), keepdims=True)
        stds = lab.std(axis=(0, 1), keepdims=True)
        normalized = (lab - means) / np.maximum(stds, 1e-6)
        target_mean = np.asarray(self.config.reinhard_target_mean, dtype=np.float32)
        target_std = np.asarray(self.config.reinhard_target_std, dtype=np.float32)
        normalized = normalized * target_std + target_mean
        return cv2.cvtColor(np.clip(normalized, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)

    def _macenko(self, image: np.ndarray) -> np.ndarray:
        assert self._reference_stains is not None
        source_stains, source_max = self._estimate_stains(image)
        source_rgb = image[:, :, ::-1].astype(np.float32)
        optical_density = -np.log((source_rgb.reshape(-1, 3) + 1) / 255.0)
        concentrations = np.linalg.lstsq(source_stains, optical_density.T, rcond=None)[0]
        concentrations = np.maximum(concentrations, 0)

        reference_stains, reference_max = self._reference_stains
        scaled = concentrations * (reference_max / np.maximum(source_max, 1e-6))[:, None]
        reconstructed = 255.0 * np.exp(-(reference_stains @ scaled).T)
        rgb = np.clip(reconstructed.reshape(image.shape), 0, 255).astype(np.uint8)
        return rgb[:, :, ::-1].copy()

    def _estimate_stains(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rgb = image[:, :, ::-1].astype(np.float32)
        optical_density = -np.log((rgb.reshape(-1, 3) + 1) / 255.0)
        tissue = optical_density[
            (optical_density > self.config.macenko_od_threshold).any(axis=1)
        ]
        if tissue.shape[0] < 3:
            raise ValueError("Not enough tissue pixels to estimate Macenko stain vectors.")

        covariance = np.cov(tissue, rowvar=False)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        plane = eigenvectors[:, np.argsort(eigenvalues)[-2:]]
        projected = tissue @ plane
        angles = np.arctan2(projected[:, 1], projected[:, 0])
        low, high = np.percentile(angles, self.config.macenko_angle_percentiles)
        stains = np.stack(
            [plane @ np.array([np.cos(low), np.sin(low)]),
             plane @ np.array([np.cos(high), np.sin(high)])],
            axis=1,
        )
        stains /= np.maximum(np.linalg.norm(stains, axis=0, keepdims=True), 1e-6)
        stains = np.abs(stains)
        if stains[0, 0] < stains[0, 1]:
            stains = stains[:, ::-1]

        concentrations = np.linalg.lstsq(stains, optical_density.T, rcond=None)[0]
        concentration_max = np.percentile(np.maximum(concentrations, 0), 99, axis=1)
        return stains, concentration_max