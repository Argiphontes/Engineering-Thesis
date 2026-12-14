from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
import hashlib
from io import StringIO
import json
from pathlib import Path
import sqlite3

import cv2
import numpy as np
import pandas as pd

from config import PipelineConfig
from features import FeatureExtractor
from preprocessing import ImagePreprocessor
from segmentation import GlandSegmenter


ImageRecord = tuple[str, str, Path, int, str | None]
ProcessedImageRecord = tuple[str, str, int, str | None, pd.DataFrame, int]
PendingImageRecord = tuple[
    int,
    ImageRecord,
    str,
    dict[str, bool],
]

_worker_preprocessor: ImagePreprocessor | None = None
_worker_segmenter: GlandSegmenter | None = None
_worker_feature_extractors: dict[tuple[str, ...], FeatureExtractor] = {}


class _ImageFeatureCache:
    _VERSION = 3
    _LEGACY_VERSION = 2
    # Hashes from the cache implementation in use before this incremental update.
    _LEGACY_IMPLEMENTATION_DIGESTS = {
        "dataset.py": "0fea55e893ed06d7bebc44276a9f2c0036bc45038ad95e6c319d4d8e8a0df09e",
        "features.py": "4bd8a542acc8fe9c81b404fa6b49b4a17ea69d28803799aa739caf931d215afd",
    }

    def __init__(self, path: Path, config: PipelineConfig) -> None:
        self.path = path
        self.processing_fingerprint = self._processing_fingerprint(config)
        legacy_feature_selection = dict(config.feature_selection)
        legacy_feature_selection["image_dtcwt_mag_s3_p90"] = False
        self.legacy_processing_fingerprint = self._processing_fingerprint(
            config,
            feature_selection=legacy_feature_selection,
            legacy=True,
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path)
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS image_features (
                cache_key TEXT PRIMARY KEY,
                object_features TEXT NOT NULL,
                image_area INTEGER NOT NULL
            )
            """
        )
        self.connection.commit()

    @staticmethod
    def _file_digest(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @classmethod
    def _processing_fingerprint(
        cls,
        config: PipelineConfig,
        feature_selection: dict[str, bool] | None = None,
        legacy: bool = False,
    ) -> str:
        option_names = (
            "normalization_method",
            "reference_image_path",
            "smoothing_kernel",
            "smoothing_sigma",
            "reinhard_target_mean",
            "reinhard_target_std",
            "macenko_od_threshold",
            "macenko_angle_percentiles",
            "pixel_size_um",
            "segmentation_method",
            "contour_l_min",
            "canny_thresholds",
            "watershed_foreground_ratio",
            "watershed_min_distance",
        )
        options = {name: getattr(config, name) for name in option_names}
        if feature_selection is not None:
            options["feature_selection"] = feature_selection
        if config.reference_image_path is not None:
            options["reference_image_digest"] = cls._file_digest(
                config.reference_image_path
            )
        implementation_files = (
            Path(__file__),
            Path(__file__).with_name("features.py"),
            Path(__file__).with_name("preprocessing.py"),
            Path(__file__).with_name("segmentation.py"),
        )
        implementation_digests = {}
        for path in implementation_files:
            legacy_digest = cls._LEGACY_IMPLEMENTATION_DIGESTS.get(path.name)
            implementation_digests[str(path)] = (
                legacy_digest
                if legacy and legacy_digest is not None
                else cls._file_digest(path)
            )
        payload = json.dumps(
            {
                "version": cls._LEGACY_VERSION if legacy else cls._VERSION,
                "options": options,
                "implementations": implementation_digests,
            },
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @staticmethod
    def _key_for_fingerprint(fingerprint: str, image_digest: str) -> str:
        return hashlib.sha256(
            f"{fingerprint}:{image_digest}".encode("ascii")
        ).hexdigest()

    def keys_for(self, image_path: Path) -> tuple[str, str]:
        image_digest = self._file_digest(image_path)
        return (
            self._key_for_fingerprint(self.processing_fingerprint, image_digest),
            self._key_for_fingerprint(
                self.legacy_processing_fingerprint,
                image_digest,
            ),
        )

    def get(self, cache_key: str) -> tuple[pd.DataFrame, int] | None:
        row = self.connection.execute(
            "SELECT object_features, image_area FROM image_features WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
        if row is None:
            return None
        payload = json.loads(row[0])
        if "dataframe" in payload:
            object_features = pd.read_json(
                StringIO(payload["dataframe"]),
                orient="split",
            ).astype(float)
            object_features.attrs.update(payload.get("attrs", {}))
        else:
            object_features = pd.read_json(StringIO(row[0]), orient="split").astype(
                float
            )
        return object_features, int(row[1])

    def put(
        self,
        cache_key: str,
        object_features: pd.DataFrame,
        image_area: int,
    ) -> None:
        serialized = json.dumps(
            {
                "dataframe": object_features.to_json(
                    orient="split",
                    double_precision=15,
                ),
                "attrs": object_features.attrs,
            }
        )
        self.connection.execute(
            """
            INSERT OR REPLACE INTO image_features
                (cache_key, object_features, image_area)
            VALUES (?, ?, ?)
            """,
            (cache_key, serialized, image_area),
        )
        self.connection.commit()

    def close(self) -> None:
        self.connection.close()


def _process_image_record(
    record: ImageRecord,
    preprocessor: ImagePreprocessor,
    segmenter: GlandSegmenter,
    feature_extractor: FeatureExtractor,
) -> ProcessedImageRecord:
    image_id, patient_id, image_path, label, source = record
    image = preprocessor.process(image_path)
    needs_hematoxylin = (
        preprocessor.config.segmentation_method in {"watershed", "otsu_thresholding"}
        or feature_extractor.requires_hematoxylin
    )
    hematoxylin: np.ndarray | None = None
    eosin: np.ndarray | None = None
    if needs_hematoxylin:
        hematoxylin, eosin = ImagePreprocessor.deconvolve_stains(image)
    object_masks, _ = segmenter.segment(image, hematoxylin=hematoxylin)
    object_features = feature_extractor.extract(
        object_masks,
        image=image,
        hematoxylin=hematoxylin,
        eosin=eosin,
    )
    image_area = int(image.shape[0] * image.shape[1])
    return image_id, patient_id, label, source, object_features, image_area


def _initialize_image_worker(config: PipelineConfig) -> None:
    global _worker_preprocessor, _worker_segmenter, _worker_feature_extractors

    cv2.setNumThreads(1)
    _worker_preprocessor = ImagePreprocessor(config)
    _worker_segmenter = GlandSegmenter(config)
    _worker_feature_extractors = {}


def _process_image_record_in_worker(
    task: tuple[ImageRecord, dict[str, bool]],
) -> ProcessedImageRecord:
    global _worker_feature_extractors
    if (
        _worker_preprocessor is None
        or _worker_segmenter is None
    ):
        raise RuntimeError("Image-processing worker was not initialized.")
    record, feature_selection = task
    selection_key = tuple(
        sorted(
            name for name, enabled in feature_selection.items() if enabled
        )
    )
    feature_extractor = _worker_feature_extractors.get(selection_key)
    if feature_extractor is None:
        feature_extractor = FeatureExtractor(
            feature_selection,
            pixel_size_um=_worker_preprocessor.config.pixel_size_um,
        )
        _worker_feature_extractors[selection_key] = feature_extractor
    return _process_image_record(
        record,
        _worker_preprocessor,
        _worker_segmenter,
        feature_extractor,
    )


class DatasetBuilder:
    def __init__(
        self,
        config: PipelineConfig,
        preprocessor: ImagePreprocessor,
        segmenter: GlandSegmenter,
        feature_extractor: FeatureExtractor,
        cache_path: Path | None = None,
    ) -> None:
        self.config = config
        self.preprocessor = preprocessor
        self.segmenter = segmenter
        self.feature_extractor = feature_extractor
        self.cache_path = (
            Path(cache_path)
            if cache_path is not None
            else Path(__file__).resolve().parent
            / ".cache"
            / "image_features.sqlite3"
        )

    def build(self) -> pd.DataFrame:
        records = self._class_directory_records()

        patient_objects: dict[str, list[pd.DataFrame]] = {}
        patient_labels: dict[str, int] = {}
        patient_image_areas: dict[str, list[int]] = {}
        patient_sources: dict[str, str] = {}
        image_objects: dict[str, list[pd.DataFrame]] = {}
        image_labels: dict[str, int] = {}
        image_areas: dict[str, list[int]] = {}
        image_patients: dict[str, str] = {}
        image_sources: dict[str, str] = {}
        for (
            image_id,
            patient_id,
            label,
            source,
            object_features,
            image_area,
        ) in self._process_records(records):
            patient_objects.setdefault(patient_id, []).append(object_features)
            patient_image_areas.setdefault(patient_id, []).append(image_area)
            patient_labels[patient_id] = max(
                patient_labels.get(patient_id, 0),
                label,
            )
            if source is not None:
                patient_sources[patient_id] = source
                image_sources[image_id] = source
            if self.config.sample_unit == "image":
                if image_id in image_objects:
                    raise ValueError(f"Duplicate image_id: {image_id!r}")
                image_objects[image_id] = [object_features]
                image_labels[image_id] = label
                image_areas[image_id] = [image_area]
                image_patients[image_id] = patient_id

        if not patient_objects:
            raise ValueError("The configured datasets contain no image records.")
        if self.config.sample_unit == "image":
            dataset = self.feature_extractor.aggregate_patient_features(
                image_objects,
                image_labels,
                image_areas,
            ).rename(columns={"patient_id": "image_id"})
            dataset.insert(
                0,
                "patient_id",
                dataset["image_id"].map(image_patients),
            )
            if image_sources:
                dataset["source_dataset"] = dataset["image_id"].map(image_sources)
            return dataset

        dataset = self.feature_extractor.aggregate_patient_features(
            patient_objects,
            patient_labels,
            patient_image_areas,
        )
        if patient_sources:
            dataset["source_dataset"] = dataset["patient_id"].map(patient_sources)
        return dataset

    def _process_records(
        self,
        records: list[ImageRecord],
    ) -> Iterator[ProcessedImageRecord]:
        cache = _ImageFeatureCache(self.cache_path, self.config)
        try:
            processed_records: list[ProcessedImageRecord | None] = [
                None
            ] * len(records)
            pending_records: list[PendingImageRecord] = []
            for index, record in enumerate(records):
                cache_key, legacy_key = cache.keys_for(record[2])
                cached = cache.get(cache_key)
                if cached is None:
                    if legacy_key != cache_key:
                        cached = cache.get(legacy_key)
                        if cached is not None:
                            cache.put(cache_key, cached[0], cached[1])

                if cached is None:
                    feature_selection = dict(self.feature_extractor.feature_selection)
                else:
                    feature_selection = (
                        self.feature_extractor.missing_feature_selection(cached[0])
                    )
                    if not any(feature_selection.values()):
                        object_features, image_area = cached
                        processed_records[index] = (
                            record[0],
                            record[1],
                            record[3],
                            record[4],
                            object_features,
                            image_area,
                        )
                        print(
                            f"Loaded cached image {index + 1}/{len(records)}: "
                            f"{record[2].name}",
                            flush=True,
                        )
                        continue
                    feature_selection = dict(
                        self.feature_extractor.feature_selection
                    )

                pending_records.append(
                    (index, record, cache_key, feature_selection)
                )
            if self.config.num_workers == 1:
                for index, record, cache_key, feature_selection in pending_records:
                    feature_extractor = (
                        self.feature_extractor
                        if feature_selection == self.feature_extractor.feature_selection
                        else FeatureExtractor(
                            feature_selection,
                            pixel_size_um=self.config.pixel_size_um,
                        )
                    )
                    processed_record = _process_image_record(
                        record,
                        self.preprocessor,
                        self.segmenter,
                        feature_extractor,
                    )
                    cache.put(cache_key, processed_record[4], processed_record[5])
                    processed_records[index] = processed_record
                    print(
                        f"Processed image {index + 1}/{len(records)} "
                        f"(missing features): {record[2].name}",
                        flush=True,
                    )
            elif pending_records:
                with ProcessPoolExecutor(
                    max_workers=self.config.num_workers,
                    initializer=_initialize_image_worker,
                    initargs=(self.config,),
                ) as executor:
                    for (
                        index,
                        record,
                        cache_key,
                        _feature_selection,
                    ), processed_record in zip(
                        pending_records,
                        executor.map(
                            _process_image_record_in_worker,
                            (
                                (record, feature_selection)
                                for (
                                    _index,
                                    record,
                                    _cache_key,
                                    feature_selection,
                                ) in pending_records
                            ),
                            chunksize=1,
                        ),
                        strict=True,
                    ):
                        cache.put(
                            cache_key,
                            processed_record[4],
                            processed_record[5],
                        )
                        processed_records[index] = processed_record
                        print(
                            f"Processed image {index + 1}/{len(records)} "
                            f"(missing features): {record[2].name}",
                            flush=True,
                        )
            for record in processed_records:
                if record is None:
                    raise RuntimeError("An image record was not processed or cached.")
                yield record
        finally:
            cache.close()

    def _class_directory_records(self) -> list[ImageRecord]:
        records: list[ImageRecord] = []
        for class_name, image_dir in self.config.class_directories.items():
            if not image_dir.is_dir():
                raise FileNotFoundError(
                    f"Image directory for class {class_name!r} does not exist: "
                    f"{image_dir}"
                )
            class_images = sorted(
                path
                for path in image_dir.rglob("*")
                if path.is_file()
                and path.suffix.casefold() in self.config.image_extensions
            )
            if not class_images:
                raise FileNotFoundError(
                    f"No supported images found for class {class_name!r} in "
                    f"{image_dir}"
                )
            for image_path in class_images:
                prefix = image_path.stem[: self.config.patient_id_prefix_length]
                if (
                    len(prefix) != self.config.patient_id_prefix_length
                    or not prefix.isdigit()
                ):
                    raise ValueError(
                        f"Image filename does not start with a "
                        f"{self.config.patient_id_prefix_length}-digit patient ID: "
                        f"{image_path.name}"
                    )
                patient_id = f"{class_name}:{prefix}"
                image_id = f"{class_name}:{image_path.stem}"
                records.append(
                    (
                        image_id,
                        patient_id,
                        image_path,
                        self.config.class_label_mapping[class_name],
                        class_name,
                    )
                )
        return records


def export_for_matlab(
    df: pd.DataFrame,
    output_csv_path: str,
) -> tuple[Path, Path]:
    """Write tile-level and patient-aggregated CSVs for MATLAB validation."""
    required = {"image_id", "patient_id", "label"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(
            "Tile-level export requires columns: " + ", ".join(sorted(missing))
        )
    if df["patient_id"].isna().any() or df["image_id"].isna().any():
        raise ValueError("Image and patient IDs must not be empty.")
    if df["patient_id"].astype(str).str.strip().eq("").any():
        raise ValueError("Patient IDs must not be empty.")
    if df["label"].isna().any():
        raise ValueError("Labels must not be empty.")

    output_path = Path(output_csv_path)
    output_dir = output_path.parent if output_path.suffix.casefold() == ".csv" else output_path
    output_dir.mkdir(parents=True, exist_ok=True)
    tile_level = df.copy().replace(
        [np.inf, -np.inf],
        np.nan,
    ).fillna(0.0)

    label_counts = tile_level.groupby("patient_id", sort=False)["label"].nunique()
    inconsistent = label_counts[label_counts != 1]
    if not inconsistent.empty:
        raise ValueError(
            "Each patient must have one label; inconsistent patients: "
            + ", ".join(str(patient_id) for patient_id in inconsistent.index)
        )
    identifiers = {"image_id", "patient_id", "label", "source_dataset"}
    feature_columns = [
        column for column in tile_level.columns if column not in identifiers
    ]
    if not feature_columns:
        raise ValueError("The tile-level dataset must contain feature columns.")
    patient_level = (
        tile_level.groupby("patient_id", as_index=False, sort=True)[feature_columns]
        .mean()
    )
    patient_level.insert(
        1,
        "label",
        tile_level.groupby("patient_id", sort=True)["label"].first().to_numpy(),
    )
    if "source_dataset" in tile_level.columns:
        sources = tile_level.groupby("patient_id", sort=True)["source_dataset"].first()
        patient_level["source_dataset"] = sources.reindex(
            patient_level["patient_id"]
        ).to_numpy()
    patient_level = patient_level.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    patient_path = output_dir / "features_patient_level.csv"
    tile_path = output_dir / "features_tile_level.csv"
    patient_level.to_csv(patient_path, index=False)
    tile_level.to_csv(tile_path, index=False)
    return patient_path, tile_path