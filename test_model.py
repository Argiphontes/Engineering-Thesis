import argparse
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from config import PipelineConfig
from dataset import DatasetBuilder
from features import FeatureExtractor
from preprocessing import ImagePreprocessor
from segmentation import GlandSegmenter


DEFAULT_DATASET_DIR = Path(__file__).resolve().parent / "Datasets" / "Testing"
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "trained_model.joblib"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "test_model_results"
CLASS_NAMES = {0: "LGITL", 1: "LPE"}
CLASS_NAMES_REVERSE = {name: label for label, name in CLASS_NAMES.items()}


def _patient_id(image_path: Path, true_label: int) -> str:
    slide_id = image_path.name.split("__", maxsplit=1)[0]
    match = re.match(r"^(?P<patient>.+)_\d+\.svs$", slide_id, flags=re.IGNORECASE)
    patient_id = match.group("patient") if match else slide_id
    return f"{CLASS_NAMES[true_label]}:{patient_id}"


def _load_model_bundle(
    model_path: Path,
) -> tuple[Any, PipelineConfig, list[str], float, str, Mapping[str, bool]]:
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file does not exist: {model_path}")

    try:
        bundle = joblib.load(model_path)
    except EOFError as error:
        raise ValueError(
            f"Could not read the model file {model_path}: it appears to be "
            "incomplete or corrupted. Export a new model to a different file "
            "and pass that file with --model."
        ) from error
    if not isinstance(bundle, dict):
        raise ValueError(
            "Expected an exported model bundle. Export the model with "
            "export_model.py (python -m export_model) before running this script."
        )

    required_keys = {"model", "feature_columns", "decision_threshold", "config"}
    missing_keys = required_keys.difference(bundle)
    if missing_keys:
        raise ValueError(
            "Model bundle is missing required values: "
            + ", ".join(sorted(missing_keys))
        )

    model = bundle["model"]
    config = bundle["config"]
    feature_columns = bundle["feature_columns"]
    threshold = float(bundle["decision_threshold"])
    sample_unit = str(bundle.get("sample_unit", "unknown"))

    if not isinstance(config, PipelineConfig):
        raise ValueError("The model bundle does not contain a compatible PipelineConfig.")
    if getattr(config, "class_label_mapping", None) != CLASS_NAMES_REVERSE:
        raise ValueError(
            "The model was not exported with the current LGITL/LPE class "
            "mapping. Retrain and export a model with the current feline "
            "configuration before evaluating it."
        )
    feature_selection = bundle.get("feature_selection", config.feature_selection)
    if not isinstance(feature_columns, list) or not feature_columns:
        raise ValueError("The model bundle has no valid feature_columns list.")
    if not all(isinstance(column, str) for column in feature_columns):
        raise ValueError("Every model feature name must be a string.")
    if not 0 <= threshold <= 1:
        raise ValueError(f"Invalid model decision threshold: {threshold}")
    if not hasattr(model, "predict_proba") or not hasattr(model, "classes_"):
        raise ValueError("The exported model must support predict_proba and classes_.")
    if 1 not in model.classes_:
        raise ValueError("The exported model has no class 1, required for LPE predictions.")
    if not isinstance(feature_selection, Mapping):
        raise ValueError("The model bundle has an invalid feature_selection value.")

    return model, config, feature_columns, threshold, sample_unit, feature_selection


def _discover_images(dataset_dir: Path, config: PipelineConfig) -> list[tuple[Path, int]]:
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Testing dataset directory does not exist: {dataset_dir}")

    images: list[tuple[Path, int]] = []
    for label, class_name in ((0, "LGITL"), (1, "LPE")):
        class_dir = dataset_dir / f"{class_name}_anonymised"
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing test class directory: {class_dir}")

        class_images = [
            path
            for path in class_dir.rglob("*")
            if path.is_file() and path.suffix.casefold() in config.image_extensions
        ]
        if not class_images:
            raise FileNotFoundError(f"No supported images found in: {class_dir}")
        images.extend((path, label) for path in class_images)

    return sorted(images, key=lambda item: str(item[0]).casefold())


def _metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
    scores: np.ndarray,
) -> dict[str, Any]:
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    true_negative, false_positive, false_negative, true_positive = (
        int(value) for value in matrix.ravel()
    )
    auc = (
        float(roc_auc_score(labels, scores))
        if np.unique(labels).size == 2
        else None
    )
    return {
        "count": int(labels.size),
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(
            precision_score(labels, predictions, pos_label=1, zero_division=0)
        ),
        "recall": float(
            recall_score(labels, predictions, pos_label=1, zero_division=0)
        ),
        "specificity": (
            float(true_negative / (true_negative + false_positive))
            if true_negative + false_positive
            else 0.0
        ),
        "f1": float(f1_score(labels, predictions, pos_label=1, zero_division=0)),
        "roc_auc": auc,
        "confusion_matrix": matrix,
        "true_negative": true_negative,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_positive": true_positive,
    }


def _patient_prediction(lpe_vote_fraction: float) -> int:
    return int(lpe_vote_fraction > 0.5)


def _print_metrics(title: str, metrics: dict[str, Any]) -> None:
    auc = "n/a" if metrics["roc_auc"] is None else f"{metrics['roc_auc']:.3f}"
    print(f"\n{title} (n={metrics['count']})")
    print(
        f"Accuracy={metrics['accuracy']:.3f}  "
        f"Precision={metrics['precision']:.3f}  "
        f"Recall={metrics['recall']:.3f}  "
        f"Specificity={metrics['specificity']:.3f}  "
        f"F1={metrics['f1']:.3f}  ROC-AUC={auc}"
    )
    print("Confusion matrix (rows=true, columns=predicted; LGITL, LPE):")
    print(metrics["confusion_matrix"])


def _feature_importances(model: Any, feature_columns: list[str]) -> pd.DataFrame | None:
    classifier = model
    if hasattr(model, "named_steps") and "classifier" in model.named_steps:
        classifier = model.named_steps["classifier"]
    importances = getattr(classifier, "feature_importances_", None)
    if importances is None:
        return None
    if len(importances) != len(feature_columns):
        raise ValueError("Model feature importances do not match feature_columns.")
    return (
        pd.DataFrame({"feature": feature_columns, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def _shap_output_arrays(
    explanation: Any,
    sample_count: int,
    feature_count: int,
    class_index: int,
    class_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(explanation.values)
    if values.ndim == 3:
        if values.shape[:2] != (sample_count, feature_count):
            raise ValueError("SHAP values do not match the explained samples and features.")
        values = values[:, :, class_index]
    elif values.ndim != 2 or values.shape != (sample_count, feature_count):
        raise ValueError("SHAP returned values in an unsupported shape.")

    base_values = np.asarray(explanation.base_values)
    if base_values.ndim == 0:
        base_values = np.full(sample_count, float(base_values))
    elif base_values.ndim == 1:
        if base_values.size == class_count and base_values.size != sample_count:
            base_values = np.full(sample_count, float(base_values[class_index]))
        elif base_values.size != sample_count:
            raise ValueError("SHAP base values do not match the explained samples.")
    elif base_values.ndim == 2 and base_values.shape == (sample_count, class_count):
        base_values = base_values[:, class_index]
    else:
        raise ValueError("SHAP returned base values in an unsupported shape.")

    return values, base_values.astype(float, copy=False)


def _background_indices(labels: np.ndarray, max_samples: int = 50) -> np.ndarray:
    random = np.random.default_rng(42)
    per_class = max(1, max_samples // len(np.unique(labels)))
    selected = []
    for class_label in np.unique(labels):
        indices = np.flatnonzero(labels == class_label)
        if indices.size:
            selected.append(
                random.choice(indices, size=min(per_class, len(indices)), replace=False)
            )
    return np.concatenate(selected)


def _explain_misclassifications(
    model: Any,
    feature_matrix: np.ndarray,
    labels: np.ndarray,
    image_predictions: np.ndarray,
    image_rows: list[dict[str, Any]],
    feature_columns: list[str],
    output_dir: Path,
) -> None:
    misclassified_indices = np.flatnonzero(image_predictions != labels)
    report_path = output_dir / "shap_misclassified.csv"
    if not misclassified_indices.size:
        pd.DataFrame(
            columns=(
                "image_file",
                "patient_id",
                "true_class",
                "predicted_class",
                "probability_LPE",
                "decision_threshold",
                "shap_base_value_LPE",
                "feature",
                "feature_value",
                "shap_value_LPE",
                "absolute_shap_value",
                "shap_rank",
                "effect",
            )
        ).to_csv(report_path, index=False, encoding="utf-8-sig")
        print(
            "[SHAP] No misclassified images; wrote an empty report to "
            f"{report_path}.",
            flush=True,
        )
        return

    import shap

    print(
        f"[SHAP] Explaining {len(misclassified_indices)} misclassified images "
        "using a balanced sample of test images as the reference.",
        flush=True,
    )
    background = feature_matrix[_background_indices(labels)]
    classifier = model
    transformed_background = background
    transformed_samples = feature_matrix[misclassified_indices]
    is_random_forest_pipeline = (
        hasattr(model, "named_steps")
        and "classifier" in model.named_steps
        and isinstance(model.named_steps["classifier"], RandomForestClassifier)
    )
    if is_random_forest_pipeline:
        classifier = model.named_steps["classifier"]
        scaler = model.named_steps.get("scaler")
        if scaler is not None:
            transformed_background = scaler.transform(background)
            transformed_samples = scaler.transform(transformed_samples)
        explainer = shap.TreeExplainer(
            classifier,
            data=transformed_background,
            feature_perturbation="interventional",
            model_output="probability",
        )
    else:
        explainer = shap.Explainer(
            model.predict_proba,
            background,
            algorithm="permutation",
        )

    classes = np.asarray(classifier.classes_)
    class_index = int(np.flatnonzero(classes == 1)[0])
    all_values: list[np.ndarray] = []
    all_base_values: list[np.ndarray] = []
    batch_size = 10
    for start in range(0, len(misclassified_indices), batch_size):
        stop = min(start + batch_size, len(misclassified_indices))
        if is_random_forest_pipeline:
            explanation = explainer(transformed_samples[start:stop])
        else:
            explanation = explainer(
                transformed_samples[start:stop],
                max_evals=2 * len(feature_columns) + 1,
            )
        values, base_values = _shap_output_arrays(
            explanation,
            stop - start,
            len(feature_columns),
            class_index,
            len(classes),
        )
        all_values.append(values)
        all_base_values.append(base_values)
        print(
            f"[SHAP] Explained {stop}/{len(misclassified_indices)} "
            "misclassified images.",
            flush=True,
        )

    shap_values = np.concatenate(all_values, axis=0)
    base_values = np.concatenate(all_base_values)
    report_rows: list[dict[str, Any]] = []
    for local_index, image_index in enumerate(misclassified_indices):
        row = image_rows[int(image_index)]
        feature_order = np.argsort(np.abs(shap_values[local_index]))[::-1]
        top_contributors: list[str] = []
        for rank, feature_index in enumerate(feature_order, start=1):
            value = float(shap_values[local_index, feature_index])
            feature_name = feature_columns[feature_index]
            report_rows.append(
                {
                    "image_file": row.get("image_file", "aggregated_patient"),
                    "patient_id": row["patient_id"],
                    "true_class": row["true_class"],
                    "predicted_class": row["predicted_class"],
                    "probability_LPE": row["probability_LPE"],
                    "decision_threshold": row["decision_threshold"],
                    "shap_base_value_LPE": float(base_values[local_index]),
                    "feature": feature_name,
                    "feature_value": row[feature_name],
                    "shap_value_LPE": value,
                    "absolute_shap_value": abs(value),
                    "shap_rank": rank,
                    "effect": (
                        "raises_LPE" if value > 0 else "lowers_LPE" if value < 0 else "neutral"
                    ),
                }
            )
            if len(top_contributors) < 5:
                direction = "raises" if value > 0 else "lowers" if value < 0 else "does not change"
                top_contributors.append(f"{feature_name} {direction} LPE ({value:+.4f})")

        print(
            f"[SHAP] {row.get('image_file', row['patient_id'])} "
            f"| true={row['true_class']} "
            f"predicted={row['predicted_class']} "
            f"P(LPE)={row['probability_LPE']:.3f}",
            flush=True,
        )
        print("       Top contributions: " + "; ".join(top_contributors), flush=True)

    pd.DataFrame(report_rows).to_csv(
        report_path,
        index=False,
        encoding="utf-8-sig",
    )
    print(f"[SHAP] Detailed feature contributions saved to: {report_path}", flush=True)


def evaluate_model(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    model_path: Path = DEFAULT_MODEL_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    workers: int = 2,
) -> dict[str, dict[str, Any]]:
    if workers < 1:
        raise ValueError("workers must be at least 1.")
    print(f"[1/7] Loading model bundle: {model_path}", flush=True)
    (
        model,
        config,
        feature_columns,
        threshold,
        sample_unit,
        feature_selection,
    ) = _load_model_bundle(model_path)
    print(
        f"[1/7] Model loaded; {len(feature_columns)} features, "
        f"decision threshold={threshold:.3f}.",
        flush=True,
    )
    if sample_unit != "patient":
        raise ValueError(
            "The primary test procedure requires a model trained and exported "
            f"per patient, but this bundle declares sample_unit={sample_unit!r}. "
            "Retrain/export a patient-level model."
        )

    print(f"[2/7] Searching test images in: {dataset_dir}", flush=True)
    images = _discover_images(dataset_dir, config)
    print(f"[2/7] Found {len(images)} images.", flush=True)
    config.class_directories = {
        class_name: dataset_dir / f"{class_name}_anonymised"
        for class_name in config.class_label_mapping
    }
    config.feature_selection = dict(feature_selection)
    config.num_workers = workers

    print("[3/7] Building one aggregated row per test patient.", flush=True)
    config.sample_unit = "patient"
    patient_builder = DatasetBuilder(
        config,
        preprocessor=ImagePreprocessor(config),
        segmenter=GlandSegmenter(config),
        feature_extractor=FeatureExtractor(
            feature_selection,
            pixel_size_um=config.pixel_size_um,
        ),
    )
    patient_dataset = patient_builder.build()
    missing_features = set(feature_columns).difference(patient_dataset.columns)
    if missing_features:
        raise ValueError(
            "Extracted patient features do not match the model. Missing: "
            + ", ".join(sorted(missing_features))
        )
    if not patient_dataset["patient_id"].is_unique:
        raise ValueError("DatasetBuilder returned duplicate test patient IDs.")

    patient_dataset = patient_dataset.set_index("patient_id", drop=False)
    patient_feature_matrix = patient_dataset.loc[:, feature_columns].to_numpy(dtype=float)
    patient_labels = patient_dataset["label"].to_numpy(dtype=np.int64)
    if not np.isfinite(patient_feature_matrix).all():
        raise ValueError("Non-finite feature value found in patient test data.")

    lpe_class_index = int(np.flatnonzero(model.classes_ == 1)[0])
    patient_probabilities = model.predict_proba(patient_feature_matrix)[:, lpe_class_index]
    patient_predictions = (patient_probabilities >= threshold).astype(np.int64)
    patient_rows: list[dict[str, Any]] = []
    for patient_id, true_label, probability, prediction in zip(
        patient_dataset["patient_id"],
        patient_labels,
        patient_probabilities,
        patient_predictions,
        strict=True,
    ):
        patient_rows.append(
            {
                "patient_id": str(patient_id),
                "true_class": CLASS_NAMES[int(true_label)],
                "predicted_class": CLASS_NAMES[int(prediction)],
                "probability_LPE": float(probability),
                "decision_threshold": threshold,
                "correct": bool(prediction == true_label),
            }
        )
    patient_metrics = _metrics(
        patient_labels,
        patient_predictions,
        patient_probabilities,
    )

    print("[4/7] Running auxiliary image-level tile analysis.", flush=True)
    config.sample_unit = "image"
    image_builder = DatasetBuilder(
        config,
        preprocessor=ImagePreprocessor(config),
        segmenter=GlandSegmenter(config),
        feature_extractor=FeatureExtractor(
            feature_selection,
            pixel_size_um=config.pixel_size_um,
        ),
    )
    image_dataset = image_builder.build()
    missing_features = set(feature_columns).difference(image_dataset.columns)
    if missing_features:
        raise ValueError(
            "Extracted auxiliary image features do not match the model. Missing: "
            + ", ".join(sorted(missing_features))
        )
    image_rows_by_id = image_dataset.set_index("image_id", drop=False)
    image_ids = [
        f"{CLASS_NAMES[label]}:{image_path.stem}"
        for image_path, label in images
    ]
    missing_images = set(image_ids).difference(image_rows_by_id.index)
    if missing_images:
        raise ValueError(
            "DatasetBuilder did not return features for test images: "
            + ", ".join(sorted(missing_images))
        )
    ordered_images = image_rows_by_id.loc[image_ids]
    image_feature_matrix = ordered_images.loc[:, feature_columns].to_numpy(dtype=float)
    image_labels = ordered_images["label"].to_numpy(dtype=np.int64)
    if not np.isfinite(image_feature_matrix).all():
        raise ValueError("Non-finite feature value found in auxiliary image data.")
    image_probabilities = model.predict_proba(image_feature_matrix)[:, lpe_class_index]
    image_predictions = (image_probabilities >= threshold).astype(np.int64)

    image_rows: list[dict[str, Any]] = []
    for (image_path, true_label), probability, prediction in zip(
        images,
        image_probabilities,
        image_predictions,
        strict=True,
    ):
        image_rows.append(
            {
                "patient_id": _patient_id(image_path, true_label),
                "image_file": str(image_path.relative_to(dataset_dir)),
                "true_class": CLASS_NAMES[true_label],
                "predicted_class": CLASS_NAMES[int(prediction)],
                "probability_LPE": float(probability),
                "decision_threshold": threshold,
                "correct": bool(prediction == true_label),
            }
        )

    auxiliary_patient_rows: list[dict[str, Any]] = []
    image_predictions_frame = pd.DataFrame(image_rows)
    for patient_id, group in image_predictions_frame.groupby("patient_id", sort=True):
        patient_true_classes = group["true_class"].unique()
        if len(patient_true_classes) != 1:
            raise ValueError(
                f"Patient {patient_id!r} has images from multiple test classes."
            )
        lpe_votes = int((group["predicted_class"] == "LPE").sum())
        image_count = len(group)
        lpe_fraction = lpe_votes / image_count
        prediction = _patient_prediction(lpe_fraction)
        true_label = CLASS_NAMES_REVERSE[patient_true_classes[0]]
        auxiliary_patient_rows.append(
            {
                "patient_id": patient_id,
                "true_class": patient_true_classes[0],
                "predicted_class": CLASS_NAMES[prediction],
                "image_count": image_count,
                "LPE_votes": lpe_votes,
                "LPE_vote_fraction": lpe_fraction,
                "correct": bool(prediction == true_label),
            }
        )

    auxiliary_predictions = np.asarray(
        [CLASS_NAMES_REVERSE[row["predicted_class"]] for row in auxiliary_patient_rows],
        dtype=np.int64,
    )
    auxiliary_labels = np.asarray(
        [CLASS_NAMES_REVERSE[row["true_class"]] for row in auxiliary_patient_rows],
        dtype=np.int64,
    )
    auxiliary_scores = np.asarray(
        [row["LPE_vote_fraction"] for row in auxiliary_patient_rows],
        dtype=float,
    )
    image_metrics = _metrics(image_labels, image_predictions, image_probabilities)
    auxiliary_patient_metrics = _metrics(
        auxiliary_labels,
        auxiliary_predictions,
        auxiliary_scores,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[5/7] Writing prediction reports to: {output_dir}", flush=True)
    pd.DataFrame(patient_rows).to_csv(
        output_dir / "patient_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    image_predictions_frame.to_csv(
        output_dir / "image_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(auxiliary_patient_rows).to_csv(
        output_dir / "patient_tile_vote_results.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print("[6/7] Explaining primary patient-level misclassifications with SHAP.", flush=True)
    _explain_misclassifications(
        model,
        np.asarray(patient_feature_matrix, dtype=float),
        patient_labels,
        patient_predictions,
        [
            {
                "patient_id": row["patient_id"],
                "true_class": row["true_class"],
                "predicted_class": row["predicted_class"],
                "probability_LPE": row["probability_LPE"],
                "decision_threshold": row["decision_threshold"],
                **{
                    feature: float(patient_feature_matrix[index, feature_index])
                    for feature_index, feature in enumerate(feature_columns)
                },
            }
            for index, row in enumerate(patient_rows)
        ],
        feature_columns,
        output_dir,
    )
    print("[7/7] Finalizing feature-importance report.", flush=True)
    importances = _feature_importances(model, feature_columns)
    if importances is not None:
        importances.to_csv(
            output_dir / "feature_importances.csv",
            index=False,
            encoding="utf-8-sig",
        )
        print("\nMost important model features:")
        print(importances.head(10).to_string(index=False))
    else:
        print("\nThe model does not expose feature_importances_.")

    print(f"\nModel: {model_path}")
    print(f"Images: {len(images)}; patients: {len(patient_rows)}")
    print(f"Primary patient-level LPE threshold: {threshold:.3f}")
    _print_metrics("Primary patient-level results", patient_metrics)
    print("\nAuxiliary tile analysis (not the primary test-unit result):")
    _print_metrics("Auxiliary image-level results", image_metrics)
    _print_metrics(
        "Auxiliary patient tile-vote results",
        auxiliary_patient_metrics,
    )
    print("Auxiliary tile rule: predict LPE when more than 50% of tiles predict LPE.")
    print(f"\nDetailed reports saved to: {output_dir.resolve()}")
    print("patient_predictions.csv is the primary result.")
    print("image_predictions.csv and patient_tile_vote_results.csv are auxiliary.")

    return {
        "patient": patient_metrics,
        "image": image_metrics,
        "patient_tile_vote": auxiliary_patient_metrics,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate the exported model on the LPE/LGITL testing images."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Image-processing worker processes (default: 2).",
    )
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be at least 1.")
    evaluate_model(args.dataset, args.model, args.output_dir, args.workers)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
