"""Evaluate active feature combinations with XGBoost.

Run from the project root with:
    python -m analyze_features
"""

import argparse
from contextlib import closing
import hashlib
import json
import math
import sqlite3
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold

from config import PipelineConfig
from dataset import DatasetBuilder
from evaluation import ModelEvaluator
from features import FeatureExtractor
from preprocessing import ImagePreprocessor
from segmentation import GlandSegmenter
from sample_weights import is_xgboost_model, sample_weights_for_training


DECISION_THRESHOLD = 0.5
THRESHOLDS = (DECISION_THRESHOLD,)
EXCEL_MAX_ROWS = 1_048_576
EXCEL_SHEET_ROWS = 10_000
DEFAULT_MAX_FEATURE_SETS = (EXCEL_MAX_ROWS - 1) // len(THRESHOLDS)
ANALYSIS_MODELS = ("XGBoost",)
RESULT_COLUMNS = (
    "model",
    "feature_set_id",
    "feature_count",
    "features",
    "active_feature_count",
    "feature_set_selection",
    "threshold",
    "accuracy_mean",
    "accuracy_std",
    "accuracy_oof",
    "specificity",
    "sensitivity",
    "precision",
    "f1",
    "roc_auc",
    "true_negative",
    "false_positive",
    "false_negative",
    "true_positive",
)


def _dataset_fingerprint(dataset: pd.DataFrame) -> str:
    values_hash = pd.util.hash_pandas_object(dataset, index=False).to_numpy().tobytes()
    return hashlib.sha256(values_hash).hexdigest()


def _open_checkpoint(
    checkpoint_path: Path,
    dataset: pd.DataFrame,
    config: PipelineConfig,
    active_features: list[str],
    max_feature_sets: int,
) -> sqlite3.Connection:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(checkpoint_path)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute(
        "CREATE TABLE IF NOT EXISTS run_metadata "
        "(key TEXT PRIMARY KEY, value TEXT NOT NULL)"
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS feature_sets (
            model TEXT NOT NULL,
            feature_set_id TEXT NOT NULL,
            feature_count INTEGER NOT NULL,
            features TEXT NOT NULL,
            active_feature_count INTEGER NOT NULL,
            feature_set_selection TEXT NOT NULL,
            PRIMARY KEY (model, feature_set_id)
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS threshold_results (
            model TEXT NOT NULL,
            feature_set_id TEXT NOT NULL,
            threshold REAL NOT NULL,
            accuracy_mean REAL NOT NULL,
            accuracy_std REAL NOT NULL,
            accuracy_oof REAL NOT NULL,
            specificity REAL NOT NULL,
            sensitivity REAL NOT NULL,
            precision REAL NOT NULL,
            f1 REAL NOT NULL,
            roc_auc REAL NOT NULL,
            true_negative INTEGER NOT NULL,
            false_positive INTEGER NOT NULL,
            false_negative INTEGER NOT NULL,
            true_positive INTEGER NOT NULL,
            PRIMARY KEY (model, feature_set_id, threshold)
        )
        """
    )
    metadata = {
        "dataset_sha256": _dataset_fingerprint(dataset),
        "active_features": active_features,
        "max_feature_sets": max_feature_sets,
        "class_label_mapping": config.class_label_mapping,
        "samples_by_class": (
            {
                str(class_name): int(count)
                for class_name, count in dataset["source_dataset"]
                .value_counts()
                .items()
            }
            if "source_dataset" in dataset
            else {}
        ),
        "patients_by_class": (
            {
                str(class_name): int(count)
                for class_name, count in dataset.groupby("source_dataset")[
                    "patient_id"
                ]
                .nunique()
                .items()
            }
            if "source_dataset" in dataset
            else {}
        ),
        "models": sorted(config.classification_models),
        "n_splits": config.n_splits,
        "sample_unit": config.sample_unit,
        "random_state": config.random_state,
        "random_forest_n_estimators": config.random_forest_n_estimators,
        "svm_kernel": config.svm_kernel,
        "thresholds": THRESHOLDS,
    }
    serialized_metadata = json.dumps(metadata, sort_keys=True)
    existing_metadata = connection.execute(
        "SELECT value FROM run_metadata WHERE key = 'run_signature'"
    ).fetchone()
    if existing_metadata is not None and existing_metadata[0] != serialized_metadata:
        connection.close()
        raise ValueError(
            f"Checkpoint {checkpoint_path} belongs to a different dataset or "
            "configuration. Choose a new --checkpoint path to start a separate run."
        )
    connection.execute(
        "INSERT OR IGNORE INTO run_metadata (key, value) VALUES (?, ?)",
        ("run_signature", serialized_metadata),
    )
    connection.commit()
    return connection


def _feature_combinations(
    active_features: list[str],
    max_feature_sets: int = DEFAULT_MAX_FEATURE_SETS,
    random_state: int = 42,
) -> list[tuple[str, ...]]:
    if not active_features:
        raise ValueError("Enable at least one feature in PipelineConfig.feature_selection.")
    if max_feature_sets < 1:
        raise ValueError("max_feature_sets must be at least 1.")
    features = sorted(active_features)
    minimum_set_count = len(features) + int(len(features) > 1)
    if minimum_set_count > max_feature_sets:
        raise ValueError(
            f"max_feature_sets={max_feature_sets} is too small to include each "
            f"single feature and the full set of {len(features)} active features."
        )
    total_combinations = (1 << len(features)) - 1
    if total_combinations <= max_feature_sets:
        return [
            feature_set
            for size in range(1, len(features) + 1)
            for feature_set in combinations(features, size)
        ]

    selected = {
        (feature,) for feature in features
    }
    selected.add(tuple(features))
    sizes = list(range(2, len(features)))
    remaining_budget = max_feature_sets - len(selected)
    if not sizes or remaining_budget == 0:
        return sorted(selected, key=lambda item: (len(item), item))

    base_quota, extra_quota = divmod(remaining_budget, len(sizes))
    quotas = {
        size: base_quota + int(index < extra_quota)
        for index, size in enumerate(sizes)
    }
    capacities = {size: math.comb(len(features), size) for size in sizes}
    for size in sizes:
        quotas[size] = min(quotas[size], capacities[size])

    unallocated = remaining_budget - sum(quotas.values())
    while unallocated:
        available_sizes = [size for size in sizes if quotas[size] < capacities[size]]
        if not available_sizes:
            break
        for size in available_sizes:
            if not unallocated:
                break
            quotas[size] += 1
            unallocated -= 1

    rng = np.random.default_rng(random_state)
    for size in sizes:
        target_count = quotas[size]
        if target_count == capacities[size]:
            selected.update(combinations(features, size))
            continue
        chosen: set[tuple[str, ...]] = set()
        while len(chosen) < target_count:
            indices = np.sort(rng.choice(len(features), size=size, replace=False))
            chosen.add(tuple(features[index] for index in indices))
        selected.update(chosen)
    return sorted(selected, key=lambda item: (len(item), item))


def _out_of_fold_probabilities(
    dataset: pd.DataFrame,
    feature_names: tuple[str, ...],
    model_name: str,
    config: PipelineConfig,
    evaluator: ModelEvaluator,
) -> tuple[np.ndarray, list[np.ndarray]]:
    missing_features = set(feature_names).difference(dataset.columns)
    if missing_features:
        raise ValueError(
            "Dataset is missing selected features: "
            + ", ".join(sorted(missing_features))
        )
    features = dataset.loc[:, feature_names].to_numpy(dtype=float)
    labels = dataset["label"].to_numpy(dtype=np.int64)
    sample_id_column = f"{config.sample_unit}_id"
    groups = dataset[sample_id_column].to_numpy()
    if np.unique(labels).size != 2:
        raise ValueError("Feature analysis requires examples from both label classes.")
    if np.unique(groups).size < config.n_splits:
        raise ValueError(
            f"GroupKFold n_splits={config.n_splits} exceeds the "
            f"{np.unique(groups).size} available {config.sample_unit}s."
        )

    probabilities = np.empty(labels.shape[0], dtype=float)
    validation_folds: list[np.ndarray] = []
    cv = GroupKFold(n_splits=config.n_splits)
    for train_indices, validation_indices in cv.split(features, labels, groups=groups):
        if np.unique(labels[train_indices]).size != 2:
            raise ValueError(
                "Each training fold must contain both label classes. Reduce "
                "n_splits or add samples from the underrepresented class."
            )
        estimator = evaluator._make_estimator(model_name)
        if is_xgboost_model(model_name):
            sample_weight = sample_weights_for_training(
                labels[train_indices],
                config.sample_weight_mode,
            )
            estimator.fit(
                features[train_indices],
                labels[train_indices],
                classifier__sample_weight=sample_weight,
            )
        else:
            estimator.fit(features[train_indices], labels[train_indices])
        probabilities[validation_indices] = estimator.predict_proba(
            features[validation_indices]
        )[:, 1]
        validation_folds.append(validation_indices)
    return probabilities, validation_folds


def _metrics_for_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
    validation_folds: list[np.ndarray],
    threshold: float,
) -> dict[str, float | int]:
    predictions = probabilities >= threshold
    fold_accuracies = [
        float(accuracy_score(labels[fold], predictions[fold]))
        for fold in validation_folds
    ]
    true_negative, false_positive, false_negative, true_positive = (
        int(value)
        for value in confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    )
    return {
        "accuracy_mean": float(np.mean(fold_accuracies)),
        "accuracy_std": float(np.std(fold_accuracies)),
        "accuracy_oof": float(accuracy_score(labels, predictions)),
        "specificity": float(true_negative / (true_negative + false_positive)),
        "sensitivity": float(recall_score(labels, predictions, zero_division=0)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "true_negative": true_negative,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_positive": true_positive,
    }


def analyze_feature_combinations(
    dataset: pd.DataFrame,
    config: PipelineConfig,
    max_feature_sets: int = DEFAULT_MAX_FEATURE_SETS,
    checkpoint_path: Path | None = None,
    return_results: bool = True,
) -> pd.DataFrame | None:
    active_features = [
        name for name, enabled in config.feature_selection.items() if enabled
    ]
    feature_sets = _feature_combinations(
        active_features,
        max_feature_sets=max_feature_sets,
        random_state=config.random_state,
    )
    total_combinations = (1 << len(active_features)) - 1
    selection_method = (
        "exhaustive"
        if total_combinations <= max_feature_sets
        else f"stratified random sample, max {max_feature_sets}"
    )
    print(
        f"Active features: {len(active_features)}; testing {len(feature_sets)} "
        f"of {total_combinations} possible combinations ({selection_method}).",
        flush=True,
    )
    labels = dataset["label"].to_numpy(dtype=np.int64)
    evaluator = ModelEvaluator(config)
    records: list[dict[str, Any]] = []
    connection = (
        _open_checkpoint(
            checkpoint_path,
            dataset,
            config,
            active_features,
            max_feature_sets,
        )
        if checkpoint_path is not None
        else None
    )
    try:
        evaluation_jobs = (
            (combination_number, feature_set, model_name)
            for combination_number, feature_set in enumerate(feature_sets, start=1)
            for model_name in sorted(config.classification_models)
        )
        for combination_number, feature_set, model_name in evaluation_jobs:
            feature_set_id = f"F{combination_number:06d}"
            if connection is not None:
                completed_thresholds = connection.execute(
                    "SELECT COUNT(*) FROM threshold_results "
                    "WHERE model = ? AND feature_set_id = ?",
                    (model_name, feature_set_id),
                ).fetchone()[0]
                if completed_thresholds == len(THRESHOLDS):
                    continue
                if completed_thresholds:
                    connection.execute(
                        "DELETE FROM threshold_results "
                        "WHERE model = ? AND feature_set_id = ?",
                        (model_name, feature_set_id),
                    )
                    connection.commit()
            if combination_number == 1 or combination_number % 50 == 0:
                print(
                    f"{model_name}: feature set {combination_number}/"
                    f"{len(feature_sets)} ({len(feature_set)} features)",
                    flush=True,
                )
            probabilities, validation_folds = _out_of_fold_probabilities(
                dataset,
                feature_set,
                model_name,
                config,
                evaluator,
            )
            auc_score = float(roc_auc_score(labels, probabilities))
            feature_rows: list[dict[str, Any]] = []
            for threshold in THRESHOLDS:
                metrics = _metrics_for_threshold(
                    labels,
                    probabilities,
                    validation_folds,
                    threshold,
                )
                feature_rows.append(
                    {
                        "model": model_name,
                        "feature_set_id": feature_set_id,
                        "feature_count": len(feature_set),
                        "features": ", ".join(feature_set),
                        "active_feature_count": len(active_features),
                        "feature_set_selection": selection_method,
                        "threshold": threshold,
                        **metrics,
                        "roc_auc": auc_score,
                    }
                )
            if connection is None:
                records.extend(feature_rows)
            else:
                connection.execute(
                    """
                    INSERT OR REPLACE INTO feature_sets
                    (model, feature_set_id, feature_count, features,
                     active_feature_count, feature_set_selection)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        model_name,
                        feature_set_id,
                        len(feature_set),
                        ", ".join(feature_set),
                        len(active_features),
                        selection_method,
                    ),
                )
                connection.executemany(
                    """
                    INSERT OR REPLACE INTO threshold_results
                    (model, feature_set_id, threshold, accuracy_mean,
                     accuracy_std, accuracy_oof, specificity, sensitivity,
                     precision, f1, roc_auc, true_negative, false_positive,
                     false_negative, true_positive)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            row["model"],
                            row["feature_set_id"],
                            row["threshold"],
                            row["accuracy_mean"],
                            row["accuracy_std"],
                            row["accuracy_oof"],
                            row["specificity"],
                            row["sensitivity"],
                            row["precision"],
                            row["f1"],
                            row["roc_auc"],
                            row["true_negative"],
                            row["false_positive"],
                            row["false_negative"],
                            row["true_positive"],
                        )
                        for row in feature_rows
                    ],
                )
                connection.commit()
    finally:
        if connection is not None:
            connection.close()
    if checkpoint_path is not None:
        if not return_results:
            return None
        with closing(sqlite3.connect(checkpoint_path)) as saved_results:
            return pd.read_sql_query(
                """
                SELECT fs.model, fs.feature_set_id, fs.feature_count, fs.features,
                       fs.active_feature_count, fs.feature_set_selection,
                       tr.threshold, tr.accuracy_mean, tr.accuracy_std,
                       tr.accuracy_oof, tr.specificity, tr.sensitivity,
                       tr.precision, tr.f1, tr.roc_auc, tr.true_negative,
                       tr.false_positive, tr.false_negative, tr.true_positive
                FROM feature_sets fs
                JOIN threshold_results tr USING (model, feature_set_id)
                ORDER BY fs.model, fs.feature_set_id, tr.threshold
                """,
                saved_results,
            )
    return pd.DataFrame.from_records(records, columns=RESULT_COLUMNS)


def _best_per_feature_set(results: pd.DataFrame) -> pd.DataFrame:
    ordered = results.sort_values(
        [
            "model",
            "feature_set_id",
            "accuracy_mean",
            "specificity",
            "threshold",
        ],
        ascending=[True, True, False, False, True],
    )
    return ordered.drop_duplicates(["model", "feature_set_id"], keep="first")


def write_excel_report(
    results: pd.DataFrame,
    output_path: Path,
    config: PipelineConfig,
    sample_count: int,
    patient_count: int,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    best_results = _best_per_feature_set(results)
    instructions = pd.DataFrame(
        {
            "Item": [
                "Decision threshold",
                "Feature combinations",
                "Combination sampling",
                "Validation",
                "Sample unit",
                "Samples",
                "Patients",
                "Caution",
            ],
            "Description": [
                f"Fixed at {DECISION_THRESHOLD}; predict class 1 if probability >= {DECISION_THRESHOLD}.",
                "Every non-empty combination of features enabled in PipelineConfig.feature_selection.",
                "All combinations are tested when within the configured limit; otherwise all singletons and the full set are included plus deterministic random samples stratified by set size.",
                f"{config.n_splits}-fold GroupKFold, grouped by {config.sample_unit}.",
                config.sample_unit,
                sample_count,
                patient_count,
                "Feature sets are compared on the same out-of-fold results, so scores are exploratory and may be optimistic.",
            ],
        }
    )
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        for sheet_number, start in enumerate(
            range(0, len(results), EXCEL_SHEET_ROWS),
            start=1,
        ):
            results.iloc[start : start + EXCEL_SHEET_ROWS].to_excel(
                writer,
                sheet_name=f"Results {sheet_number:03d}",
                index=False,
            )
        for sheet_number, start in enumerate(
            range(0, len(best_results), EXCEL_SHEET_ROWS),
            start=1,
        ):
            best_results.iloc[start : start + EXCEL_SHEET_ROWS].to_excel(
                writer,
                sheet_name=f"Feature sets {sheet_number:03d}",
                index=False,
            )
        instructions.to_excel(writer, sheet_name="Read me", index=False)
        for worksheet in writer.book.worksheets:
            worksheet.freeze_panes = "A2"
            worksheet.auto_filter.ref = worksheet.dimensions
            for column_cells in worksheet.columns:
                column_letter = column_cells[0].column_letter
                width = min(
                    60,
                    max(
                        12,
                        max(len(str(cell.value or "")) for cell in column_cells) + 2,
                    ),
                )
                worksheet.column_dimensions[column_letter].width = width


def _write_query_sheets(
    workbook: Any,
    connection: sqlite3.Connection,
    query: str,
    sheet_prefix: str,
) -> None:
    from openpyxl.utils import get_column_letter

    cursor = connection.execute(query)
    headers = [column[0] for column in cursor.description]
    worksheet = None
    sheet_number = 0
    rows_in_sheet = 0
    for result_row in cursor:
        if worksheet is None or rows_in_sheet >= EXCEL_SHEET_ROWS:
            sheet_number += 1
            worksheet = workbook.create_sheet(f"{sheet_prefix} {sheet_number:03d}")
            worksheet.freeze_panes = "A2"
            worksheet.append(headers)
            rows_in_sheet = 1
        worksheet.append(list(result_row))
        rows_in_sheet += 1
    if worksheet is None:
        worksheet = workbook.create_sheet(f"{sheet_prefix} 001")
        worksheet.freeze_panes = "A2"
        worksheet.append(headers)
        rows_in_sheet = 1
    last_column = get_column_letter(len(headers))
    worksheet.auto_filter.ref = f"A1:{last_column}{rows_in_sheet}"


def write_checkpoint_excel_report(
    checkpoint_path: Path,
    output_path: Path,
    config: PipelineConfig | None = None,
    sample_count: int | str = "Not stored in checkpoint",
    patient_count: int | str = "Not stored in checkpoint",
) -> None:
    from openpyxl import Workbook

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(checkpoint_path)) as connection:
        connection.execute("BEGIN")
        metadata_row = connection.execute(
            "SELECT value FROM run_metadata WHERE key = 'run_signature'"
        ).fetchone()
        if metadata_row is None:
            raise ValueError(f"No analysis metadata found in {checkpoint_path}.")
        run_metadata = json.loads(metadata_row[0])
        sample_unit = run_metadata["sample_unit"]
        n_splits = run_metadata["n_splits"]
        saved_thresholds = tuple(
            float(value) for value in run_metadata.get("thresholds", THRESHOLDS)
        )
        threshold_description = (
            f"Fixed at {saved_thresholds[0]}; predict class 1 if probability >= "
            f"{saved_thresholds[0]}. No threshold search is performed."
            if len(saved_thresholds) == 1
            else (
                f"Thresholds from {min(saved_thresholds):.2f} to "
                f"{max(saved_thresholds):.2f}; predict class 1 if probability "
                ">= threshold."
            )
        )
        threshold_selection_description = (
            f"All feature sets use the fixed threshold {saved_thresholds[0]}."
            if len(saved_thresholds) == 1
            else (
                "Best row per model/feature set maximizes mean fold accuracy; "
                "specificity breaks ties."
            )
        )
        caution_description = (
            "Feature sets are compared on the same out-of-fold results, so scores "
            "are exploratory and may be optimistic."
            if len(saved_thresholds) == 1
            else (
                "Thresholds and feature sets are compared on the same out-of-fold "
                "results, so the best score is exploratory and may be optimistic."
            )
        )
        saved_models = ", ".join(run_metadata["models"])
        completed_feature_sets = connection.execute(
            "SELECT COUNT(*) FROM feature_sets"
        ).fetchone()[0]
        saved_rows = connection.execute(
            "SELECT COUNT(*) FROM threshold_results"
        ).fetchone()[0]
        workbook = Workbook(write_only=True)
        readme = workbook.create_sheet("Read me")
        readme.append(["Item", "Description"])
        for item, description in (
            (
                "Decision threshold",
                threshold_description,
            ),
            (
                "Class labels",
                ", ".join(
                    f"{class_name}={label}"
                    for class_name, label in run_metadata.get(
                        "class_label_mapping", {}
                    ).items()
                )
                or "Class encoding not stored.",
            ),
            (
                "Samples by class",
                ", ".join(
                    f"{class_name}={count}"
                    for class_name, count in run_metadata.get(
                        "samples_by_class", {}
                    ).items()
                )
                or "Class counts not stored.",
            ),
            (
                "Patients by class",
                ", ".join(
                    f"{class_name}={count}"
                    for class_name, count in run_metadata.get(
                        "patients_by_class", {}
                    ).items()
                )
                or "Class counts not stored.",
            ),
            (
                "Feature combinations",
                "Combinations of enabled features saved incrementally in the SQLite checkpoint.",
            ),
            ("Active features", len(run_metadata["active_features"])),
            ("Requested maximum feature sets", run_metadata["max_feature_sets"]),
            (
                "Validation",
                f"{n_splits}-fold GroupKFold, grouped by {sample_unit}.",
            ),
            ("Sample unit", sample_unit),
            ("Models", saved_models),
            (
                "Random Forest trees",
                run_metadata.get("random_forest_n_estimators", "Not applicable"),
            ),
            ("Completed feature sets", completed_feature_sets),
            ("Saved metric rows", saved_rows),
            (
                "Current snapshot",
                "Only feature sets fully committed to the SQLite checkpoint at export time are included.",
            ),
            ("Samples", sample_count),
            ("Patients", patient_count),
            ("Threshold selection", threshold_selection_description),
            (
                "Checkpoint",
                str(checkpoint_path.resolve()),
            ),
            (
                "Caution",
                caution_description,
            ),
        ):
            readme.append([item, description])
        readme.freeze_panes = "A2"

        if config is not None and (
            config.sample_unit != sample_unit
            or config.n_splits != n_splits
            or sorted(config.classification_models) != run_metadata["models"]
        ):
            readme.append(
                [
                    "Warning",
                    "Current PipelineConfig differs from the checkpoint; report settings above are read from the checkpoint.",
                ]
            )

        _write_query_sheets(
            workbook,
            connection,
            """
            SELECT fs.model, fs.feature_set_id, fs.feature_count, fs.features,
                   fs.active_feature_count, fs.feature_set_selection,
                   tr.threshold, tr.accuracy_mean, tr.accuracy_std,
                   tr.accuracy_oof, tr.specificity, tr.sensitivity,
                   tr.precision, tr.f1, tr.roc_auc, tr.true_negative,
                   tr.false_positive, tr.false_negative, tr.true_positive
            FROM feature_sets fs
            JOIN threshold_results tr USING (model, feature_set_id)
            ORDER BY fs.model, fs.feature_set_id, tr.threshold
            """,
            "Results",
        )
        _write_query_sheets(
            workbook,
            connection,
            """
            SELECT model, feature_set_id, feature_count, features,
                   active_feature_count, feature_set_selection, threshold,
                   accuracy_mean, accuracy_std, accuracy_oof, specificity,
                   sensitivity, precision, f1, roc_auc, true_negative,
                   false_positive, false_negative, true_positive
            FROM (
                SELECT fs.model, fs.feature_set_id, fs.feature_count, fs.features,
                       fs.active_feature_count, fs.feature_set_selection,
                       tr.threshold, tr.accuracy_mean, tr.accuracy_std,
                       tr.accuracy_oof, tr.specificity, tr.sensitivity,
                       tr.precision, tr.f1, tr.roc_auc, tr.true_negative,
                       tr.false_positive, tr.false_negative, tr.true_positive,
                       ROW_NUMBER() OVER (
                           PARTITION BY fs.model, fs.feature_set_id
                           ORDER BY tr.accuracy_mean DESC,
                                    tr.specificity DESC,
                                    tr.threshold ASC
                       ) AS ranking
                FROM feature_sets fs
                JOIN threshold_results tr USING (model, feature_set_id)
            )
            WHERE ranking = 1
            ORDER BY model, feature_set_id
            """,
            "Best sets",
        )
        workbook.save(output_path)


def main() -> None:
    config = PipelineConfig()
    config.classification_models = list(ANALYSIS_MODELS)
    max_sets_that_fit = (EXCEL_MAX_ROWS - 1) // (
        len(THRESHOLDS) * len(config.classification_models)
    )
    parser = argparse.ArgumentParser(
        description=(
            f"Compare active feature combinations using XGBoost at the fixed "
            f"decision threshold {DECISION_THRESHOLD}."
        )
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent
        / "feature_threshold_analysis_xgboost.xlsx",
        help="Excel output path (default: feature_threshold_analysis_xgboost.xlsx).",
    )
    parser.add_argument(
        "--max-feature-sets",
        type=int,
        default=max_sets_that_fit,
        help=(
            "Maximum unique feature combinations to evaluate; defaults to the "
            f"Excel one-sheet limit for XGBoost ({max_sets_that_fit})."
        ),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help=(
            "SQLite checkpoint path (default: next to the Excel output, suffixed "
            f"with threshold {DECISION_THRESHOLD})."
        ),
    )
    parser.add_argument(
        "--export-checkpoint",
        action="store_true",
        help="Export the current checkpoint to Excel without starting/resuming analysis.",
    )
    args = parser.parse_args()

    checkpoint_path = args.checkpoint or args.output.with_name(
        f"{args.output.stem}_threshold_{DECISION_THRESHOLD:.1f}.checkpoint.sqlite3"
    )
    if args.export_checkpoint:
        if not checkpoint_path.is_file():
            parser.error(f"Checkpoint file does not exist: {checkpoint_path}")
        write_checkpoint_excel_report(
            checkpoint_path,
            args.output,
        )
        print(f"\nExcel snapshot saved to: {args.output.resolve()}")
        return

    active_count = sum(config.feature_selection.values())
    if active_count == 0:
        parser.error("Enable at least one feature in PipelineConfig.feature_selection.")
    minimum_set_count = active_count + int(active_count > 1)
    if args.max_feature_sets < minimum_set_count:
        parser.error(
            "--max-feature-sets must be at least the number of enabled features "
            "plus one (for the full feature set)."
        )
    dataset = DatasetBuilder(
        config,
        preprocessor=ImagePreprocessor(config),
        segmenter=GlandSegmenter(config),
        feature_extractor=FeatureExtractor(
            config.feature_selection,
            pixel_size_um=config.pixel_size_um,
        ),
    ).build()
    analyze_feature_combinations(
        dataset,
        config,
        max_feature_sets=args.max_feature_sets,
        checkpoint_path=checkpoint_path,
        return_results=False,
    )
    write_checkpoint_excel_report(
        checkpoint_path,
        args.output,
        config,
        sample_count=len(dataset),
        patient_count=int(dataset["patient_id"].nunique()),
    )
    print(f"\nExcel report saved to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
