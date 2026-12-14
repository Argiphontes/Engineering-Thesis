"""Compare classifiers using the configured features and patient-grouped CV.

Run from the repository root with:
    python -m compare_models

To evaluate a previously exported feature table instead:
    python -m compare_models --input Datasets/features_patient_level.csv
"""

import argparse
import importlib
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import PipelineConfig
from dataset import DatasetBuilder
from features import FeatureExtractor
from preprocessing import ImagePreprocessor
from sample_weights import sample_weights_for_training
from segmentation import GlandSegmenter


IDENTIFIER_COLUMNS = {
    "image_id",
    "patient_id",
    "patient_image_id",
    "image_path",
    "source_dataset",
    "label",
}
METRICS = ("accuracy", "precision", "recall", "f1", "roc_auc")


def _patient_groups(patient_ids: pd.Series) -> np.ndarray:
    groups: list[str] = []
    for value in patient_ids.astype(str):
        patient_id = value.strip()
        namespace, separator, patient_token = patient_id.rpartition(":")
        match = re.match(r"(\d{3})", patient_token)
        if match is None:
            raise ValueError(
                "Patient IDs must begin with a three-digit prefix "
                "(or use '<source>:<three-digit-prefix>')."
            )
        prefix = match.group(1)
        groups.append(f"{namespace}:{prefix}" if separator else prefix)
    return np.asarray(groups, dtype=object)


def _make_models(random_state: int, svm_kernel: str) -> tuple[dict[str, Any], str | None]:
    models: dict[str, Any] = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=random_state,
            class_weight="balanced",
            n_jobs=-1,
        ),
        "Support Vector Machine": SVC(
            kernel=svm_kernel,
            class_weight="balanced",
            random_state=random_state,
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=random_state),
        "AdaBoost": AdaBoostClassifier(random_state=random_state),
        "Naive Bayes": GaussianNB(),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=200,
            random_state=random_state,
            class_weight="balanced",
            n_jobs=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            random_state=random_state
        ),
    }

    try:
        xgboost = importlib.import_module("xgboost")
    except ImportError:
        return models, "Not installed; install the optional 'xgboost' package."

    models["XGBoost"] = xgboost.XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=random_state,
        n_jobs=-1,
        eval_metric="logloss",
    )
    return models, None


def evaluate_models(
    dataset: pd.DataFrame,
    n_splits: int,
    random_state: int,
    svm_kernel: str,
    sample_weight_mode: str = "equal",
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], str | None]:
    """Return model summary, per-fold scores, feature names, and XGBoost status."""
    required_columns = {"patient_id", "label"}
    missing_columns = required_columns.difference(dataset.columns)
    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )
    if dataset["patient_id"].isna().any() or dataset["label"].isna().any():
        raise ValueError("Patient IDs and labels must not be empty.")

    feature_columns = [
        column for column in dataset.columns if column not in IDENTIFIER_COLUMNS
    ]
    if not feature_columns:
        raise ValueError("Dataset must contain at least one feature column.")
    try:
        features = dataset.loc[:, feature_columns].apply(pd.to_numeric, errors="raise")
    except (TypeError, ValueError) as error:
        raise ValueError("All feature columns must contain numeric values.") from error
    features = features.replace([np.inf, -np.inf], np.nan)

    labels = pd.to_numeric(dataset["label"], errors="raise").to_numpy()
    if not np.isfinite(labels).all() or not np.isin(labels, (0, 1)).all():
        raise ValueError("Labels must be binary: 0 (negative) or 1 (positive).")
    labels = labels.astype(np.int64)
    if np.unique(labels).size != 2:
        raise ValueError("Evaluation requires examples from both label classes.")

    groups = _patient_groups(dataset["patient_id"])
    patient_label_counts = (
        pd.DataFrame({"group": groups, "label": labels})
        .groupby("group")["label"]
        .nunique()
    )
    if (patient_label_counts != 1).any():
        raise ValueError("Each patient group must have one label.")
    if len(np.unique(groups)) < n_splits:
        raise ValueError(
            f"n_splits={n_splits} exceeds the {len(np.unique(groups))} "
            "available patient groups."
        )

    cv = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    models, xgboost_status = _make_models(random_state, svm_kernel)
    fold_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for model_name, classifier in models.items():
        steps: list[tuple[str, Any]] = [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True))
        ]
        if model_name == "Support Vector Machine":
            steps.append(("scaler", StandardScaler()))
        steps.append(("classifier", classifier))
        estimator = Pipeline(steps)

        for fold_number, (train_indices, test_indices) in enumerate(
            cv.split(features, labels, groups=groups),
            start=1,
        ):
            if np.unique(labels[train_indices]).size != 2:
                raise ValueError(
                    f"Fold {fold_number} training data does not contain both "
                    "classes. Reduce n_splits or add patient groups."
                )
            if np.unique(labels[test_indices]).size != 2:
                raise ValueError(
                    f"Fold {fold_number} validation data does not contain both "
                    "classes. Reduce n_splits or add patient groups."
                )

            if model_name == "XGBoost":
                sample_weight = sample_weights_for_training(
                    labels[train_indices],
                    sample_weight_mode,
                )
                estimator.fit(
                    features.iloc[train_indices],
                    labels[train_indices],
                    classifier__sample_weight=sample_weight,
                )
            else:
                estimator.fit(features.iloc[train_indices], labels[train_indices])
            predictions = estimator.predict(features.iloc[test_indices])
            if model_name == "Support Vector Machine":
                decision_scores = estimator.decision_function(
                    features.iloc[test_indices]
                )
            else:
                decision_scores = estimator.predict_proba(
                    features.iloc[test_indices]
                )[:, 1]
            fold_rows.append(
                {
                    "model": model_name,
                    "fold": fold_number,
                    "accuracy": float(
                        accuracy_score(labels[test_indices], predictions)
                    ),
                    "precision": float(
                        precision_score(
                            labels[test_indices], predictions, zero_division=0
                        )
                    ),
                    "recall": float(
                        recall_score(labels[test_indices], predictions, zero_division=0)
                    ),
                    "f1": float(
                        f1_score(labels[test_indices], predictions, zero_division=0)
                    ),
                    "roc_auc": float(
                        roc_auc_score(labels[test_indices], decision_scores)
                    ),
                }
            )

    fold_results = pd.DataFrame(fold_rows)
    for model_name, model_folds in fold_results.groupby("model", sort=False):
        row: dict[str, Any] = {
            "model": model_name,
            "status": "evaluated",
            "samples": len(dataset),
            "patient_groups": len(np.unique(groups)),
            "feature_count": len(feature_columns),
        }
        for metric in METRICS:
            row[f"{metric}_mean"] = float(model_folds[metric].mean())
            row[f"{metric}_std"] = float(model_folds[metric].std(ddof=0))
        summary_rows.append(row)

    if xgboost_status is not None:
        summary_rows.append(
            {
                "model": "XGBoost",
                "status": "skipped",
                "details": xgboost_status,
                "samples": len(dataset),
                "patient_groups": len(np.unique(groups)),
                "feature_count": len(feature_columns),
            }
        )

    summary = pd.DataFrame(summary_rows)
    return summary, fold_results, feature_columns, xgboost_status


def _build_dataset(config: PipelineConfig) -> pd.DataFrame:
    feature_extractor = FeatureExtractor(
        config.feature_selection,
        pixel_size_um=config.pixel_size_um,
    )
    return DatasetBuilder(
        config,
        preprocessor=ImagePreprocessor(config),
        segmenter=GlandSegmenter(config),
        feature_extractor=feature_extractor,
    ).build()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare classifiers using patient-grouped cross-validation."
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="Optional CSV with patient_id, label, and numeric feature columns. "
        "Without it, the configured image dataset is built.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "model_comparison.xlsx",
        help="Excel output path (default: model_comparison.xlsx).",
    )
    parser.add_argument("--splits", type=int, default=None, help="CV fold count.")
    args = parser.parse_args()

    config = PipelineConfig()
    n_splits = args.splits if args.splits is not None else config.n_splits
    if n_splits < 2:
        parser.error("--splits must be at least 2.")
    dataset = pd.read_csv(args.input) if args.input else _build_dataset(config)

    summary, fold_results, feature_columns, xgboost_status = evaluate_models(
        dataset,
        n_splits=n_splits,
        random_state=config.random_state,
        svm_kernel=config.svm_kernel,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(args.output, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="Model summary", index=False)
        fold_results.to_excel(writer, sheet_name="Fold results", index=False)
        pd.DataFrame({"feature": feature_columns}).to_excel(
            writer, sheet_name="Features", index=False
        )

    print(summary.to_string(index=False))
    if xgboost_status is not None:
        print(f"XGBoost skipped: {xgboost_status}")
    print(f"Excel results saved to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
