from pathlib import Path
import re
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from config import PipelineConfig
from sample_weights import is_xgboost_model, sample_weights_for_training


class ModelEvaluator:
    def __init__(
        self,
        config: PipelineConfig,
        cv_splitter: GroupKFold | StratifiedGroupKFold | None = None,
    ) -> None:
        self.config = config
        self.cv_splitter = cv_splitter

    def evaluate(
        self,
        dataset: pd.DataFrame,
        output_dir: Path | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Evaluate models with grouped OOF predictions and create plots.

        The decision threshold maximizes mean fold accuracy, with specificity as
        the tie-breaker. Folds are grouped by three-digit patient ID prefix and
        source namespace when present. Tile-level datasets also receive
        majority-vote patient metrics.
        If ``output_dir`` is given, plots are saved there.
        """
        sample_id_column = f"{self.config.sample_unit}_id"
        required_columns = {"patient_id", "label"}
        if self.config.sample_unit == "image":
            required_columns.add(sample_id_column)
        missing = required_columns.difference(dataset.columns)
        if missing:
            missing_columns = ", ".join(sorted(missing))
            raise ValueError(f"Missing {self.config.sample_unit} dataset columns: {missing_columns}")
        if dataset["patient_id"].isna().any():
            raise ValueError("Patient IDs must not be empty.")
        if dataset["patient_id"].astype(str).str.strip().eq("").any():
            raise ValueError("Patient IDs must not be empty.")
        if self.config.sample_unit == "image" and dataset[sample_id_column].isna().any():
            raise ValueError("Image IDs must not be empty.")

        identifier_columns = {"patient_id", "image_id", "label", "source_dataset"}
        feature_columns = [
            column for column in dataset.columns if column not in identifier_columns
        ]
        if not feature_columns:
            raise ValueError("The dataset must contain at least one feature column.")
        features = dataset.loc[:, feature_columns].to_numpy(dtype=float)
        labels = dataset["label"].to_numpy(dtype=np.int64)
        groups = self._patient_prefix_groups(dataset["patient_id"])
        if not np.isin(labels, (0, 1)).all():
            raise ValueError("Labels must be binary: 0 (negative) or 1 (positive).")
        if np.unique(labels).size != 2:
            raise ValueError("Evaluation requires examples from both label classes.")
        patient_label_counts = pd.DataFrame(
            {"group": groups, "label": labels}
        ).groupby("group")["label"].nunique()
        if (patient_label_counts != 1).any():
            raise ValueError("Each patient group must have one label.")
        unique_groups = np.unique(groups)
        if len(unique_groups) < self.config.n_splits:
            raise ValueError(
                f"GroupKFold n_splits={self.config.n_splits} exceeds the "
                f"{len(unique_groups)} available patient ID prefixes."
            )
        cv = (
            self.cv_splitter
            if self.cv_splitter is not None
            else GroupKFold(n_splits=self.config.n_splits)
        )
        results: dict[str, dict[str, Any]] = {}
        if output_dir is not None:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

        for model_name in self.config.classification_models:
            estimator = self._make_estimator(model_name)
            fold_accuracies: list[float] = []
            fold_f1_scores: list[float] = []
            probabilities = np.empty(labels.shape[0], dtype=float)
            validation_folds: list[np.ndarray] = []
            feature_importances: list[np.ndarray] = []

            for train_indices, validation_indices in cv.split(
                features,
                labels,
                groups=groups,
            ):
                if np.unique(labels[train_indices]).size != 2:
                    raise ValueError(
                        "Each GroupKFold training split must contain both label "
                        "classes. Reduce n_splits or add samples from the "
                        "underrepresented class."
                    )
                if is_xgboost_model(model_name):
                    sample_weight = sample_weights_for_training(
                        labels[train_indices],
                        self.config.sample_weight_mode,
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
                if model_name.casefold().replace(" ", "") in {
                    "randomforest",
                    "randomforestclassifier",
                }:
                    classifier = estimator.named_steps["classifier"]
                    feature_importances.append(classifier.feature_importances_)

            decision_threshold = self._select_decision_threshold(
                labels,
                probabilities,
                validation_folds,
            )
            predictions = (probabilities >= decision_threshold).astype(np.int64)
            for validation_indices in validation_folds:
                fold_labels = labels[validation_indices]
                fold_predictions = predictions[validation_indices]
                fold_accuracies.append(
                    float(accuracy_score(fold_labels, fold_predictions))
                )
                fold_f1_scores.append(
                    float(f1_score(fold_labels, fold_predictions, zero_division=0))
                )

            matrix = confusion_matrix(labels, predictions, labels=[0, 1])
            true_negative, false_positive, _, _ = (
                int(value) for value in matrix.ravel()
            )
            false_positive_rate, true_positive_rate, thresholds = roc_curve(
                labels,
                probabilities,
                pos_label=1,
            )
            model_auc = float(auc(false_positive_rate, true_positive_rate))
            tile_metrics = self._metric_summary(labels, predictions, probabilities)
            patient_labels, patient_predictions, patient_probabilities = (
                self._majority_vote_patients(
                    groups,
                    labels,
                    predictions,
                    probabilities,
                    decision_threshold,
                )
            )
            patient_metrics = self._metric_summary(
                patient_labels,
                patient_predictions,
                patient_probabilities,
            )
            roc_figure, roc_axis = plt.subplots()
            roc_axis.plot(
                false_positive_rate,
                true_positive_rate,
                label=f"{model_name} (AUC = {model_auc:.3f})",
            )
            roc_axis.plot([0, 1], [0, 1], linestyle="--", color="gray")
            roc_axis.set(
                xlabel="False Positive Rate",
                ylabel="True Positive Rate",
                title=f"ROC curve - {model_name}",
            )
            roc_axis.legend(loc="lower right")
            roc_figure.tight_layout()

            results[model_name] = {
                "accuracy_mean": float(np.mean(fold_accuracies)),
                "accuracy_std": float(np.std(fold_accuracies)),
                "f1_mean": float(np.mean(fold_f1_scores)),
                "f1_std": float(np.std(fold_f1_scores)),
                "sensitivity": float(
                    recall_score(labels, predictions, pos_label=1, zero_division=0)
                ),
                "specificity": float(true_negative / (true_negative + false_positive)),
                "decision_threshold": decision_threshold,
                "confusion_matrix": matrix,
                "roc_auc": model_auc,
                "tile_level": tile_metrics,
                "patient_level": patient_metrics,
                "roc_curve": {
                    "false_positive_rate": false_positive_rate,
                    "true_positive_rate": true_positive_rate,
                    "thresholds": thresholds,
                },
                "roc_figure": roc_figure,
            }
            if output_dir is not None:
                roc_figure.savefig(
                    output_dir / f"{model_name.casefold().replace(' ', '_')}_roc.png",
                    dpi=150,
                    bbox_inches="tight",
                )

            if feature_importances:
                mean_importances = np.mean(feature_importances, axis=0)
                sorted_indices = np.argsort(mean_importances)
                importance_figure, importance_axis = plt.subplots(
                    figsize=(8, max(4, len(feature_columns) * 0.25))
                )
                importance_axis.barh(
                    np.asarray(feature_columns)[sorted_indices],
                    mean_importances[sorted_indices],
                )
                importance_axis.set(
                    xlabel="Feature importance",
                    title="Random Forest feature importance",
                )
                importance_figure.tight_layout()
                results[model_name]["feature_importances"] = mean_importances
                results[model_name]["feature_importance_figure"] = importance_figure
                if output_dir is not None:
                    importance_figure.savefig(
                        output_dir / "random_forest_feature_importance.png",
                        dpi=150,
                        bbox_inches="tight",
                    )
        return results

    @staticmethod
    def _patient_prefix_groups(patient_ids: pd.Series) -> np.ndarray:
        groups: list[str] = []
        for value in patient_ids.astype(str):
            patient_id = value.strip()
            namespace, separator, patient_token = patient_id.rpartition(":")
            match = re.match(r"(\d{3})", patient_token)
            if match is None:
                raise ValueError(
                    "Patient IDs must begin with a three-digit prefix "
                    "(or use the format '<source>:<three-digit-prefix>')."
                )
            prefix = match.group(1)
            groups.append(f"{namespace}:{prefix}" if separator else prefix)
        return np.asarray(groups, dtype=object)

    @staticmethod
    def _metric_summary(
        labels: np.ndarray,
        predictions: np.ndarray,
        probabilities: np.ndarray,
    ) -> dict[str, float]:
        matrix = confusion_matrix(labels, predictions, labels=[0, 1])
        true_negative, false_positive, _, _ = (
            int(value) for value in matrix.ravel()
        )
        return {
            "accuracy": float(accuracy_score(labels, predictions)),
            "sensitivity": float(
                recall_score(labels, predictions, pos_label=1, zero_division=0)
            ),
            "specificity": float(
                true_negative / (true_negative + false_positive)
                if true_negative + false_positive
                else 0.0
            ),
            "f1": float(f1_score(labels, predictions, zero_division=0)),
            "roc_auc": float(roc_auc_score(labels, probabilities)),
        }

    @staticmethod
    def _majority_vote_patients(
        groups: np.ndarray,
        labels: np.ndarray,
        predictions: np.ndarray,
        probabilities: np.ndarray,
        decision_threshold: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        patient_labels: list[int] = []
        patient_predictions: list[int] = []
        patient_probabilities: list[float] = []
        for group in np.unique(groups):
            indices = np.flatnonzero(groups == group)
            votes = np.bincount(predictions[indices], minlength=2)
            patient_labels.append(int(labels[indices[0]]))
            if votes[0] == votes[1]:
                patient_predictions.append(
                    int(float(probabilities[indices].mean()) >= decision_threshold)
                )
            else:
                patient_predictions.append(int(votes[1] > votes[0]))
            patient_probabilities.append(float(probabilities[indices].mean()))
        return (
            np.asarray(patient_labels, dtype=np.int64),
            np.asarray(patient_predictions, dtype=np.int64),
            np.asarray(patient_probabilities, dtype=float),
        )

    @staticmethod
    def _select_decision_threshold(
        labels: np.ndarray,
        probabilities: np.ndarray,
        validation_folds: list[np.ndarray],
    ) -> float:
        candidates = np.append(
            np.unique(probabilities),
            np.nextafter(np.max(probabilities), np.inf),
        )
        best_threshold = float(candidates[0])
        best_score = (-1.0, -1.0, -np.inf, -np.inf)

        for threshold in candidates:
            predictions = probabilities >= threshold
            true_negative = int(np.sum((labels == 0) & ~predictions))
            false_positive = int(np.sum((labels == 0) & predictions))
            accuracy = float(
                np.mean(
                    [
                        accuracy_score(labels[fold], predictions[fold])
                        for fold in validation_folds
                    ]
                )
            )
            specificity = true_negative / (true_negative + false_positive)
            score = (
                accuracy,
                specificity,
                -abs(float(threshold) - 0.5),
                -float(threshold),
            )
            if score > best_score:
                best_score = score
                best_threshold = float(threshold)
        return best_threshold

    def _make_estimator(self, model_name: str) -> Pipeline:
        normalized_name = model_name.casefold().replace(" ", "").replace("_", "")
        if normalized_name == "svm":
            classifier = CalibratedClassifierCV(
                estimator=SVC(
                    kernel=self.config.svm_kernel,
                    random_state=self.config.random_state,
                    class_weight="balanced",
                ),
                cv=2,
                ensemble=False,
            )
        elif normalized_name in {"randomforest", "randomforestclassifier"}:
            classifier = RandomForestClassifier(
                n_estimators=self.config.random_forest_n_estimators,
                random_state=self.config.random_state,
                n_jobs=-1,
                class_weight="balanced",
            )
        elif normalized_name in {"gradientboosting", "gradientboostingclassifier"}:
            classifier = GradientBoostingClassifier(
                random_state=self.config.random_state,
            )
        elif normalized_name in {"xgboost", "xgb"}:
            classifier = XGBClassifier(
                n_estimators=100,
                max_depth=2,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=self.config.random_state,
                n_jobs=-1,
                eval_metric="logloss",
            )
        elif normalized_name in {"logisticregression", "logreg"}:
            class_weight = (
                "balanced"
                if getattr(self.config, "sample_weight_mode", "equal") == "balanced"
                else None
            )
            classifier = LogisticRegression(
                max_iter=1000,
                class_weight=class_weight,
                random_state=self.config.random_state,
            )
        else:
            raise ValueError(
                f"Unknown model: {model_name}. Choose SVM, RandomForest, "
                "GradientBoosting, XGBoost, or LogisticRegression."
            )
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", classifier),
            ]
        )