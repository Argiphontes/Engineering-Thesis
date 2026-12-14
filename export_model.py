import argparse
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.model_selection import StratifiedGroupKFold

from config import PipelineConfig
from dataset import DatasetBuilder
from evaluation import ModelEvaluator
from features import FeatureExtractor
from preprocessing import ImagePreprocessor
from segmentation import GlandSegmenter
from sample_weights import is_xgboost_model, sample_weights_for_training


def export_model(
    config: PipelineConfig,
    output_path: Path,
    decision_threshold: float | None = None,
) -> Path:
    if decision_threshold is not None:
        if not np.isfinite(decision_threshold):
            raise ValueError("Decision threshold must be a finite number.")
        if not 0.0 <= decision_threshold <= 1.0:
            raise ValueError("Decision threshold must be between 0.0 and 1.0.")

    dataset = DatasetBuilder(
        config,
        preprocessor=ImagePreprocessor(config),
        segmenter=GlandSegmenter(config),
        feature_extractor=FeatureExtractor(
            config.feature_selection,
            pixel_size_um=config.pixel_size_um,
        ),
    ).build()

    feature_columns = [
        column
        for column in dataset.columns
        if column not in {"patient_id", "image_id", "label", "source_dataset"}
    ]
    if not feature_columns:
        raise ValueError("The dataset does not contain any selected features.")
    if len(config.classification_models) != 1:
        raise ValueError(
            "Export requires exactly one model in config.classification_models."
        )

    model_name = next(iter(config.classification_models))
    evaluator = ModelEvaluator(
        config,
        cv_splitter=StratifiedGroupKFold(
            n_splits=config.n_splits,
            shuffle=True,
            random_state=config.random_state,
        ),
    )
    results = evaluator.evaluate(dataset)
    if decision_threshold is None:
        decision_threshold = results[model_name]["decision_threshold"]

    model = evaluator._make_estimator(model_name)
    model_features = dataset.loc[:, feature_columns].to_numpy(dtype=float)
    model_labels = dataset["label"].to_numpy(dtype=np.int64)
    if is_xgboost_model(model_name):
        sample_weight = sample_weights_for_training(
            model_labels,
            config.sample_weight_mode,
        )
        model.fit(
            model_features,
            model_labels,
            classifier__sample_weight=sample_weight,
        )
    else:
        model.fit(model_features, model_labels)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "model_name": model_name,
            "feature_columns": feature_columns,
            "decision_threshold": decision_threshold,
            "sample_unit": config.sample_unit,
            "sample_weight_mode": config.sample_weight_mode,
            "feature_selection": config.feature_selection,
            "config": config,
            "scikit_learn_version": sklearn.__version__,
            "threshold_cv": {
                "splitter": "StratifiedGroupKFold",
                "n_splits": config.n_splits,
                "shuffle": True,
                "random_state": config.random_state,
            },
        },
        output_path,
    )
    return output_path.resolve()


def main() -> None:
    config = PipelineConfig()
    parser = argparse.ArgumentParser(
        description="Train the configured classifier and export it with joblib."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "trained_model.joblib",
        help="Output model path (default: trained_model.joblib).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=config.num_workers,
        help=f"Image-processing worker processes (default: {config.num_workers}).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Custom decision threshold from 0.0 to 1.0 (default: threshold selected by cross-validation).",
    )
    parser.add_argument(
        "--weight-mode",
        choices=("equal", "balanced"),
        default=config.sample_weight_mode,
        help="Patient-level XGBoost sample weighting (default: equal).",
    )
    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be at least 1.")
    if args.threshold is not None and not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between 0.0 and 1.0.")
    config.num_workers = args.workers
    config.sample_weight_mode = args.weight_mode
    output_path = export_model(config, args.output, args.threshold)
    bundle = joblib.load(output_path)
    threshold = float(bundle["decision_threshold"])
    print(f"Model exported to: {output_path}")
    print(f"Decision threshold: {threshold:.4f}")


if __name__ == "__main__":
    main()
