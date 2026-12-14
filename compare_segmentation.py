"""Compare segmentation settings with the same patient-grouped CV procedure.

Run from the project root with:
    python -m compare_segmentation
"""

import argparse
import csv
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Any

from config import PipelineConfig
from dataset import DatasetBuilder
from evaluation import ModelEvaluator
from features import FeatureExtractor
from preprocessing import ImagePreprocessor
from segmentation import GlandSegmenter


def _experiment_configs(config: PipelineConfig) -> list[tuple[str, PipelineConfig]]:
    experiments = [
        (
            "otsu_thresholding",
            replace(config, segmentation_method="otsu_thresholding"),
        )
    ]
    for min_distance in (5, 10, 20):
        experiments.append(
            (
                f"watershed (min_distance={min_distance})",
                replace(
                    config,
                    segmentation_method="watershed",
                    watershed_min_distance=min_distance,
                ),
            )
        )
    return experiments


def run_comparison(
    output_path: Path,
    config: PipelineConfig | None = None,
) -> list[dict[str, Any]]:
    base_config = config or PipelineConfig()
    results: list[dict[str, Any]] = []
    baseline_metrics: dict[str, dict[str, Any]] = {}

    for name, experiment_config in _experiment_configs(base_config):
        print(f"Uruchamiam: {name}", flush=True)
        started = perf_counter()
        dataset = DatasetBuilder(
            experiment_config,
            preprocessor=ImagePreprocessor(experiment_config),
            segmenter=GlandSegmenter(experiment_config),
            feature_extractor=FeatureExtractor(
                experiment_config.feature_selection,
                pixel_size_um=experiment_config.pixel_size_um,
            ),
        ).build()
        metrics = ModelEvaluator(experiment_config).evaluate(dataset)
        elapsed_seconds = perf_counter() - started

        if experiment_config.segmentation_method == "otsu_thresholding":
            baseline_metrics = metrics

        for model_name, scores in metrics.items():
            baseline = baseline_metrics.get(model_name, {})
            row = {
                "experiment": name,
                "segmentation_method": experiment_config.segmentation_method,
                "watershed_min_distance": (
                    experiment_config.watershed_min_distance
                    if experiment_config.segmentation_method == "watershed"
                    else ""
                ),
                "model": model_name,
                "sample_unit": experiment_config.sample_unit,
                "images": len(dataset),
                "patients": int(dataset["patient_id"].nunique()),
                "accuracy_mean": scores["accuracy_mean"],
                "accuracy_std": scores["accuracy_std"],
                "f1_mean": scores["f1_mean"],
                "f1_std": scores["f1_std"],
                "delta_accuracy_vs_otsu": (
                    scores["accuracy_mean"] - baseline["accuracy_mean"]
                    if baseline
                    else 0.0
                ),
                "delta_f1_vs_otsu": (
                    scores["f1_mean"] - baseline["f1_mean"] if baseline else 0.0
                ),
                "runtime_seconds": elapsed_seconds,
            }
            results.append(row)
            print(
                f"  {model_name}: accuracy={scores['accuracy_mean']:.3f} "
                f"(+/- {scores['accuracy_std']:.3f}), "
                f"F1={scores['f1_mean']:.3f} (+/- {scores['f1_std']:.3f}), "
                f"delta vs Otsu: accuracy={row['delta_accuracy_vs_otsu']:+.3f}, "
                f"F1={row['delta_f1_vs_otsu']:+.3f}"
            )

    if not baseline_metrics:
        raise RuntimeError("The Otsu baseline did not produce evaluation results.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(results[0])
    with output_path.open("w", newline="", encoding="utf-8-sig") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"\nZapisano porównanie: {output_path.resolve()}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare Otsu and Watershed segmentation settings."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("segmentation_comparison.csv"),
        help="CSV output path (default: ./segmentation_comparison.csv)",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=PipelineConfig().n_splits,
        help="Number of patient-grouped cross-validation folds.",
    )
    args = parser.parse_args()
    if args.n_splits < 2:
        parser.error("--n-splits must be at least 2")

    run_comparison(args.output, replace(PipelineConfig(), n_splits=args.n_splits))


if __name__ == "__main__":
    main()
