# H&E Image Classification Pipeline

Binary classification of feline H&E histopathology images: **LGITL → 0**,
**LPE → 1**. A classical ML classifier (scikit-learn / XGBoost) trained on
handcrafted features from segmented cell nuclei (InstanSeg is the only
deep-learning component, used for segmentation).

## Pipeline

```
images -> preprocessing -> nuclei segmentation -> feature extraction
        (stain norm.,       (InstanSeg /          (morphology, texture,
         Gaussian blur)      watershed / Otsu /    topology, densities;
                              Canny)                697 features supported)
                                                    |
dataset (one row per image or patient) <------------|
        |
        v
patient-grouped cross-validation -> metrics + decision threshold -> model export
```

Main modules: `config.py` (all settings), `dataset.py` (builds the feature
table, with SQLite cache), `preprocessing.py`, `segmentation.py`,
`features.py`, `evaluation.py` (metrics), `sample_weights.py`.

## Setup

Python 3.10+:

```bash
pip install -r requirements.txt
```

All modules are flat files in this directory - run commands from here with
either `python -m <script>` or `python <script>.py`.

Data layout (medical data is not included in the repo, it needs to be downloaded from the source listed in Engineering Thesis):

```
Datasets/LGITL_anonymised/LGITL_anonymised/001_....png
Datasets/LPE_anonymised/LPE_anonymised/002_....png
Datasets/Testing/LGITL_anonymised/...
Datasets/Testing/LPE_anonymised/...
```

File names must start with a 3-digit patient ID; the prefix defines the
patient (used for grouped CV, so a patient is never split across folds).

**Configuration** lives in `PipelineConfig` (`config.py`): class image
directories, stain normalisation (`none`/`reinhard`/`macenko`), segmentation
method and parameters, `sample_unit` (`image`/`patient`), classifier(s), CV
folds (5), seed (67). **All features are disabled by default** — enable at least
one before training, e.g.:

```python
from config import PipelineConfig

config = PipelineConfig()
config.feature_selection["area_mean"] = True
config.feature_selection["nuclear_density_per_mm2"] = True
```

Feature names: `FeatureExtractor.all_feature_names()`.

## Commands

| Script | What it does | Main options | Output |
| --- | --- | --- | --- |
| `export_model.py` | Train the configured single classifier on all data (threshold from CV) and export it | `--output`, `--workers`, `--threshold`, `--weight-mode equal\|balanced` | `trained_model.joblib` |
| `test_model.py` | Evaluate an exported model on `Datasets/Testing` (patient-level primary result + SHAP explanations) | `--dataset`, `--model`, `--output-dir`, `--workers` | `test_model_results/*.csv` |
| `compare_models.py` | Benchmark 8 classifiers (RF, SVM, GB, AdaBoost, Naive Bayes, ExtraTrees, HistGB, XGBoost) | `--input <csv>`, `--output`, `--splits` | `model_comparison.xlsx` |
| `compare_segmentation.py` | Compare Otsu vs watershed (`min_distance` 5/10/20) | `--output`, `--n-splits` | `segmentation_comparison.csv` |
| `analyze_features.py` | Search subsets of enabled features with XGBoost at threshold 0.5 (resumable checkpoint) | `--output`, `--max-feature-sets`, `--checkpoint`, `--export-checkpoint` | `feature_threshold_analysis_xgboost.xlsx` |

Examples:

```bash
python -m export_model --workers 4
python -m test_model --workers 4
python -m compare_models --input Datasets/features_patient_level.csv
python -m compare_segmentation
python -m analyze_features --max-feature-sets 2000
```

Notes:

- `export_model` requires exactly one model in `classification_models`
  (default: `LogisticRegression`).
- `test_model` requires a bundle exported with `sample_unit="patient"`.
- `compare_models` without `--input` builds features from images; with a
  CSV (`patient_id`, `label`, numeric features) it skips image processing.
- Per-image features are cached in `.cache/image_features.sqlite3` —
  delete it to force a full rebuild.

## Caveats

- Results from `compare_models.py` use its own CV implementation and are
  not directly comparable with `evaluation.py` metrics.
- The decision threshold is selected on the same out-of-fold predictions
  used for reporting, so accuracy/F1 are somewhat optimistic
  (`analyze_features.py` fixes the threshold at 0.5 instead).
- InstanSeg downloads its model on first use (internet once); on Windows
  the model cache path must be ASCII-only (handled by the code).
- `dtcwt` requires NumPy < 2 (see `requirements.txt`); old joblib bundles
  must be re-exported if the environment changes.
