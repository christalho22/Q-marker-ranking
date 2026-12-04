# Q-marker ranking for Shaoyao-Gancao Tang

This repository contains the analysis code for the grouped model comparison and the equal-weight baseline and feature ablations.

- `qmarker_ranking.py` runs the four-model comparison and optionally generates the original SHAP plots and application rankings.
- `benchmark_qmarkers.py` evaluates the equal-weight sum of the five standardized attributes and the 5-, 22-, 23-, and 25-feature LambdaMART models. It saves scores for each held-out material group.

## Run the analysis

Install the pinned dependencies with `python -m pip install -r requirements.txt`. Both scripts expect the study's source tables in a directory with one immediate subfolder per material. Input CSV or XLSX filenames start with their material subfolder name. The scripts take the path to this directory as their first argument.

```bash
python qmarker_ranking.py path/to/Q_marker --output-dir ranking_output
python benchmark_qmarkers.py path/to/Q_marker --output-csv benchmark_by_material.csv
```

The study input tables are distributed separately. Both scripts use the original preprocessing, including within-material standardization and the historical formula for the feature named `Harmonic_Impact`. Metrics follow the original figure code. Its reported MAP@5 averages precision at retrieved positive ranks, and its reported Recall@5 divides hits by the smaller of five and the number of labeled positives in that material group.
