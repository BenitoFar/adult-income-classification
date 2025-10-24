# Project Structure

This document describes the folder and file organization of the classification pipeline repository.

## Top-Level Folders

- `src/` : Source code for training, inference, feature engineering, and model comparison
- `config/` : Configuration files (YAML) for pipeline parameters, search spaces, and output folders
- `data/` : Raw and processed datasets
- `results/` : Saved models, selectors, metrics, plots, and outputs
- `notebooks/` : Jupyter notebooks for EDA, analysis, and experiment comparison
- `docs/` : Documentation files (usage, API, structure)
- `reports/` : Generated reports and visualizations
- `tests/` : Unit and integration tests

## Key Files

- `src/train_model.py` : Main training script
- `src/compare_experiments.py` : MLflow leaderboard and experiment comparison
- `src/inference_api.py` : FastAPI inference API
- `config/config.yaml` : Centralized pipeline configuration
- `README.md` : Project overview and instructions

## Output Management

- All outputs are written to the folder specified in `config.yaml`
- Models, selectors, metrics, and plots are saved for reproducibility
- MLflow tracks all experiments for comparison

---
Refer to README and usage guide for workflow details.
