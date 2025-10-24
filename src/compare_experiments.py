
"""
Script to compare MLflow experiments for Adult Income Prediction.
Shows leaderboard of best runs by selector/model/metrics.

Main workflow:
1. Connects to MLflow tracking server and retrieves experiment by name.
2. Queries all runs for the experiment and extracts relevant parameters/metrics.
3. Sorts runs by ROC-AUC, accuracy, and F1 for leaderboard ranking.
4. Prints leaderboard to console and saves to CSV for further analysis.
"""
import mlflow
import pandas as pd


# Name of the MLflow experiment to query
EXPERIMENT_NAME = "Adult Income Prediction: Feature Selection and Model Training"


# Connect to MLflow and get experiment ID
client = mlflow.tracking.MlflowClient()
experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
if experiment is None:
    raise ValueError(f"Experiment '{EXPERIMENT_NAME}' not found.")
experiment_id = experiment.experiment_id


# Query all runs for the experiment
runs = mlflow.search_runs(experiment_ids=[experiment_id])


# Select columns for leaderboard and sort by metrics
cols = [
    "run_id",
    "params.selector",
    "params.model",
    "metrics.accuracy",
    "metrics.f1",
    "metrics.roc_auc"
]
leaderboard = runs[cols].sort_values(by=["metrics.roc_auc", "metrics.accuracy", "metrics.f1"], ascending=False)


# Print leaderboard to console
print("\n=== MLflow Experiment Leaderboard ===")
print(leaderboard.to_string(index=False))


# Save leaderboard to CSV for further analysis
leaderboard.to_csv("mlflow_leaderboard.csv", index=False)
print("\nLeaderboard saved to mlflow_leaderboard.csv")
