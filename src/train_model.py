"""
Script for feature selection and model training with cross-validation.
Saves feature selector and trained models for reproducibility and future inference.

Main workflow:
1. Loads processed train/test data from config-defined paths.
2. Iterates over feature selectors and models defined in config.
3. Performs joint hyperparameter search using RandomizedSearchCV.
4. Saves best selector/model, metrics, and selected features.
5. Logs all parameters, metrics, and artifacts to MLflow for experiment tracking.
6. Generates SHAP interpretability plots for each run.
7. All outputs are written to config['outputfolder'] for reproducibility.
"""

import os
import pandas as pd
import numpy as np
import yaml
import argparse
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.append(SCRIPT_DIR)

from sklearn.model_selection import StratifiedKFold
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
import joblib
from sklearn.feature_selection import RFE, SelectFromModel
from sklearn.linear_model import LassoCV
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV
import json

from utils.utils import compute_metrics, load_data, generate_shap_interpretability
from models.definitions import get_model_defs
import mlflow

TARGET = 'income'

def main(config):
    """
    Main training function.
    Args:
        config (dict): Configuration dictionary loaded from YAML.
    """
    # Hyperparameter search is controlled by selector_search_spaces and model_search_spaces in config
    PROCESSED_DATA_DIR = os.path.join(config['datafolder'], 'processed')
    FEATURED_TRAIN_PATH = os.path.join(PROCESSED_DATA_DIR, 'train_features.csv')
    FEATURED_TEST_PATH = os.path.join(PROCESSED_DATA_DIR, 'test_features.csv')

    # Load processed train and test data
    train = load_data(FEATURED_TRAIN_PATH)
    test = load_data(FEATURED_TEST_PATH)
    # Prepare features and target
    X_train = train.drop(TARGET, axis=1)
    y_train = (train[TARGET] == '>50K').astype(int)
    X_test = test.drop(TARGET, axis=1)
    y_test = (test[TARGET] == '>50K').astype(int)

    # --- Load feature selector and model search spaces from config ---
    # Config should have: selector_search_spaces, model_search_spaces
    # Get feature selection methods from config
    fs_methods = config.get('selector_search_spaces', {}).keys()
    
    # Get model definitions from centralized function
    model_defs = get_model_defs(config)

    # Setup cross-validation
    cv = StratifiedKFold(n_splits=config['n_splits'], shuffle=True, random_state=config['seed'])

    # Output directory for all results
    output_dir = config.get('outputfolder', 'results')
    os.makedirs(output_dir, exist_ok=True)


    # Set MLflow experiment name
    mlflow.set_experiment("Adult Income Prediction: Feature Selection and Model Training")

    # Iterate over feature selectors
    for fs_method in fs_methods:
        # Setup selector and its hyperparameter search space from config
        selector = None
        selector_name = fs_method
        selector_cfg = config['selector_search_spaces'][fs_method]
        # Instantiate selector based on method
        if fs_method == 'rfe':
            estimator = RandomForestClassifier(random_state=config['seed'])
            selector = RFE(estimator=estimator)
        elif fs_method == 'lasso':
            lasso = LassoCV(random_state=config['seed'], max_iter=1000)
            selector = SelectFromModel(lasso)
        elif fs_method == 'pca':
            selector = PCA()
        elif fs_method == 'selectkbest':
            selector = SelectKBest(score_func=f_classif)
        else:
            raise ValueError(f"Unknown feature selection method: {fs_method}")
        selector_param_grid = selector_cfg

        # Iterate over models
        for model_name, model_fn in model_defs.items():
                # Start MLflow run for selector/model combination
                with mlflow.start_run(run_name=f"{fs_method}-{model_name}"):
                    # Directory to save selector/model/metrics for this run
                    save_dir = os.path.join(output_dir, 'models', selector_name + '-' + model_name)
                    os.makedirs(save_dir, exist_ok=True)
                    # --- Setup model and its hyperparameter search space from config ---
                    # Instantiate model and get hyperparameter search space
                    model = model_fn()
                    model_param_grid = config['model_search_spaces'].get(model_name, {})

                    # --- Combine selector and model param grids ---
                    # Combine selector and model param grids for joint search
                    param_grid = {**selector_param_grid, **model_param_grid}

                    # --- Build pipeline: selector + model ---
                    # Build pipeline: selector + model
                    pipe = Pipeline([
                        ('selector', selector),
                        ('clf', model)
                    ])

                    # --- Log parameters to MLflow ---
                    # Log parameters to MLflow
                    mlflow.log_param("selector", fs_method)
                    mlflow.log_param("model", model_name)
                    for k, v in param_grid.items():
                        mlflow.log_param(k, v)

                    # --- RandomizedSearchCV for joint optimization ---
                    # Joint hyperparameter search for selector + model
                    search = RandomizedSearchCV(pipe, param_grid, n_iter=config['n_iter'], cv=cv, scoring=config['scoring'], n_jobs=4, #=-1,
                                                random_state=config['seed'], error_score='raise', return_train_score=True, verbose=1)
                    try:
                        search.fit(X_train, y_train)
                    except Exception as e:
                        print(f"Error fitting {fs_method} + {model_name}: {e}")
                        mlflow.log_param("fit_error", str(e))
                        continue

                    # --- Extract best selector and model ---
                    # Extract best selector/model and selected features
                    best_selector = search.best_estimator_.named_steps['selector']
                    best_model = search.best_estimator_.named_steps['clf']
                    # Handle feature selection for PCA and others
                    if hasattr(best_selector, "get_support"):
                        best_support = best_selector.get_support(indices=True)
                        X_train_selected = X_train.iloc[:, best_support]
                        X_test_selected = X_test.iloc[:, best_support]
                        selected_features = list(X_train.columns[best_support])
                    elif isinstance(best_selector, PCA):
                        # For PCA, use all components (transformed features)
                        X_train_selected = best_selector.transform(X_train)
                        X_test_selected = best_selector.transform(X_test)
                        selected_features = [f"PC{i+1}" for i in range(best_selector.n_components_)]
                        best_support = None
                    else:
                        raise AttributeError(f"Selector {type(best_selector)} does not support feature selection or transformation.")
                    
                    print(f"Selected features ({len(selected_features)}): {selected_features}")
                    
                    # --- Save selector and model ---
                    # Save selector and model for reproducibility/inference
                    joblib.dump(best_selector, os.path.join(save_dir, 'feature_selector.joblib'))
                    joblib.dump(best_model, os.path.join(save_dir, "model.joblib"))

                    # --- Evaluate on test set ---
                    # Evaluate on test set
                    y_pred = best_model.predict(X_test_selected)
                    if hasattr(best_model, "predict_proba"):
                        y_proba = best_model.predict_proba(X_test_selected)[:, 1]
                    elif hasattr(best_model, "decision_function"):
                        scaler = MinMaxScaler()
                        y_proba = scaler.fit_transform(best_model.decision_function(X_test_selected).reshape(-1, 1)).ravel()
                    else:
                        y_proba = y_pred
                    # --- Compute and save metrics, plots ---
                    # Compute and save metrics, plots
                    metrics = compute_metrics(
                        y_true=y_test,
                        y_pred=y_pred,
                        y_proba=y_proba,
                        model_name=model_name,
                        selector_name=fs_method,
                        output_dir=save_dir
                    )
                    metrics['best_params'] = search.best_params_
                    metrics['selector_features'] = selected_features
                    metrics['selector_method'] = fs_method
                    metrics['model_name'] = model_name
                    metrics_path = os.path.join(save_dir, f'{selector_name}_{model_name}_metrics_test_data.json')
                    with open(metrics_path, 'w') as f:
                        json.dump(metrics, f, indent=2)

                    # --- Save cross-validation results ---
                    cv_results_path = os.path.join(save_dir, f'{selector_name}_{model_name}_cv_results.csv')
                    cv_results_df = pd.DataFrame(search.cv_results_)
                    cv_results_df.to_csv(cv_results_path, index=False)

                    # Log to MLflow
                    mlflow.log_artifact(cv_results_path)

                    # --- Log metrics to MLflow ---
                    # Log metrics to MLflow
                    for k, v in metrics.items():
                        if isinstance(v, (int, float)):
                            mlflow.log_metric(k, v)
                    # Log best cross-validation score as well
                    mlflow.log_metric("best_cv_score", search.best_score_)
                    # Log mean and std deviation of best model's cross-validation scores
                    best_index = search.best_index_
                    mean_test_score = search.cv_results_['mean_test_score'][best_index]
                    std_test_score = search.cv_results_['std_test_score'][best_index]
                    mlflow.log_metric("cv_mean_val_score", mean_test_score)
                    mlflow.log_metric("cv_std_val_score", std_test_score)
                    
                    # --- Log artifacts to MLflow ---
                    # Log artifacts to MLflow
                    mlflow.log_artifact(metrics_path)
                    mlflow.log_artifact(os.path.join(save_dir, 'feature_selector.joblib'))
                    mlflow.log_artifact(os.path.join(save_dir, 'model.joblib'))

                # --- Print summary ---
                # Print summary for each run
                print(f"{fs_method} + {model_name}: Test Accuracy={metrics['accuracy']:.3f}, F1={metrics['f1']:.3f}, ROC-AUC={metrics['roc_auc']:.3f}")
                print(f"Best params: {search.best_params_}")
                print(f"Selected features: {selected_features}")

                # --- SHAP interpretability ---
                # Generate SHAP interpretability plots
                # generate_shap_interpretability(
                #     best_model,
                #     X_train_selected,
                #     X_test_selected,
                #     feature_names=selected_features,
                #     output_dir=save_dir,
                #     model_name=model_name,
                #     selector_name=fs_method
                # )

if __name__ == "__main__":
    # CLI entry point: load config and run main
    parser = argparse.ArgumentParser(description="Train models with feature selection and cross-validation.")
    parser.add_argument('--config', type=str, default='config.yaml', help='Path to config YAML file')
    args = parser.parse_args()
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    main(config)
