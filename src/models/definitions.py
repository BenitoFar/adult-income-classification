"""
Model definitions for training pipeline.
Import and use these in train_model.py for modularity.
"""
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
import xgboost as xgb


def get_model_defs(params):
    """
    Returns a dict of model name to constructor with config params.
    """
    return {
        'LogisticRegression': lambda: LogisticRegression(**params['logreg']),
        'RandomForest': lambda: RandomForestClassifier(**params['rf']),
        'GradientBoosting': lambda: GradientBoostingClassifier(**params.get('gb', {})),
        'SVM': lambda: SVC(**params.get('svm', {})),
        'MLP': lambda: MLPClassifier(**params.get('mlp', {})),
        'XGBoost': lambda: xgb.XGBClassifier(**params.get('xgb', {}))
    }
