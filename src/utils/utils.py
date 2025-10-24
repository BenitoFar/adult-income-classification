
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, recall_score, precision_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix, roc_curve, precision_recall_curve
)

def load_data(path):
    return pd.read_csv(path)

def compute_metrics(y_true, y_pred, y_proba, model_name, selector_name, output_dir):
    """
    Compute classification metrics, plot and save ROC and PRC curves.
    """
    acc = accuracy_score(y_true, y_pred)
    bacc = balanced_accuracy_score(y_true, y_pred)
    sens = recall_score(y_true, y_pred)
    spec = None
    prec = precision_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    roc_auc = roc_auc_score(y_true, y_proba)
    prc_auc = average_precision_score(y_true, y_proba)
    # Specificity calculation
    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        spec = tn / (tn + fp) if (tn + fp) > 0 else None
    # ROC Curve
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    
    plt.figure()
    plt.plot(fpr, tpr, label=f'ROC curve (area = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve: {selector_name} + {model_name}')
    plt.legend(loc='lower right')
    roc_path = f'{output_dir}/{selector_name}_{model_name}_roc.png'
    plt.savefig(roc_path)
    plt.close()
    
    # PRC Curve
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    plt.figure()
    plt.plot(recall, precision, label=f'PRC curve (area = {prc_auc:.3f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(f'PRC Curve: {selector_name} + {model_name}')
    plt.legend(loc='lower left')
    prc_path = f'{output_dir}/{selector_name}_{model_name}_prc.png'
    plt.savefig(prc_path)
    plt.close()
    return {
        'accuracy': acc,
        'balanced_accuracy': bacc,
        'sensitivity': sens,
        'specificity': spec,
        'precision': prec,
        'f1': f1,
        'roc_auc': roc_auc,
        'prc_auc': prc_auc,
        'roc_curve_path': roc_path,
        'prc_curve_path': prc_path
    }

def generate_shap_interpretability(model, X_train_selected, X_test_selected, feature_names, output_dir, model_name, selector_name):
    """
    Generate SHAP values and summary plots for model interpretability.
    Saves summary plot to output_dir.
    """
    plt.ioff()  # Disable interactive mode for saving plots
    try:
        # Tree-based models
        if hasattr(model, 'predict_proba') and hasattr(model, 'feature_importances_'):
            explainer = shap.TreeExplainer(model)
        elif model_name.lower().startswith('xgboost') or 'xgb' in model_name.lower():
            explainer = shap.TreeExplainer(model)
        else:
            # Fallback to KernelExplainer (slower)
            explainer = shap.KernelExplainer(model.predict, X_train_selected)
        shap_values = explainer.shap_values(X_test_selected)
        # SHAP summary plot
        plt.figure()
        shap.summary_plot(shap_values, X_test_selected, feature_names=feature_names, show=False)
        plot_path = os.path.join(output_dir, f"shap_{selector_name}_{model_name}_summary.png")
        plt.savefig(plot_path, bbox_inches='tight')
        plt.close()
        print(f"SHAP summary plot saved to {plot_path}")
    except Exception as e:
        print(f"SHAP interpretability failed for {model_name}: {e}")
