"""
Model Evaluation Module for ALF-ML-Prediction

This module handles model performance evaluation and metric calculation.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    roc_auc_score, 
    roc_curve,
    precision_recall_curve, 
    f1_score, 
    accuracy_score, 
    precision_score,
    recall_score, 
    average_precision_score, 
    brier_score_loss
)
from sklearn.calibration import calibration_curve
from typing import Dict, Any, Tuple, Optional, List
import warnings

warnings.filterwarnings('ignore')


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray
) -> Dict[str, float]:
    """
    Calculate comprehensive performance metrics.
    
    Parameters
    ----------
    y_true : np.ndarray
        True labels.
    y_pred : np.ndarray
        Predicted labels.
    y_proba : np.ndarray
        Predicted probabilities.
        
    Returns
    -------
    Dict[str, float]
        Dictionary of performance metrics.
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
        'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
        'f1': f1_score(y_true, y_pred, average='weighted', zero_division=0),
        'auc': roc_auc_score(y_true, y_proba) if len(np.unique(y_true)) > 1 else 0.5,
        'brier_score': brier_score_loss(y_true, y_proba),
        'average_precision': average_precision_score(y_true, y_proba) if len(np.unique(y_true)) > 1 else 0.5
    }
    
    return metrics


def calculate_detailed_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray
) -> Dict[str, Any]:
    """
    Calculate detailed performance metrics including confusion matrix.
    
    Parameters
    ----------
    y_true : np.ndarray
        True labels.
    y_pred : np.ndarray
        Predicted labels.
    y_proba : np.ndarray
        Predicted probabilities.
        
    Returns
    -------
    Dict[str, Any]
        Dictionary of detailed metrics.
    """
    basic_metrics = calculate_metrics(y_true, y_pred, y_proba)
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    
    # Additional metrics
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0  # Positive Predictive Value
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0  # Negative Predictive Value
    
    detailed = {
        **basic_metrics,
        'sensitivity': sensitivity,
        'specificity': specificity,
        'ppv': ppv,
        'npv': npv,
        'confusion_matrix': cm,
        'true_negatives': tn,
        'false_positives': fp,
        'false_negatives': fn,
        'true_positives': tp
    }
    
    return detailed


def evaluate_single_model(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    dataset_name: str = 'Test'
) -> Dict[str, Any]:
    """
    Evaluate a single model on a dataset.
    
    Parameters
    ----------
    model : Any
        Trained model.
    X : pd.DataFrame
        Features.
    y : pd.Series
        True labels.
    dataset_name : str
        Name of the dataset for reporting.
        
    Returns
    -------
    Dict[str, Any]
        Dictionary with predictions and metrics.
    """
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]
    
    metrics = calculate_detailed_metrics(y, y_pred, y_proba)
    
    return {
        'dataset': dataset_name,
        'y_pred': y_pred,
        'y_proba': y_proba,
        'metrics': metrics
    }


def evaluate_models(
    trained_models: Dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_internal_val: pd.DataFrame,
    y_internal_val: pd.Series,
    X_external_val: pd.DataFrame,
    y_external_val: pd.Series,
    verbose: bool = True
) -> Dict[str, Dict[str, Any]]:
    """
    Evaluate all models on train, internal validation, and external validation sets.
    
    Parameters
    ----------
    trained_models : Dict[str, Any]
        Dictionary of trained models.
    X_train, y_train : Training data.
    X_internal_val, y_internal_val : Internal validation data.
    X_external_val, y_external_val : External validation data.
    verbose : bool
        Whether to print progress.
        
    Returns
    -------
    Dict[str, Dict[str, Any]]
        Dictionary of evaluation results for each model.
    """
    results = {}
    
    if verbose:
        print(f"\n📊 Evaluating {len(trained_models)} models...")
    
    for name, model in trained_models.items():
        if verbose:
            print(f"\n  Evaluating {name}...")
        
        try:
            # Evaluate on all datasets
            train_result = evaluate_single_model(model, X_train, y_train, 'Train')
            internal_result = evaluate_single_model(model, X_internal_val, y_internal_val, 'Internal Val')
            external_result = evaluate_single_model(model, X_external_val, y_external_val, 'External Val')
            
            results[name] = {
                'train_metrics': train_result['metrics'],
                'internal_metrics': internal_result['metrics'],
                'external_metrics': external_result['metrics'],
                'y_train_pred': train_result['y_pred'],
                'y_internal_pred': internal_result['y_pred'],
                'y_external_pred': external_result['y_pred'],
                'y_train_proba': train_result['y_proba'],
                'y_internal_proba': internal_result['y_proba'],
                'y_external_proba': external_result['y_proba']
            }
            
            if verbose:
                ext_auc = external_result['metrics']['auc']
                ext_recall = external_result['metrics']['recall']
                print(f"    External AUC: {ext_auc:.4f}, Recall: {ext_recall:.4f}")
                
        except Exception as e:
            if verbose:
                print(f"    ❌ Evaluation failed: {e}")
            continue
    
    return results


def create_performance_summary(
    results: Dict[str, Dict[str, Any]]
) -> pd.DataFrame:
    """
    Create a summary DataFrame of model performance.
    
    Parameters
    ----------
    results : Dict[str, Dict[str, Any]]
        Evaluation results from evaluate_models.
        
    Returns
    -------
    pd.DataFrame
        Summary DataFrame with all metrics.
    """
    summary_data = []
    
    for model_name, result in results.items():
        for dataset in ['train', 'internal', 'external']:
            metrics = result[f'{dataset}_metrics']
            summary_data.append({
                'Model': model_name,
                'Dataset': dataset.capitalize(),
                'AUC': metrics['auc'],
                'Accuracy': metrics['accuracy'],
                'Precision': metrics['precision'],
                'Recall': metrics['recall'],
                'F1_Score': metrics['f1'],
                'Sensitivity': metrics.get('sensitivity', metrics['recall']),
                'Specificity': metrics.get('specificity', 0),
                'Brier_Score': metrics.get('brier_score', 0)
            })
    
    return pd.DataFrame(summary_data)


def get_best_model(
    results: Dict[str, Dict[str, Any]],
    metric: str = 'auc',
    dataset: str = 'external'
) -> Tuple[str, float]:
    """
    Get the best performing model based on a metric.
    
    Parameters
    ----------
    results : Dict[str, Dict[str, Any]]
        Evaluation results.
    metric : str
        Metric to optimize ('auc', 'f1', 'recall', etc.).
    dataset : str
        Dataset to evaluate on ('train', 'internal', 'external').
        
    Returns
    -------
    Tuple[str, float]
        Best model name and its score.
    """
    best_model = None
    best_score = -float('inf')
    
    for model_name, result in results.items():
        score = result[f'{dataset}_metrics'][metric]
        if score > best_score:
            best_score = score
            best_model = model_name
    
    return best_model, best_score


def calculate_balanced_composite_score(
    auc: float,
    precision: float,
    recall: float,
    weights: Tuple[float, float, float] = (0.4, 0.3, 0.3)
) -> float:
    """
    Calculate a balanced composite score.
    
    Parameters
    ----------
    auc : float
        AUC score.
    precision : float
        Precision score.
    recall : float
        Recall score.
    weights : Tuple[float, float, float]
        Weights for AUC, Precision, and Recall.
        
    Returns
    -------
    float
        Balanced composite score.
    """
    return weights[0] * auc + weights[1] * precision + weights[2] * recall


def select_optimal_model(
    results: Dict[str, Dict[str, Any]],
    weights: Tuple[float, float, float] = (0.4, 0.3, 0.3),
    min_thresholds: Optional[Dict[str, float]] = None
) -> Tuple[str, float, str]:
    """
    Select optimal model using balanced composite scoring.
    
    Parameters
    ----------
    results : Dict[str, Dict[str, Any]]
        Evaluation results.
    weights : Tuple[float, float, float]
        Weights for composite score (AUC, Precision, Recall).
    min_thresholds : Dict[str, float], optional
        Minimum threshold requirements for each metric.
        
    Returns
    -------
    Tuple[str, float, str]
        Best model name, composite score, and selection reason.
    """
    if min_thresholds is None:
        min_thresholds = {'auc': 0.65, 'precision': 0.60, 'recall': 0.55}
    
    scores = []
    
    for model_name, result in results.items():
        metrics = result['external_metrics']
        
        auc = metrics['auc']
        precision = metrics['precision']
        recall = metrics['recall']
        
        composite = calculate_balanced_composite_score(auc, precision, recall, weights)
        
        # Check if meets minimum thresholds
        meets_thresholds = (
            auc >= min_thresholds.get('auc', 0) and
            precision >= min_thresholds.get('precision', 0) and
            recall >= min_thresholds.get('recall', 0)
        )
        
        scores.append({
            'model': model_name,
            'composite_score': composite,
            'auc': auc,
            'precision': precision,
            'recall': recall,
            'meets_thresholds': meets_thresholds
        })
    
    # Sort by composite score
    scores.sort(key=lambda x: x['composite_score'], reverse=True)
    
    # Find best model that meets thresholds
    qualified = [s for s in scores if s['meets_thresholds']]
    
    if qualified:
        best = qualified[0]
        reason = "Highest composite score meeting clinical thresholds"
    else:
        best = scores[0]
        reason = "Highest composite score (no models met all thresholds)"
    
    return best['model'], best['composite_score'], reason


def print_performance_comparison(
    results: Dict[str, Dict[str, Any]],
    dataset: str = 'external'
) -> None:
    """
    Print a formatted performance comparison table.
    
    Parameters
    ----------
    results : Dict[str, Dict[str, Any]]
        Evaluation results.
    dataset : str
        Dataset to report on.
    """
    print(f"\n📊 Performance Comparison ({dataset.capitalize()} Validation)")
    print("=" * 90)
    print(f"{'Model':<25} {'AUC':<10} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1':<10}")
    print("-" * 90)
    
    # Sort by AUC
    sorted_models = sorted(
        results.items(),
        key=lambda x: x[1][f'{dataset}_metrics']['auc'],
        reverse=True
    )
    
    for name, result in sorted_models:
        metrics = result[f'{dataset}_metrics']
        print(f"{name:<25} {metrics['auc']:<10.4f} {metrics['accuracy']:<10.4f} "
              f"{metrics['precision']:<10.4f} {metrics['recall']:<10.4f} {metrics['f1']:<10.4f}")
    
    print("-" * 90)


if __name__ == "__main__":
    print("Model Evaluation Module")
    print("=" * 50)
    print("Usage:")
    print("  from src.model_evaluation import evaluate_models")
    print("  results = evaluate_models(trained_models, X_train, y_train, ...)")
