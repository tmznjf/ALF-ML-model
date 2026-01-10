"""
Statistical Testing Module for ALF-ML-Prediction

This module handles bootstrap testing and DeLong test for ROC curve comparison.
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
from typing import Dict, Tuple, Optional, List, Any
import warnings

warnings.filterwarnings('ignore')


def bootstrap_test(
    y_true: np.ndarray,
    y_pred1: np.ndarray,
    y_pred2: np.ndarray,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    random_state: int = 42
) -> Dict[str, Dict[str, Any]]:
    """
    Perform bootstrap test to compare two models.
    
    Parameters
    ----------
    y_true : np.ndarray
        True labels.
    y_pred1 : np.ndarray
        Predicted probabilities from model 1.
    y_pred2 : np.ndarray
        Predicted probabilities from model 2.
    n_bootstrap : int
        Number of bootstrap iterations.
    confidence_level : float
        Confidence level for intervals.
    random_state : int
        Random seed.
        
    Returns
    -------
    Dict[str, Dict[str, Any]]
        Bootstrap test results for each metric.
    """
    np.random.seed(random_state)
    
    n_samples = len(y_true)
    alpha = 1 - confidence_level
    
    metrics_diff = {
        'auc': [], 
        'precision': [], 
        'recall': [], 
        'f1': []
    }
    
    for _ in range(n_bootstrap):
        # Bootstrap sampling
        indices = np.random.choice(n_samples, n_samples, replace=True)
        y_boot = y_true[indices] if isinstance(y_true, np.ndarray) else y_true.iloc[indices]
        pred1_boot = y_pred1[indices]
        pred2_boot = y_pred2[indices]
        
        try:
            if len(np.unique(y_boot)) > 1:
                # AUC
                auc1 = roc_auc_score(y_boot, pred1_boot)
                auc2 = roc_auc_score(y_boot, pred2_boot)
                
                # Convert to class predictions
                pred1_class = (pred1_boot > 0.5).astype(int)
                pred2_class = (pred2_boot > 0.5).astype(int)
                
                # Precision
                prec1 = precision_score(y_boot, pred1_class, average='weighted', zero_division=0)
                prec2 = precision_score(y_boot, pred2_class, average='weighted', zero_division=0)
                
                # Recall
                rec1 = recall_score(y_boot, pred1_class, average='weighted', zero_division=0)
                rec2 = recall_score(y_boot, pred2_class, average='weighted', zero_division=0)
                
                # F1
                f1_1 = f1_score(y_boot, pred1_class, average='weighted', zero_division=0)
                f1_2 = f1_score(y_boot, pred2_class, average='weighted', zero_division=0)
                
                metrics_diff['auc'].append(auc1 - auc2)
                metrics_diff['precision'].append(prec1 - prec2)
                metrics_diff['recall'].append(rec1 - rec2)
                metrics_diff['f1'].append(f1_1 - f1_2)
        except:
            continue
    
    # Calculate statistics
    results = {}
    for metric in metrics_diff:
        if len(metrics_diff[metric]) > 100:
            diffs = np.array(metrics_diff[metric])
            mean_diff = np.mean(diffs)
            ci_lower = np.percentile(diffs, alpha/2 * 100)
            ci_upper = np.percentile(diffs, (1 - alpha/2) * 100)
            
            # P-value: proportion of bootstrap samples where sign differs from mean
            p_value = 2 * min(np.mean(diffs >= 0), np.mean(diffs <= 0))
            
            results[metric] = {
                'mean_diff': mean_diff,
                'ci_lower': ci_lower,
                'ci_upper': ci_upper,
                'p_value': p_value,
                'significant': not (ci_lower <= 0 <= ci_upper),
                'n_bootstrap': len(diffs)
            }
        else:
            results[metric] = None
    
    return results


def delong_test(
    y_true: np.ndarray,
    y_pred1: np.ndarray,
    y_pred2: np.ndarray
) -> Tuple[float, float]:
    """
    Perform DeLong test for comparing two ROC curves.
    
    Uses the Hanley and McNeil approximation method.
    
    Parameters
    ----------
    y_true : np.ndarray
        True labels.
    y_pred1 : np.ndarray
        Predicted probabilities from model 1.
    y_pred2 : np.ndarray
        Predicted probabilities from model 2.
        
    Returns
    -------
    Tuple[float, float]
        Z-statistic and p-value.
    """
    try:
        n_pos = np.sum(y_true == 1)
        n_neg = np.sum(y_true == 0)
        
        if n_pos < 5 or n_neg < 5:
            return np.nan, np.nan
        
        # Calculate AUCs
        auc1 = roc_auc_score(y_true, y_pred1)
        auc2 = roc_auc_score(y_true, y_pred2)
        
        # Hanley and McNeil variance approximation
        q1 = auc1 / (2 - auc1)
        q2 = 2 * auc1**2 / (1 + auc1)
        
        se1 = np.sqrt(
            (auc1 * (1 - auc1) + (n_pos - 1) * (q1 - auc1**2) + (n_neg - 1) * (q2 - auc1**2)) 
            / (n_pos * n_neg)
        )
        
        q1_2 = auc2 / (2 - auc2)
        q2_2 = 2 * auc2**2 / (1 + auc2)
        
        se2 = np.sqrt(
            (auc2 * (1 - auc2) + (n_pos - 1) * (q1_2 - auc2**2) + (n_neg - 1) * (q2_2 - auc2**2)) 
            / (n_pos * n_neg)
        )
        
        # Correlation estimation (simplified)
        r = 0.5  # Approximate correlation
        
        # Combined standard error
        se_diff = np.sqrt(se1**2 + se2**2 - 2 * r * se1 * se2)
        
        if se_diff > 0:
            z_stat = (auc1 - auc2) / se_diff
            p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))
        else:
            z_stat = 0
            p_value = 1.0
        
        return z_stat, p_value
        
    except Exception as e:
        return np.nan, np.nan


def compare_models_statistically(
    model_results: Dict[str, Dict[str, Any]],
    y_true: np.ndarray,
    dataset: str = 'external',
    top_n: int = 3,
    n_bootstrap: int = 1000
) -> Dict[str, Dict[str, Any]]:
    """
    Statistically compare top N models.
    
    Parameters
    ----------
    model_results : Dict[str, Dict[str, Any]]
        Model evaluation results.
    y_true : np.ndarray
        True labels.
    dataset : str
        Dataset to use for comparison.
    top_n : int
        Number of top models to compare.
    n_bootstrap : int
        Number of bootstrap iterations.
        
    Returns
    -------
    Dict[str, Dict[str, Any]]
        Statistical comparison results.
    """
    # Sort models by AUC
    sorted_models = sorted(
        model_results.items(),
        key=lambda x: x[1][f'{dataset}_metrics']['auc'],
        reverse=True
    )
    
    top_models = sorted_models[:top_n]
    
    comparisons = {}
    
    for i, (name1, result1) in enumerate(top_models):
        for j, (name2, result2) in enumerate(top_models):
            if i >= j:
                continue
            
            y_pred1 = result1[f'y_{dataset}_proba']
            y_pred2 = result2[f'y_{dataset}_proba']
            
            # Bootstrap test
            bootstrap_result = bootstrap_test(y_true, y_pred1, y_pred2, n_bootstrap)
            
            # DeLong test
            z_stat, p_value = delong_test(y_true, y_pred1, y_pred2)
            
            comparisons[f"{name1}_vs_{name2}"] = {
                'bootstrap': bootstrap_result,
                'delong': {
                    'z_statistic': z_stat,
                    'p_value': p_value,
                    'auc_diff': result1[f'{dataset}_metrics']['auc'] - result2[f'{dataset}_metrics']['auc']
                }
            }
    
    return comparisons


def compare_with_clinical_score(
    ml_proba: np.ndarray,
    clinical_score: np.ndarray,
    y_true: np.ndarray
) -> Dict[str, Any]:
    """
    Compare ML model with a clinical score.
    
    Parameters
    ----------
    ml_proba : np.ndarray
        ML model predicted probabilities.
    clinical_score : np.ndarray
        Clinical score values.
    y_true : np.ndarray
        True labels.
        
    Returns
    -------
    Dict[str, Any]
        Comparison results.
    """
    # Remove NaN values
    valid_mask = ~np.isnan(clinical_score)
    ml_clean = ml_proba[valid_mask]
    score_clean = clinical_score[valid_mask]
    y_clean = y_true[valid_mask] if isinstance(y_true, np.ndarray) else y_true.iloc[valid_mask].values
    
    if len(np.unique(y_clean)) < 2:
        return {'error': 'Not enough class variation'}
    
    # Calculate AUCs
    ml_auc = roc_auc_score(y_clean, ml_clean)
    score_auc = roc_auc_score(y_clean, score_clean)
    
    # Calculate recall
    ml_pred = (ml_clean > 0.5).astype(int)
    score_pred = (score_clean > np.median(score_clean)).astype(int)
    
    ml_recall = recall_score(y_clean, ml_pred, average='weighted', zero_division=0)
    score_recall = recall_score(y_clean, score_pred, average='weighted', zero_division=0)
    
    # DeLong test
    z_stat, p_value = delong_test(y_clean, ml_clean, score_clean)
    
    # Bootstrap test
    bootstrap_result = bootstrap_test(y_clean, ml_clean, score_clean)
    
    return {
        'ml_auc': ml_auc,
        'clinical_auc': score_auc,
        'auc_difference': ml_auc - score_auc,
        'ml_recall': ml_recall,
        'clinical_recall': score_recall,
        'recall_difference': ml_recall - score_recall,
        'delong_z': z_stat,
        'delong_p': p_value,
        'bootstrap': bootstrap_result,
        'n_samples': len(y_clean)
    }


def format_significance(p_value: float) -> str:
    """
    Format p-value with significance markers.
    
    Parameters
    ----------
    p_value : float
        P-value.
        
    Returns
    -------
    str
        Formatted string with significance markers.
    """
    if pd.isna(p_value):
        return "N/A"
    elif p_value < 0.001:
        return f"{p_value:.4f} ***"
    elif p_value < 0.01:
        return f"{p_value:.4f} **"
    elif p_value < 0.05:
        return f"{p_value:.4f} *"
    else:
        return f"{p_value:.4f} ns"


def print_statistical_comparison(
    comparisons: Dict[str, Dict[str, Any]]
) -> None:
    """
    Print statistical comparison results.
    
    Parameters
    ----------
    comparisons : Dict[str, Dict[str, Any]]
        Comparison results from compare_models_statistically.
    """
    print("\n📊 Statistical Comparison Results")
    print("=" * 80)
    print("Significance: *** p<0.001, ** p<0.01, * p<0.05, ns: not significant")
    print("-" * 80)
    
    for comparison_name, result in comparisons.items():
        print(f"\n{comparison_name}:")
        
        # DeLong test
        delong = result.get('delong', {})
        if delong:
            auc_diff = delong.get('auc_diff', 0)
            p_value = delong.get('p_value', np.nan)
            print(f"  DeLong Test: AUC diff = {auc_diff:+.4f}, {format_significance(p_value)}")
        
        # Bootstrap results
        bootstrap = result.get('bootstrap', {})
        if bootstrap:
            for metric, metric_result in bootstrap.items():
                if metric_result:
                    mean_diff = metric_result['mean_diff']
                    ci_lower = metric_result['ci_lower']
                    ci_upper = metric_result['ci_upper']
                    p_value = metric_result['p_value']
                    print(f"  {metric.upper()}: diff = {mean_diff:+.4f} "
                          f"(95% CI: {ci_lower:.4f}, {ci_upper:.4f}), "
                          f"{format_significance(p_value)}")


if __name__ == "__main__":
    print("Statistical Testing Module")
    print("=" * 50)
    print("Usage:")
    print("  from src.statistical_testing import bootstrap_test, delong_test")
    print("  result = bootstrap_test(y_true, y_pred1, y_pred2)")
