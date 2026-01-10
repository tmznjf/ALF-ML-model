"""
Visualization Module for ALF-ML-Prediction

This module handles plotting and visualization of model performance.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score
from sklearn.calibration import calibration_curve
from typing import Dict, Any, List, Optional, Tuple
import warnings

warnings.filterwarnings('ignore')

# Set default style
plt.style.use('default')
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 10


def plot_roc_curves(
    results: Dict[str, Dict[str, Any]],
    y_true: np.ndarray,
    dataset: str = 'external',
    highlight_model: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 8),
    save_path: Optional[str] = None
) -> None:
    """
    Plot ROC curves for all models.
    
    Parameters
    ----------
    results : Dict[str, Dict[str, Any]]
        Model evaluation results.
    y_true : np.ndarray
        True labels.
    dataset : str
        Dataset to plot ('train', 'internal', 'external').
    highlight_model : str, optional
        Model to highlight with thicker line.
    figsize : Tuple[int, int]
        Figure size.
    save_path : str, optional
        Path to save the figure.
    """
    plt.figure(figsize=figsize)
    
    colors = plt.cm.Set2(np.linspace(0, 1, len(results)))
    
    for i, (name, result) in enumerate(results.items()):
        y_proba = result[f'y_{dataset}_proba']
        
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        auc = result[f'{dataset}_metrics']['auc']
        
        linewidth = 3 if name == highlight_model else 2
        alpha = 1.0 if name == highlight_model else 0.7
        
        plt.plot(fpr, tpr, color=colors[i], linewidth=linewidth, alpha=alpha,
                label=f'{name} (AUC = {auc:.3f})')
    
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random')
    
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title(f'ROC Curves - {dataset.capitalize()} Validation', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Figure saved to {save_path}")
    
    plt.show()


def plot_precision_recall_curves(
    results: Dict[str, Dict[str, Any]],
    y_true: np.ndarray,
    dataset: str = 'external',
    figsize: Tuple[int, int] = (10, 8),
    save_path: Optional[str] = None
) -> None:
    """
    Plot Precision-Recall curves for all models.
    
    Parameters
    ----------
    results : Dict[str, Dict[str, Any]]
        Model evaluation results.
    y_true : np.ndarray
        True labels.
    dataset : str
        Dataset to plot.
    figsize : Tuple[int, int]
        Figure size.
    save_path : str, optional
        Path to save the figure.
    """
    plt.figure(figsize=figsize)
    
    colors = plt.cm.Set2(np.linspace(0, 1, len(results)))
    
    for i, (name, result) in enumerate(results.items()):
        y_proba = result[f'y_{dataset}_proba']
        
        precision, recall, _ = precision_recall_curve(y_true, y_proba)
        ap = result[f'{dataset}_metrics'].get('average_precision', 0)
        
        plt.plot(recall, precision, color=colors[i], linewidth=2,
                label=f'{name} (AP = {ap:.3f})')
    
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title(f'Precision-Recall Curves - {dataset.capitalize()} Validation', 
              fontsize=14, fontweight='bold')
    plt.legend(loc='lower left', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_calibration(
    results: Dict[str, Dict[str, Any]],
    y_true: np.ndarray,
    dataset: str = 'external',
    n_bins: int = 10,
    figsize: Tuple[int, int] = (10, 8),
    save_path: Optional[str] = None
) -> None:
    """
    Plot calibration curves for all models.
    
    Parameters
    ----------
    results : Dict[str, Dict[str, Any]]
        Model evaluation results.
    y_true : np.ndarray
        True labels.
    dataset : str
        Dataset to plot.
    n_bins : int
        Number of bins for calibration.
    figsize : Tuple[int, int]
        Figure size.
    save_path : str, optional
        Path to save the figure.
    """
    plt.figure(figsize=figsize)
    
    colors = plt.cm.Set2(np.linspace(0, 1, len(results)))
    
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Perfect Calibration')
    
    for i, (name, result) in enumerate(results.items()):
        y_proba = result[f'y_{dataset}_proba']
        
        try:
            fraction_of_positives, mean_predicted = calibration_curve(
                y_true, y_proba, n_bins=n_bins
            )
            
            plt.plot(mean_predicted, fraction_of_positives, 'o-', color=colors[i],
                    linewidth=2, markersize=6, label=name)
        except:
            continue
    
    plt.xlabel('Mean Predicted Probability', fontsize=12)
    plt.ylabel('Fraction of Positives', fontsize=12)
    plt.title(f'Calibration Curves - {dataset.capitalize()} Validation', 
              fontsize=14, fontweight='bold')
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_feature_importance(
    model: Any,
    feature_names: List[str],
    model_name: str = 'Model',
    top_n: int = 15,
    figsize: Tuple[int, int] = (12, 8),
    save_path: Optional[str] = None
) -> None:
    """
    Plot feature importance for a model.
    
    Parameters
    ----------
    model : Any
        Trained model with feature_importances_ attribute.
    feature_names : List[str]
        List of feature names.
    model_name : str
        Name of the model.
    top_n : int
        Number of top features to show.
    figsize : Tuple[int, int]
        Figure size.
    save_path : str, optional
        Path to save the figure.
    """
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importances = np.abs(model.coef_[0])
    else:
        print(f"❌ {model_name} does not have feature importance information")
        return
    
    # Sort features
    sorted_idx = np.argsort(importances)[::-1]
    top_idx = sorted_idx[:top_n]
    
    top_features = [feature_names[i] for i in top_idx]
    top_importances = importances[top_idx]
    
    fig, ax = plt.subplots(figsize=figsize)
    
    colors = plt.cm.viridis(np.linspace(0, 1, top_n))
    bars = ax.barh(range(top_n), top_importances, color=colors, alpha=0.8)
    
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(top_features, fontsize=11)
    ax.set_xlabel('Feature Importance', fontsize=12)
    ax.set_title(f'{model_name} - Top {top_n} Most Important Features', 
                fontsize=14, fontweight='bold')
    ax.invert_yaxis()
    ax.grid(True, alpha=0.3, axis='x')
    
    # Add value labels
    for i, (bar, val) in enumerate(zip(bars, top_importances)):
        ax.text(val + max(top_importances) * 0.01, i, f'{val:.4f}',
               va='center', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_performance_comparison(
    results: Dict[str, Dict[str, Any]],
    dataset: str = 'external',
    metrics: List[str] = None,
    figsize: Tuple[int, int] = (14, 6),
    save_path: Optional[str] = None
) -> None:
    """
    Plot bar chart comparing model performance.
    
    Parameters
    ----------
    results : Dict[str, Dict[str, Any]]
        Model evaluation results.
    dataset : str
        Dataset to plot.
    metrics : List[str], optional
        Metrics to compare.
    figsize : Tuple[int, int]
        Figure size.
    save_path : str, optional
        Path to save the figure.
    """
    if metrics is None:
        metrics = ['auc', 'accuracy', 'precision', 'recall', 'f1']
    
    model_names = list(results.keys())
    n_models = len(model_names)
    n_metrics = len(metrics)
    
    # Prepare data
    data = np.zeros((n_models, n_metrics))
    for i, name in enumerate(model_names):
        for j, metric in enumerate(metrics):
            data[i, j] = results[name][f'{dataset}_metrics'][metric]
    
    # Plot
    fig, ax = plt.subplots(figsize=figsize)
    
    x = np.arange(n_models)
    width = 0.15
    
    colors = plt.cm.Set2(np.linspace(0, 1, n_metrics))
    
    for i, metric in enumerate(metrics):
        offset = (i - n_metrics/2 + 0.5) * width
        bars = ax.bar(x + offset, data[:, i], width, label=metric.upper(), color=colors[i])
    
    ax.set_xlabel('Model', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title(f'Model Performance Comparison - {dataset.capitalize()} Validation',
                fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=45, ha='right', fontsize=10)
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, 1.05)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = 'Model',
    figsize: Tuple[int, int] = (8, 6),
    save_path: Optional[str] = None
) -> None:
    """
    Plot confusion matrix.
    
    Parameters
    ----------
    y_true : np.ndarray
        True labels.
    y_pred : np.ndarray
        Predicted labels.
    model_name : str
        Name of the model.
    figsize : Tuple[int, int]
        Figure size.
    save_path : str, optional
        Path to save the figure.
    """
    from sklearn.metrics import confusion_matrix
    
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=figsize)
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Negative', 'Positive'],
                yticklabels=['Negative', 'Positive'])
    
    plt.xlabel('Predicted', fontsize=12)
    plt.ylabel('Actual', fontsize=12)
    plt.title(f'{model_name} - Confusion Matrix', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_prediction_distribution(
    y_proba: np.ndarray,
    y_true: Optional[np.ndarray] = None,
    model_name: str = 'Model',
    figsize: Tuple[int, int] = (12, 5),
    save_path: Optional[str] = None
) -> None:
    """
    Plot distribution of predicted probabilities.
    
    Parameters
    ----------
    y_proba : np.ndarray
        Predicted probabilities.
    y_true : np.ndarray, optional
        True labels for stratified plot.
    model_name : str
        Name of the model.
    figsize : Tuple[int, int]
        Figure size.
    save_path : str, optional
        Path to save the figure.
    """
    n_plots = 2 if y_true is not None else 1
    fig, axes = plt.subplots(1, n_plots, figsize=figsize)
    
    if n_plots == 1:
        axes = [axes]
    
    # Overall distribution
    axes[0].hist(y_proba, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    axes[0].axvline(np.mean(y_proba), color='red', linestyle='--', linewidth=2,
                   label=f'Mean: {np.mean(y_proba):.3f}')
    axes[0].set_xlabel('Predicted Probability', fontsize=11)
    axes[0].set_ylabel('Frequency', fontsize=11)
    axes[0].set_title(f'{model_name} - Prediction Distribution', fontsize=12, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Stratified distribution
    if y_true is not None:
        y_true_array = np.array(y_true)
        pos_proba = y_proba[y_true_array == 1]
        neg_proba = y_proba[y_true_array == 0]
        
        axes[1].hist(neg_proba, bins=20, alpha=0.6, label=f'Negative (n={len(neg_proba)})',
                    color='lightcoral')
        axes[1].hist(pos_proba, bins=20, alpha=0.6, label=f'Positive (n={len(pos_proba)})',
                    color='lightgreen')
        axes[1].set_xlabel('Predicted Probability', fontsize=11)
        axes[1].set_ylabel('Frequency', fontsize=11)
        axes[1].set_title(f'{model_name} - Predictions by Outcome', fontsize=12, fontweight='bold')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_radar_chart(
    results: Dict[str, Dict[str, Any]],
    dataset: str = 'external',
    top_n: int = 4,
    metrics: List[str] = None,
    figsize: Tuple[int, int] = (10, 10),
    save_path: Optional[str] = None
) -> None:
    """
    Plot radar chart comparing top models.
    
    Parameters
    ----------
    results : Dict[str, Dict[str, Any]]
        Model evaluation results.
    dataset : str
        Dataset to plot.
    top_n : int
        Number of top models to show.
    metrics : List[str], optional
        Metrics to include.
    figsize : Tuple[int, int]
        Figure size.
    save_path : str, optional
        Path to save the figure.
    """
    if metrics is None:
        metrics = ['auc', 'accuracy', 'precision', 'recall', 'f1']
    
    # Sort by AUC and get top N
    sorted_models = sorted(
        results.items(),
        key=lambda x: x[1][f'{dataset}_metrics']['auc'],
        reverse=True
    )[:top_n]
    
    # Prepare angles
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]
    
    fig, ax = plt.subplots(figsize=figsize, subplot_kw=dict(projection='polar'))
    
    colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12']
    
    for i, (name, result) in enumerate(sorted_models):
        values = [result[f'{dataset}_metrics'][m] for m in metrics]
        values += values[:1]
        
        color = colors[i % len(colors)]
        ax.plot(angles, values, 'o-', linewidth=2, label=name, color=color)
        ax.fill(angles, values, alpha=0.25, color=color)
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([m.upper() for m in metrics], fontsize=11, fontweight='bold')
    ax.set_ylim(0, 1)
    ax.set_title(f'Performance Radar Chart - {dataset.capitalize()} Validation\n(Top {top_n} Models)',
                fontsize=14, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=10)
    ax.grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


if __name__ == "__main__":
    print("Visualization Module")
    print("=" * 50)
    print("Usage:")
    print("  from src.visualization import plot_roc_curves")
    print("  plot_roc_curves(results, y_true)")
