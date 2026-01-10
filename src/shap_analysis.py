"""
SHAP Analysis Module for ALF-ML-Prediction

This module handles SHAP (SHapley Additive exPlanations) value analysis
for model interpretation.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from typing import Any, Optional, Tuple, List
from matplotlib.colors import LinearSegmentedColormap
import warnings

warnings.filterwarnings('ignore')


def calculate_shap_values(
    model: Any,
    X: pd.DataFrame,
    sample_size: int = 200,
    random_state: int = 42
) -> Tuple[np.ndarray, pd.DataFrame]:
    """
    Calculate SHAP values for a model.
    
    Parameters
    ----------
    model : Any
        Trained tree-based model.
    X : pd.DataFrame
        Features to explain.
    sample_size : int
        Number of samples to use.
    random_state : int
        Random seed.
        
    Returns
    -------
    Tuple[np.ndarray, pd.DataFrame]
        SHAP values and sampled features.
    """
    np.random.seed(random_state)
    
    sample_size = min(sample_size, len(X))
    sample_idx = np.random.choice(len(X), sample_size, replace=False)
    X_sample = X.iloc[sample_idx].copy()
    
    print(f"📊 Calculating SHAP values for {sample_size} samples...")
    
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    elif len(shap_values.shape) == 3:
        shap_values = shap_values[:, :, 1]
    
    print(f"✅ SHAP values calculated")
    
    return shap_values, X_sample


def shap_summary_plot(
    model: Any,
    X: pd.DataFrame,
    model_name: str = 'Model',
    sample_size: int = 200,
    figsize: Tuple[int, int] = None,
    save_path: Optional[str] = None
) -> Tuple[np.ndarray, pd.DataFrame]:
    """
    Create SHAP summary plot (beeswarm plot).
    """
    shap_values, X_sample = calculate_shap_values(model, X, sample_size)
    
    n_features = len(X_sample.columns)
    if figsize is None:
        figsize = (10, max(8, n_features * 0.4))
    
    feature_importance = np.abs(shap_values).mean(axis=0)
    sorted_idx = np.argsort(feature_importance)
    feature_names = [X_sample.columns[i] for i in sorted_idx]
    
    fig, ax = plt.subplots(figsize=figsize)
    
    colors = ['#3498db', '#e74c3c']
    cmap = LinearSegmentedColormap.from_list('custom', colors, N=100)
    
    for i, feature_idx in enumerate(sorted_idx):
        y_pos = i
        shap_vals = shap_values[:, feature_idx]
        feature_vals = X_sample.iloc[:, feature_idx].values
        
        valid_mask = ~(np.isnan(shap_vals) | np.isnan(feature_vals))
        if np.sum(valid_mask) < 3:
            continue
        
        shap_clean = shap_vals[valid_mask]
        feature_clean = feature_vals[valid_mask]
        
        try:
            if len(np.unique(shap_clean)) > 1:
                parts = ax.violinplot([shap_clean], positions=[y_pos], vert=False,
                                    widths=0.7, showmeans=False, showmedians=False, 
                                    showextrema=False)
                for pc in parts['bodies']:
                    pc.set_facecolor('#E8E8E8')
                    pc.set_alpha(0.6)
                    pc.set_edgecolor('gray')
            
            if len(shap_clean) > 30:
                sample_indices = np.random.choice(len(shap_clean), 30, replace=False)
                shap_plot = shap_clean[sample_indices]
                feature_plot = feature_clean[sample_indices]
            else:
                shap_plot = shap_clean
                feature_plot = feature_clean
            
            if len(feature_plot) > 0 and np.std(feature_plot) > 1e-6:
                norm_vals = (feature_plot - np.min(feature_plot)) / (np.max(feature_plot) - np.min(feature_plot))
            else:
                norm_vals = np.ones_like(feature_plot) * 0.5
            
            y_jitter = np.random.normal(y_pos, 0.05, len(shap_plot))
            
            ax.scatter(shap_plot, y_jitter, c=norm_vals, cmap=cmap,
                      s=20, alpha=0.7, edgecolors='white', linewidth=0.3)
        except:
            mean_shap = np.nanmean(shap_clean)
            if not np.isnan(mean_shap):
                ax.scatter([mean_shap], [y_pos], c='red', s=30, alpha=0.8, marker='D')
    
    ax.set_yticks(range(n_features))
    ax.set_yticklabels(feature_names, fontsize=10)
    ax.set_xlabel('SHAP value (impact on model output)', fontsize=12, fontweight='bold')
    ax.set_title(f'{model_name} - SHAP Summary Plot', fontsize=14, fontweight='bold')
    ax.axvline(x=0, color='black', linestyle='-', alpha=0.8, linewidth=1.5)
    ax.grid(True, alpha=0.3, axis='x')
    
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, aspect=25, shrink=0.8)
    cbar.set_label('Feature value', fontsize=11, fontweight='bold')
    cbar.set_ticks([0, 0.5, 1])
    cbar.set_ticklabels(['Low', '', 'High'])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Figure saved to {save_path}")
    
    plt.show()
    
    return shap_values, X_sample


def mean_shap_bar_plot(
    shap_values: np.ndarray,
    feature_names: List[str],
    model_name: str = 'Model',
    top_n: int = 15,
    figsize: Tuple[int, int] = (14, 8),
    save_path: Optional[str] = None
) -> pd.DataFrame:
    """
    Create bar plot of mean absolute SHAP values.
    """
    print(f"\n📊 Creating Mean SHAP Values Bar Plot...")
    
    mean_shap = np.abs(shap_values).mean(axis=0)
    
    sorted_idx = np.argsort(mean_shap)[::-1]
    sorted_features = [feature_names[i] for i in sorted_idx]
    sorted_values = mean_shap[sorted_idx]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    colors1 = plt.cm.viridis(np.linspace(0, 1, len(feature_names)))
    bars1 = ax1.barh(range(len(feature_names)), sorted_values, color=colors1, alpha=0.8)
    
    ax1.set_yticks(range(len(feature_names)))
    ax1.set_yticklabels(sorted_features, fontsize=9)
    ax1.set_xlabel('Mean |SHAP value|', fontsize=12, fontweight='bold')
    ax1.set_title(f'{model_name} - Mean SHAP Values', fontsize=12, fontweight='bold')
    ax1.invert_yaxis()
    ax1.grid(True, alpha=0.3, axis='x')
    
    top_n = min(top_n, len(feature_names))
    colors2 = plt.cm.plasma(np.linspace(0, 1, top_n))
    bars2 = ax2.bar(range(top_n), sorted_values[:top_n], color=colors2, alpha=0.8, edgecolor='black')
    
    ax2.set_xticks(range(top_n))
    ax2.set_xticklabels(sorted_features[:top_n], rotation=45, ha='right', fontsize=10)
    ax2.set_ylabel('Mean |SHAP value|', fontsize=12, fontweight='bold')
    ax2.set_title(f'{model_name} - Top {top_n} Features', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()
    
    ranking_df = pd.DataFrame({
        'Rank': range(1, len(sorted_features) + 1),
        'Feature': sorted_features,
        'Mean_SHAP': sorted_values,
        'Relative_Importance_%': (sorted_values / sorted_values[0]) * 100
    })
    
    print(f"\n📋 {model_name} Feature Importance Ranking:")
    print("-" * 60)
    for i, (feature, value) in enumerate(zip(sorted_features[:10], sorted_values[:10])):
        relative = (value / sorted_values[0]) * 100
        print(f"{i+1:<6} {feature:<25} {value:<15.6f} {relative:<10.1f}%")
    
    return ranking_df


if __name__ == "__main__":
    print("SHAP Analysis Module")
    print("=" * 50)
    print("Usage:")
    print("  from src.shap_analysis import shap_summary_plot")
    print("  shap_values, X_sample = shap_summary_plot(model, X_validation)")
