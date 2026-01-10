"""
ALF-ML-Prediction: Machine Learning for Acute Liver Failure Outcome Prediction

This package provides a comprehensive ML pipeline for predicting outcomes
in Acute Liver Failure patients.
"""

__version__ = "1.0.0"
__author__ = "Your Name"

from .data_preprocessing import preprocess_data, preprocess_data_with_exclusion
from .model_training import define_models, train_all_models
from .model_evaluation import calculate_metrics, evaluate_models
from .statistical_testing import bootstrap_test, delong_test
from .visualization import plot_roc_curves, plot_calibration, plot_feature_importance
from .shap_analysis import shap_summary_plot, mean_shap_bar_plot
from .prediction import predict_new_data

__all__ = [
    "preprocess_data",
    "preprocess_data_with_exclusion",
    "define_models",
    "train_all_models",
    "calculate_metrics",
    "evaluate_models",
    "bootstrap_test",
    "delong_test",
    "plot_roc_curves",
    "plot_calibration",
    "plot_feature_importance",
    "shap_summary_plot",
    "mean_shap_bar_plot",
    "predict_new_data",
]
