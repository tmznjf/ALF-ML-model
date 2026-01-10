"""
Model Training Module for ALF-ML-Prediction

This module handles model definition, hyperparameter tuning, and training.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import (
    RandomForestClassifier, 
    GradientBoostingClassifier, 
    AdaBoostClassifier
)
import xgboost as xgb
from typing import Dict, Tuple, Any, Optional
import joblib
import warnings

warnings.filterwarnings('ignore')


def define_models() -> Dict[str, Dict[str, Any]]:
    """
    Define models with their hyperparameter search spaces.
    
    Returns
    -------
    Dict[str, Dict[str, Any]]
        Dictionary of models with their configurations.
    """
    models_with_params = {
        'Logistic Regression': {
            'model': LogisticRegression(random_state=42, max_iter=2000),
            'params': {
                'C': [0.01, 0.1, 1.0, 10.0],
                'penalty': ['l1', 'l2'],
                'solver': ['liblinear', 'saga'],
                'class_weight': [None, 'balanced']
            },
            'search_type': 'grid'
        },
        
        'SVM': {
            'model': SVC(random_state=42, probability=True),
            'params': {
                'C': [0.1, 1.0, 10.0],
                'gamma': ['scale', 'auto', 0.001, 0.01],
                'kernel': ['rbf', 'poly'],
                'class_weight': [None, 'balanced']
            },
            'search_type': 'random'
        },
        
        'Random Forest': {
            'model': RandomForestClassifier(random_state=42),
            'params': {
                'n_estimators': [50, 100, 200],
                'max_depth': [5, 10, 15, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 5],
                'max_features': ['sqrt', 'log2'],
                'class_weight': [None, 'balanced']
            },
            'search_type': 'random'
        },
        
        'Gradient Boosting': {
            'model': GradientBoostingClassifier(random_state=42),
            'params': {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5, 7],
                'min_samples_split': [2, 5, 10],
                'subsample': [0.8, 0.9, 1.0]
            },
            'search_type': 'random'
        },
        
        'AdaBoost': {
            'model': AdaBoostClassifier(random_state=42, algorithm='SAMME'),
            'params': {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.5, 1.0]
            },
            'search_type': 'grid'
        },
        
        'XGBoost': {
            'model': xgb.XGBClassifier(random_state=42, eval_metric='logloss'),
            'params': {
                'n_estimators': [100, 200],
                'learning_rate': [0.01, 0.1],
                'max_depth': [3, 5, 7],
                'subsample': [0.8, 1.0],
                'colsample_bytree': [0.8, 1.0]
            },
            'search_type': 'random'
        }
    }
    
    return models_with_params


def train_single_model(
    model_config: Dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_folds: int = 3,
    n_iter: int = 20,
    scoring: str = 'roc_auc',
    verbose: int = 0
) -> Tuple[Any, Dict[str, Any], float]:
    """
    Train a single model with hyperparameter tuning.
    
    Parameters
    ----------
    model_config : Dict[str, Any]
        Model configuration with base model and parameter grid.
    X_train : pd.DataFrame
        Training features.
    y_train : pd.Series
        Training target.
    cv_folds : int
        Number of cross-validation folds.
    n_iter : int
        Number of iterations for RandomizedSearchCV.
    scoring : str
        Scoring metric for optimization.
    verbose : int
        Verbosity level.
        
    Returns
    -------
    Tuple containing:
        - best_model: Trained model with best parameters
        - best_params: Best hyperparameters found
        - best_cv_score: Best cross-validation score
    """
    base_model = model_config['model']
    param_grid = model_config['params']
    search_type = model_config['search_type']
    
    if search_type == 'grid':
        search = GridSearchCV(
            base_model, 
            param_grid, 
            cv=cv_folds, 
            scoring=scoring, 
            n_jobs=-1, 
            verbose=verbose
        )
    else:
        search = RandomizedSearchCV(
            base_model, 
            param_grid, 
            n_iter=n_iter, 
            cv=cv_folds,
            scoring=scoring, 
            random_state=42, 
            n_jobs=-1, 
            verbose=verbose
        )
    
    search.fit(X_train, y_train)
    
    return search.best_estimator_, search.best_params_, search.best_score_


def train_all_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    models_config: Optional[Dict[str, Dict[str, Any]]] = None,
    cv_folds: int = 3,
    n_iter: int = 20,
    verbose: bool = True
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """
    Train all models with hyperparameter tuning.
    
    Parameters
    ----------
    X_train : pd.DataFrame
        Training features.
    y_train : pd.Series
        Training target.
    models_config : Dict[str, Dict[str, Any]], optional
        Model configurations. If None, uses default models.
    cv_folds : int
        Number of cross-validation folds.
    n_iter : int
        Number of iterations for RandomizedSearchCV.
    verbose : bool
        Whether to print progress.
        
    Returns
    -------
    Tuple containing:
        - trained_models: Dictionary of trained models
        - tuning_results: Dictionary of tuning results
    """
    if models_config is None:
        models_config = define_models()
    
    trained_models = {}
    tuning_results = {}
    
    if verbose:
        print(f"\n🤖 Training {len(models_config)} models...")
    
    for name, config in models_config.items():
        if verbose:
            print(f"\n📈 Training {name}...")
        
        try:
            best_model, best_params, best_score = train_single_model(
                config, X_train, y_train, 
                cv_folds=cv_folds, 
                n_iter=n_iter
            )
            
            trained_models[name] = best_model
            tuning_results[name] = {
                'best_params': best_params,
                'best_cv_score': best_score
            }
            
            if verbose:
                print(f"  ✅ CV AUC: {best_score:.4f}")
                
        except Exception as e:
            if verbose:
                print(f"  ❌ {name} failed: {e}")
            continue
    
    if verbose:
        print(f"\n✅ Training complete: {len(trained_models)} models trained")
    
    return trained_models, tuning_results


def save_model(model: Any, filepath: str) -> None:
    """
    Save a trained model to disk.
    
    Parameters
    ----------
    model : Any
        Trained model to save.
    filepath : str
        Path to save the model.
    """
    joblib.dump(model, filepath)
    print(f"✅ Model saved to {filepath}")


def load_model(filepath: str) -> Any:
    """
    Load a trained model from disk.
    
    Parameters
    ----------
    filepath : str
        Path to the saved model.
        
    Returns
    -------
    Any
        Loaded model.
    """
    model = joblib.load(filepath)
    print(f"✅ Model loaded from {filepath}")
    return model


def save_all_models(
    trained_models: Dict[str, Any],
    output_dir: str = 'models'
) -> Dict[str, str]:
    """
    Save all trained models to disk.
    
    Parameters
    ----------
    trained_models : Dict[str, Any]
        Dictionary of trained models.
    output_dir : str
        Directory to save models.
        
    Returns
    -------
    Dict[str, str]
        Dictionary mapping model names to file paths.
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    saved_paths = {}
    for name, model in trained_models.items():
        safe_name = name.replace(' ', '_').lower()
        filepath = os.path.join(output_dir, f"{safe_name}.joblib")
        save_model(model, filepath)
        saved_paths[name] = filepath
    
    return saved_paths


if __name__ == "__main__":
    print("Model Training Module")
    print("=" * 50)
    print("Usage:")
    print("  from src.model_training import train_all_models")
    print("  trained_models, tuning_results = train_all_models(X_train, y_train)")
