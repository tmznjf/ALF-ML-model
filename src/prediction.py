"""
Prediction Module for ALF-ML-Prediction

This module handles prediction on new datasets.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
from typing import Dict, Any, Tuple, Optional, List
import datetime
import os
import warnings

warnings.filterwarnings('ignore')


def predict_new_data(
    model: Any,
    X_new: pd.DataFrame,
    scaler: Any,
    feature_names: List[str],
    model_name: str = 'Model',
    y_true: Optional[pd.Series] = None
) -> Dict[str, Any]:
    """
    Make predictions on new data.
    
    Parameters
    ----------
    model : Any
        Trained model.
    X_new : pd.DataFrame
        New data features.
    scaler : Any
        Fitted StandardScaler.
    feature_names : List[str]
        Feature names used in training.
    model_name : str
        Name of the model.
    y_true : pd.Series, optional
        True labels if available.
        
    Returns
    -------
    Dict[str, Any]
        Prediction results and metrics.
    """
    print(f"\n🔮 Making predictions with {model_name}...")
    
    # Match features
    available_features = [f for f in feature_names if f in X_new.columns]
    missing_features = [f for f in feature_names if f not in X_new.columns]
    
    print(f"  ✅ Available features: {len(available_features)}/{len(feature_names)}")
    if missing_features:
        print(f"  ❌ Missing features: {len(missing_features)}")
    
    # Prepare data
    X_prepared = pd.DataFrame(0, index=X_new.index, columns=feature_names)
    
    for col in available_features:
        X_prepared[col] = pd.to_numeric(X_new[col], errors='coerce').fillna(0)
    
    # Scale
    X_scaled = scaler.transform(X_prepared)
    X_scaled = pd.DataFrame(X_scaled, columns=feature_names, index=X_new.index)
    
    # Predict
    y_pred_proba = model.predict_proba(X_scaled)[:, 1]
    y_pred_class = model.predict(X_scaled)
    
    print(f"  ✅ Predictions complete: {len(y_pred_proba)} samples")
    
    # Calculate metrics if labels available
    metrics = None
    if y_true is not None:
        try:
            metrics = {
                'auc': roc_auc_score(y_true, y_pred_proba),
                'accuracy': accuracy_score(y_true, y_pred_class),
                'precision': precision_score(y_true, y_pred_class, average='weighted', zero_division=0),
                'recall': recall_score(y_true, y_pred_class, average='weighted', zero_division=0),
                'f1': f1_score(y_true, y_pred_class, average='weighted', zero_division=0)
            }
            print(f"\n📊 Performance Metrics:")
            print(f"  AUC: {metrics['auc']:.4f}")
            print(f"  Accuracy: {metrics['accuracy']:.4f}")
            print(f"  Recall: {metrics['recall']:.4f}")
        except Exception as e:
            print(f"  ⚠️ Could not calculate metrics: {e}")
    
    return {
        'y_pred_proba': y_pred_proba,
        'y_pred_class': y_pred_class,
        'metrics': metrics,
        'available_features': available_features,
        'missing_features': missing_features,
        'model_name': model_name
    }


def create_prediction_results_csv(
    original_df: pd.DataFrame,
    prediction_results: Dict[str, Any],
    trained_models: Dict[str, Any],
    X_scaled: pd.DataFrame,
    scaler: Any,
    feature_names: List[str],
    output_dir: str = 'outputs',
    include_all_models: bool = True
) -> pd.DataFrame:
    """
    Create CSV file with prediction results.
    
    Parameters
    ----------
    original_df : pd.DataFrame
        Original data.
    prediction_results : Dict[str, Any]
        Results from primary model.
    trained_models : Dict[str, Any]
        Dictionary of all trained models.
    X_scaled : pd.DataFrame
        Scaled features.
    scaler : Any
        Fitted scaler.
    feature_names : List[str]
        Feature names.
    output_dir : str
        Output directory.
    include_all_models : bool
        Whether to include predictions from all models.
        
    Returns
    -------
    pd.DataFrame
        Results DataFrame with predictions.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Create results DataFrame
    results_df = original_df.copy()
    
    # Add primary model predictions
    primary_model = prediction_results['model_name']
    results_df[f'{primary_model}_Probability'] = prediction_results['y_pred_proba']
    results_df[f'{primary_model}_Prediction'] = prediction_results['y_pred_class']
    
    # Add other models if requested
    if include_all_models and trained_models:
        for name, model in trained_models.items():
            if name != primary_model:
                try:
                    y_proba = model.predict_proba(X_scaled)[:, 1]
                    y_pred = model.predict(X_scaled)
                    results_df[f'{name}_Probability'] = y_proba
                    results_df[f'{name}_Prediction'] = y_pred
                except:
                    continue
    
    # Add metadata
    results_df['Prediction_Timestamp'] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    results_df['Primary_Model'] = primary_model
    
    # Save to CSV
    filename = f"predictions_{timestamp}.csv"
    filepath = os.path.join(output_dir, filename)
    results_df.to_csv(filepath, index=False)
    
    print(f"\n✅ Predictions saved to: {filepath}")
    print(f"   Shape: {results_df.shape}")
    
    return results_df


def batch_predict(
    models: Dict[str, Any],
    X: pd.DataFrame,
    y: Optional[pd.Series] = None
) -> pd.DataFrame:
    """
    Get predictions from all models.
    
    Parameters
    ----------
    models : Dict[str, Any]
        Dictionary of trained models.
    X : pd.DataFrame
        Features (already scaled).
    y : pd.Series, optional
        True labels.
        
    Returns
    -------
    pd.DataFrame
        DataFrame with predictions from all models.
    """
    results = {'index': X.index}
    
    for name, model in models.items():
        try:
            proba = model.predict_proba(X)[:, 1]
            pred = model.predict(X)
            results[f'{name}_proba'] = proba
            results[f'{name}_pred'] = pred
        except Exception as e:
            print(f"❌ {name} prediction failed: {e}")
    
    df = pd.DataFrame(results).set_index('index')
    
    # Add ensemble prediction (mean of all probabilities)
    proba_cols = [c for c in df.columns if c.endswith('_proba')]
    if proba_cols:
        df['Ensemble_proba'] = df[proba_cols].mean(axis=1)
        df['Ensemble_pred'] = (df['Ensemble_proba'] > 0.5).astype(int)
    
    return df


def risk_stratification(
    y_proba: np.ndarray,
    thresholds: Tuple[float, float] = (0.3, 0.5)
) -> np.ndarray:
    """
    Stratify patients into risk categories.
    
    Parameters
    ----------
    y_proba : np.ndarray
        Predicted probabilities.
    thresholds : Tuple[float, float]
        Low and high risk thresholds.
        
    Returns
    -------
    np.ndarray
        Risk categories.
    """
    low_thresh, high_thresh = thresholds
    
    risk_categories = np.where(
        y_proba < low_thresh, 'Low Risk',
        np.where(y_proba < high_thresh, 'Moderate Risk', 'High Risk')
    )
    
    return risk_categories


def generate_prediction_report(
    prediction_results: Dict[str, Any],
    original_metrics: Optional[Dict[str, float]] = None
) -> str:
    """
    Generate a text report of predictions.
    
    Parameters
    ----------
    prediction_results : Dict[str, Any]
        Prediction results.
    original_metrics : Dict[str, float], optional
        Original validation metrics for comparison.
        
    Returns
    -------
    str
        Formatted report string.
    """
    report = []
    report.append("=" * 60)
    report.append("PREDICTION REPORT")
    report.append("=" * 60)
    report.append(f"\nModel: {prediction_results['model_name']}")
    report.append(f"Timestamp: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Prediction summary
    y_proba = prediction_results['y_pred_proba']
    y_pred = prediction_results['y_pred_class']
    
    report.append(f"\n📊 Prediction Summary:")
    report.append(f"  Total samples: {len(y_proba)}")
    report.append(f"  Predicted Positive: {sum(y_pred)} ({sum(y_pred)/len(y_pred)*100:.1f}%)")
    report.append(f"  Predicted Negative: {len(y_pred) - sum(y_pred)} ({(len(y_pred)-sum(y_pred))/len(y_pred)*100:.1f}%)")
    
    report.append(f"\n📈 Probability Distribution:")
    report.append(f"  Mean: {np.mean(y_proba):.3f}")
    report.append(f"  Std: {np.std(y_proba):.3f}")
    report.append(f"  Range: {np.min(y_proba):.3f} - {np.max(y_proba):.3f}")
    
    # Risk stratification
    risk_cats = risk_stratification(y_proba)
    report.append(f"\n🏥 Risk Stratification:")
    for cat in ['Low Risk', 'Moderate Risk', 'High Risk']:
        count = sum(risk_cats == cat)
        report.append(f"  {cat}: {count} ({count/len(risk_cats)*100:.1f}%)")
    
    # Metrics if available
    if prediction_results['metrics']:
        metrics = prediction_results['metrics']
        report.append(f"\n📊 Performance Metrics:")
        report.append(f"  AUC: {metrics['auc']:.4f}")
        report.append(f"  Accuracy: {metrics['accuracy']:.4f}")
        report.append(f"  Precision: {metrics['precision']:.4f}")
        report.append(f"  Recall: {metrics['recall']:.4f}")
        report.append(f"  F1 Score: {metrics['f1']:.4f}")
        
        # Compare with original if available
        if original_metrics:
            report.append(f"\n🔄 Comparison with Original Validation:")
            report.append(f"  Original AUC: {original_metrics['auc']:.4f}")
            report.append(f"  Current AUC: {metrics['auc']:.4f}")
            report.append(f"  Difference: {metrics['auc'] - original_metrics['auc']:+.4f}")
    
    # Feature availability
    report.append(f"\n🔧 Feature Availability:")
    report.append(f"  Available: {len(prediction_results['available_features'])}")
    report.append(f"  Missing: {len(prediction_results['missing_features'])}")
    
    report.append("\n" + "=" * 60)
    
    return "\n".join(report)


def main():
    """Command line interface for predictions."""
    import argparse
    
    parser = argparse.ArgumentParser(description='ALF-ML-Prediction: Make predictions on new data')
    parser.add_argument('--data', type=str, required=True, help='Path to new data CSV')
    parser.add_argument('--model', type=str, required=True, help='Path to saved model')
    parser.add_argument('--scaler', type=str, required=True, help='Path to saved scaler')
    parser.add_argument('--output', type=str, default='outputs', help='Output directory')
    
    args = parser.parse_args()
    
    print(f"Loading model from {args.model}...")
    print(f"Loading data from {args.data}...")
    
    # This would be implemented based on actual usage
    print("Command line prediction not fully implemented. Use Python API.")


if __name__ == "__main__":
    main()
