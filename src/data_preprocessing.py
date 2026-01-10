"""
Data Preprocessing Module for ALF-ML-Prediction

This module handles data loading, cleaning, and preprocessing for the ML pipeline.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from typing import Tuple, List, Optional
import warnings

warnings.filterwarnings('ignore')


# Default features to exclude from analysis
DEFAULT_EXCLUDED_FEATURES = ['ALFSG_index', 'MELD_UNOS', 'MELD3.0', 'Ascites']


def load_data(
    derivation_path: str,
    validation_path: str
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load derivation and validation datasets from CSV files.
    
    Parameters
    ----------
    derivation_path : str
        Path to the derivation dataset CSV file.
    validation_path : str
        Path to the validation dataset CSV file.
        
    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        Derivation and validation DataFrames.
    """
    derivation_df = pd.read_csv(derivation_path)
    validation_df = pd.read_csv(validation_path)
    
    print(f"✅ Derivation data loaded: {derivation_df.shape}")
    print(f"✅ Validation data loaded: {validation_df.shape}")
    
    return derivation_df, validation_df


def preprocess_data_with_exclusion(
    derivation_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    excluded_features: List[str] = None,
    target_column: str = 'OUTCOME'
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, List[str], StandardScaler]:
    """
    Preprocess data with feature exclusion and standardization.
    
    Parameters
    ----------
    derivation_df : pd.DataFrame
        Derivation dataset.
    validation_df : pd.DataFrame
        Validation dataset.
    excluded_features : List[str], optional
        List of features to exclude. Defaults to clinical scores.
    target_column : str
        Name of the target column. Default is 'OUTCOME'.
        
    Returns
    -------
    Tuple containing:
        - X_derivation_scaled: Preprocessed derivation features
        - X_validation_scaled: Preprocessed validation features
        - y_derivation: Derivation target
        - y_validation: Validation target
        - excluded_found: List of features that were actually excluded
        - scaler: Fitted StandardScaler object
    """
    print("\n🔧 Preprocessing data...")
    
    if excluded_features is None:
        excluded_features = DEFAULT_EXCLUDED_FEATURES
    
    # Separate features and target
    X_derivation = derivation_df.drop(target_column, axis=1)
    y_derivation = derivation_df[target_column]
    X_validation = validation_df.drop(target_column, axis=1)
    y_validation = validation_df[target_column]
    
    # Find common columns
    common_cols = list(set(X_derivation.columns) & set(X_validation.columns))
    
    # Remove excluded features
    excluded_found = []
    for exclude_feature in excluded_features:
        if exclude_feature in common_cols:
            common_cols.remove(exclude_feature)
            excluded_found.append(exclude_feature)
    
    print(f"🚫 Excluded features: {excluded_found}")
    
    common_cols.sort()
    X_derivation = X_derivation[common_cols]
    X_validation = X_validation[common_cols]
    
    print(f"✅ Features to use: {len(common_cols)}")
    
    # Convert to numeric
    for col in common_cols:
        X_derivation[col] = pd.to_numeric(X_derivation[col], errors='coerce')
        X_validation[col] = pd.to_numeric(X_validation[col], errors='coerce')
    
    # Handle missing values
    X_derivation = X_derivation.fillna(X_derivation.mean())
    X_validation = X_validation.fillna(X_derivation.mean())
    
    # Standardize features
    scaler = StandardScaler()
    X_derivation_scaled = scaler.fit_transform(X_derivation)
    X_validation_scaled = scaler.transform(X_validation)
    
    X_derivation_scaled = pd.DataFrame(X_derivation_scaled, columns=common_cols)
    X_validation_scaled = pd.DataFrame(X_validation_scaled, columns=common_cols)
    
    print(f"✅ Preprocessing complete")
    
    return (X_derivation_scaled, X_validation_scaled, 
            y_derivation, y_validation, 
            excluded_found, scaler)


def preprocess_data(
    derivation_path: str,
    validation_path: str,
    excluded_features: List[str] = None,
    target_column: str = 'OUTCOME',
    test_size: float = 0.3,
    random_state: int = 42
) -> dict:
    """
    Complete data preprocessing pipeline.
    
    Parameters
    ----------
    derivation_path : str
        Path to derivation CSV file.
    validation_path : str
        Path to validation CSV file.
    excluded_features : List[str], optional
        Features to exclude from analysis.
    target_column : str
        Name of target column.
    test_size : float
        Proportion for internal validation split.
    random_state : int
        Random seed for reproducibility.
        
    Returns
    -------
    dict
        Dictionary containing all preprocessed data and metadata.
    """
    # Load data
    derivation_df, validation_df = load_data(derivation_path, validation_path)
    
    # Preprocess
    (X_derivation, X_validation, 
     y_derivation, y_validation,
     excluded_found, scaler) = preprocess_data_with_exclusion(
        derivation_df, validation_df, 
        excluded_features, target_column
    )
    
    # Split derivation into train and internal validation
    X_train, X_internal_val, y_train, y_internal_val = train_test_split(
        X_derivation, y_derivation, 
        test_size=test_size, 
        random_state=random_state, 
        stratify=y_derivation
    )
    
    print(f"\n📊 Data split:")
    print(f"  Training: {X_train.shape[0]} samples")
    print(f"  Internal Validation: {X_internal_val.shape[0]} samples")
    print(f"  External Validation: {X_validation.shape[0]} samples")
    
    return {
        'X_train': X_train,
        'X_internal_val': X_internal_val,
        'X_external_val': X_validation,
        'y_train': y_train,
        'y_internal_val': y_internal_val,
        'y_external_val': y_validation,
        'X_derivation': X_derivation,
        'y_derivation': y_derivation,
        'derivation_df': derivation_df,
        'validation_df': validation_df,
        'excluded_features': excluded_found,
        'scaler': scaler,
        'feature_names': list(X_train.columns)
    }


def preprocess_new_data(
    new_df: pd.DataFrame,
    scaler: StandardScaler,
    feature_names: List[str],
    target_column: str = 'OUTCOME'
) -> Tuple[pd.DataFrame, Optional[pd.Series], List[str], List[str]]:
    """
    Preprocess new data for prediction using fitted scaler.
    
    Parameters
    ----------
    new_df : pd.DataFrame
        New dataset to preprocess.
    scaler : StandardScaler
        Fitted scaler from training data.
    feature_names : List[str]
        List of feature names used in training.
    target_column : str
        Name of target column if present.
        
    Returns
    -------
    Tuple containing:
        - X_new_scaled: Preprocessed features
        - y_new: Target values (or None if not present)
        - available_features: Features found in new data
        - missing_features: Features not found in new data
    """
    print("\n🔧 Preprocessing new data...")
    
    # Check for target column
    has_outcome = target_column in new_df.columns
    if has_outcome:
        y_new = new_df[target_column]
        X_new = new_df.drop(target_column, axis=1)
        print(f"✅ Target column found - performance evaluation possible")
    else:
        y_new = None
        X_new = new_df.copy()
        print(f"⚠️ No target column - prediction only")
    
    # Match features
    available_features = [f for f in feature_names if f in X_new.columns]
    missing_features = [f for f in feature_names if f not in X_new.columns]
    
    print(f"✅ Available features: {len(available_features)}/{len(feature_names)}")
    if missing_features:
        print(f"❌ Missing features: {missing_features}")
    
    # Select and preprocess features
    X_new_selected = X_new[available_features].copy()
    
    # Convert to numeric
    for col in available_features:
        X_new_selected[col] = pd.to_numeric(X_new_selected[col], errors='coerce')
    
    # Fill missing values with 0 (will be scaled)
    X_new_selected = X_new_selected.fillna(0)
    
    # Scale using fitted scaler
    # Need to handle case where not all features are present
    X_full = pd.DataFrame(0, index=X_new_selected.index, columns=feature_names)
    X_full[available_features] = X_new_selected[available_features]
    
    X_new_scaled = scaler.transform(X_full)
    X_new_scaled = pd.DataFrame(X_new_scaled, columns=feature_names)
    
    print(f"✅ Preprocessing complete")
    
    return X_new_scaled, y_new, available_features, missing_features


if __name__ == "__main__":
    # Example usage
    print("Data Preprocessing Module")
    print("=" * 50)
    print("Usage:")
    print("  from src.data_preprocessing import preprocess_data")
    print("  data = preprocess_data('derivation.csv', 'validation.csv')")
