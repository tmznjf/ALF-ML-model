"""
Tests for ALF-ML-Prediction

Run tests with: pytest tests/
"""

import pytest
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification


class TestDataPreprocessing:
    """Tests for data preprocessing module."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing."""
        X, y = make_classification(
            n_samples=200, 
            n_features=10, 
            n_informative=5,
            n_classes=2, 
            random_state=42
        )
        
        feature_names = [f'feature_{i}' for i in range(10)]
        feature_names += ['ALFSG_index', 'MELD_UNOS', 'MELD3.0', 'Ascites']
        
        # Add excluded features
        X_extended = np.column_stack([
            X,
            np.random.randn(200),  # ALFSG_index
            np.random.randn(200),  # MELD_UNOS
            np.random.randn(200),  # MELD3.0
            np.random.randn(200),  # Ascites
        ])
        
        df = pd.DataFrame(X_extended, columns=feature_names)
        df['OUTCOME'] = y
        
        return df
    
    def test_data_shape(self, sample_data):
        """Test that data has correct shape."""
        assert sample_data.shape[0] == 200
        assert 'OUTCOME' in sample_data.columns
    
    def test_excluded_features_present(self, sample_data):
        """Test that excluded features are present in sample data."""
        excluded = ['ALFSG_index', 'MELD_UNOS', 'MELD3.0', 'Ascites']
        for feat in excluded:
            assert feat in sample_data.columns


class TestModelEvaluation:
    """Tests for model evaluation module."""
    
    def test_calculate_metrics(self):
        """Test metric calculation."""
        from src.model_evaluation import calculate_metrics
        
        y_true = np.array([0, 1, 1, 0, 1, 0, 1, 1])
        y_pred = np.array([0, 1, 1, 0, 0, 0, 1, 1])
        y_proba = np.array([0.2, 0.8, 0.9, 0.3, 0.4, 0.1, 0.7, 0.85])
        
        metrics = calculate_metrics(y_true, y_pred, y_proba)
        
        assert 'accuracy' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1' in metrics
        assert 'auc' in metrics
        
        assert 0 <= metrics['accuracy'] <= 1
        assert 0 <= metrics['auc'] <= 1


class TestStatisticalTesting:
    """Tests for statistical testing module."""
    
    def test_delong_test(self):
        """Test DeLong test calculation."""
        from src.statistical_testing import delong_test
        
        y_true = np.array([0, 1, 1, 0, 1, 0, 1, 1, 0, 0] * 10)
        y_pred1 = np.random.rand(100)
        y_pred2 = np.random.rand(100)
        
        z_stat, p_value = delong_test(y_true, y_pred1, y_pred2)
        
        # Should return valid values
        assert not np.isnan(p_value) or len(np.unique(y_true)) < 2
        if not np.isnan(p_value):
            assert 0 <= p_value <= 1


class TestPrediction:
    """Tests for prediction module."""
    
    def test_risk_stratification(self):
        """Test risk stratification function."""
        from src.prediction import risk_stratification
        
        y_proba = np.array([0.1, 0.35, 0.6, 0.8, 0.25, 0.55])
        
        risk_cats = risk_stratification(y_proba)
        
        assert len(risk_cats) == len(y_proba)
        assert risk_cats[0] == 'Low Risk'
        assert risk_cats[3] == 'High Risk'


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
