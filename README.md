# ALF-ML-Prediction

## Acute Liver Failure Outcome Prediction using Machine Learning

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A comprehensive machine learning pipeline for predicting outcomes in Acute Liver Failure (ALF) patients, with statistical model selection and comparison against traditional clinical scores (ALFSG Index, MELD-UNOS, MELD 3.0).

## 🎯 Key Features

- **Multiple ML Models**: Logistic Regression, SVM, Random Forest, Gradient Boosting, AdaBoost, XGBoost
- **Hyperparameter Tuning**: GridSearchCV and RandomizedSearchCV for optimal model parameters
- **Statistical Model Selection**: Bootstrap-based statistical testing with balanced composite scoring
- **SHAP Analysis**: Feature importance interpretation using SHAP values
- **Calibration Analysis**: Model probability calibration assessment
- **Clinical Score Comparison**: DeLong test for comparing ML models vs traditional scores
- **Automated Prediction**: New dataset prediction with automatic preprocessing

## 📁 Project Structure

```
alf-ml-prediction/
├── README.md
├── requirements.txt
├── setup.py
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py      # Data loading and preprocessing
│   ├── model_training.py          # Model definition and training
│   ├── model_evaluation.py        # Performance evaluation and metrics
│   ├── statistical_testing.py     # Bootstrap and DeLong tests
│   ├── visualization.py           # Plotting functions
│   ├── shap_analysis.py           # SHAP value analysis
│   └── prediction.py              # New data prediction
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_model_training.ipynb
│   ├── 03_model_evaluation.ipynb
│   └── full_pipeline.ipynb        # Complete analysis notebook
├── data/
│   ├── .gitkeep
│   └── README.md                  # Data format description
├── models/
│   └── .gitkeep                   # Saved trained models
├── outputs/
│   └── .gitkeep                   # CSV outputs and figures
└── tests/
    ├── __init__.py
    └── test_preprocessing.py
```

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/alf-ml-prediction.git
cd alf-ml-prediction

# Create virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Basic Usage

#### 1. Using Python Scripts

```python
from src.data_preprocessing import preprocess_data
from src.model_training import train_all_models
from src.model_evaluation import evaluate_models

# Load and preprocess data
X_train, X_val, y_train, y_val = preprocess_data(
    derivation_path='data/derivation.csv',
    validation_path='data/validation.csv',
    excluded_features=['ALFSG_index', 'MELD_UNOS', 'MELD3.0', 'Ascites']
)

# Train models with hyperparameter tuning
results, trained_models = train_all_models(X_train, y_train)

# Evaluate on validation set
performance = evaluate_models(trained_models, X_val, y_val)
```

#### 2. Using Google Colab Notebook

Upload `notebooks/full_pipeline.ipynb` to Google Colab and run all cells.

### Data Format

Your CSV files should contain:
- **OUTCOME**: Binary target variable (0/1)
- **Features**: Numerical clinical variables

Example:
```csv
OUTCOME,Age,INR,Bilirubin,Creatinine,Albumin,...
1,45,2.3,15.2,1.8,2.9,...
0,52,1.5,8.4,1.1,3.5,...
```

## 📊 Excluded Features

The following features are automatically excluded from the analysis:
- `ALFSG_index`: ALFSG Index score
- `MELD_UNOS`: MELD-UNOS score
- `MELD3.0`: MELD 3.0 score
- `Ascites`: Ascites status

These clinical scores are used for comparison against ML models, not as input features.

## 🔬 Statistical Methods

### Model Selection
- **Balanced Composite Score**: AUC (40%) + Precision (30%) + Recall (30%)
- **Bootstrap Testing**: 1000 iterations for confidence intervals
- **Clinical Threshold Validation**: Minimum AUC ≥ 0.65, Precision ≥ 0.60, Recall ≥ 0.55

### Comparison with Clinical Scores
- **DeLong Test**: For comparing two ROC curves
- **P-value Calculation**: Statistical significance assessment

## 📈 Output Files

The pipeline generates:
1. `ML_Predictions_Derivation_[timestamp].csv` - Derivation set predictions
2. `ML_Predictions_Validation_[timestamp].csv` - Validation set predictions
3. `ML_Predictions_Combined_[timestamp].csv` - Combined predictions
4. `ML_Model_Performance_Summary_[timestamp].csv` - Performance metrics
5. `ML_Analysis_Metadata_[timestamp].csv` - Analysis metadata

## 🏥 Clinical Interpretation

| Predicted Probability | Risk Level | Recommendation |
|----------------------|------------|----------------|
| > 0.5 | High Risk | Intensive monitoring |
| 0.3 - 0.5 | Moderate Risk | Close observation |
| < 0.3 | Low Risk | Standard care |

## 📖 Citation

If you use this code in your research, please cite:

```bibtex
@software{alf_ml_prediction,
  title = {ALF-ML-Prediction: Machine Learning for Acute Liver Failure Outcome Prediction},
  year = {2025},
  url = {https://github.com/yourusername/alf-ml-prediction}
}
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📧 Contact

For questions or issues, please open an issue on GitHub or contact the authors.

---
**Note**: This tool is for research purposes only and should not be used as the sole basis for clinical decision-making.
