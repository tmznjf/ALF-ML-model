# Data Directory

Place your CSV files here:

## Required Files

1. **derivation.csv** - Derivation/Training dataset
2. **validation.csv** - External validation dataset

## Data Format

Both files should contain:
- **OUTCOME**: Binary target variable (0 = negative, 1 = positive)
- **Clinical features**: Numerical variables (e.g., Age, INR, Bilirubin, etc.)

### Example Format

```csv
OUTCOME,Age,INR,Bilirubin,Creatinine,Albumin,Sodium,Platelets
1,45,2.3,15.2,1.8,2.9,128,85
0,52,1.5,8.4,1.1,3.5,138,156
...
```

## Excluded Features

The following features will be automatically excluded from analysis and used only for comparison:
- ALFSG_index
- MELD_UNOS
- MELD3.0
- Ascites

## Notes

- Ensure column names are consistent between derivation and validation files
- Missing values will be imputed with column means
- All features will be standardized (z-score normalization)
