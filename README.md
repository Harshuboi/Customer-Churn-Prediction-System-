# Customer Churn Prediction System

Python machine-learning workflow for identifying customers likely to leave a business.

## Run
```bash
pip install -r requirements.txt
python train.py --data data/churn.csv --target Churn
```
If no CSV is supplied, the script creates a clearly labeled synthetic sample dataset for demonstration. For real work, replace it with a properly licensed customer dataset and adjust `--target` / feature names.

The pipeline performs missing-value handling, one-hot encoding, train/test split, Logistic Regression and Random Forest evaluation, and XGBoost evaluation when `xgboost` is installed. It saves the best model and metrics under `artifacts/`.

**Note:** Synthetic/demo data does not establish real business performance.
