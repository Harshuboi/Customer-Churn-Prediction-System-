# Customer Churn Prediction System

A Python-based machine learning project that predicts which customers are likely to leave a business. The system uses customer data to train and evaluate classification models, helping businesses identify potential churn and support data-driven customer retention strategies.

## Features

- Data preprocessing and missing-value handling
- One-hot encoding for categorical features
- Train-test split for model evaluation
- Logistic Regression and Random Forest model training
- Optional XGBoost evaluation when `xgboost` is installed
- Model comparison and selection based on evaluation performance
- Saving the best-performing model and evaluation metrics in the `artifacts/` directory
- Synthetic sample data generation for demonstration when no dataset is provided

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost (optional)

## Installation and Usage

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the training pipeline with your dataset:

```bash
python train.py --data data/churn.csv --target Churn
```

If no CSV dataset is supplied, the script generates a clearly labeled synthetic dataset for demonstration purposes.

## Workflow

1. Load the customer dataset.
2. Handle missing values and preprocess the data.
3. Encode categorical variables using one-hot encoding.
4. Split the dataset into training and testing sets.
5. Train and evaluate Logistic Regression and Random Forest models.
6. Evaluate XGBoost if it
