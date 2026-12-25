# Telco Customer Churn Prediction

End-to-end Machine Learning project for predicting customer churn in a telecom company.

## Problem Statement

Binary classification task: predict whether a customer will churn (leave the company) based on
their account information, services subscribed, and billing details.

- **Target**: `Churn` (Yes / No)
- **Rows**: 7043 customers
- **Features**: 19 (demographics, services, contract, billing)

## Tech Stack

Python, Pandas, NumPy, Scikit-learn, CatBoost, XGBoost, LightGBM,
Optuna, SHAP, MLflow, FastAPI, Docker, SQLite.

## Project Structure

- `src/` — ML pipeline (data loading, features, preprocessing, models)
- `data/` — dataset (`Telco-Customer-Churn.csv`)
- `models/` — trained models (`model.pkl`)
- `scripts/` — training entrypoint (`train.py`)
- `api/` — FastAPI service (`/predict`, `/predictions`, `/feedback`, `/metrics`)
- `tests/` — automated tests

## Installation

```bash
pip install -r requirements.txt