# Fraud Detection ML Project

This project is a beginner-friendly machine learning project for detecting suspicious online transactions.

## Project Goal

The goal is to classify transactions as either:

- `0` = Normal Transaction
- `1` = Fraud Transaction

## Features

The dataset includes the following transaction-related features:

- transaction_amount
- account_age_days
- transactions_today
- failed_login_attempts
- distance_from_home_km
- is_foreign_transaction

## Models Used

This project compares multiple machine learning models:

- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine

## Techniques Used

- Train/Test Split
- Standard Scaling
- Pipeline
- GridSearchCV
- Accuracy Score
- Confusion Matrix
- Classification Report
- Prediction Probability

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt