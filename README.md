# AKI Prediction — Explainable Machine Learning for ICU Acute Kidney Injury

This project compares **ExpertRuleFit** and **Extreme Gradient Boosting (XGBoost)** models for predicting **Acute Kidney Injury (AKI)** in ICU patients using the **AmsterdamUMCdb** dataset at multiple time points (0h, 12h, 24h, 48h).

## Overview
- Full preprocessing pipeline: data cleaning, outlier filtering, imputation.
- Time-windowed dataset construction (0h–48h) for early AKI onset prediction.
- Class imbalance techniques: SMOTE, ADASYN, scale_pos_weight.
- Hyperparameter tuning with **Optuna**.
- Explainability via **SHAP** and expert-derived rules in ExpertRuleFit.

## Tech Stack
Python · scikit-learn · XGBoost · SHAP · Optuna · pandas · NumPy
