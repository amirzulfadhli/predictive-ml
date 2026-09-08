# Predictive-ML Methodology

## Objective

Predictive-ML is a learning-focused machine-learning project for understanding how a complete classification pipeline works.

The first implementation uses binary classification to demonstrate the path from raw numerical features to a trained predictive model.

## Dataset

The project initially uses the Breast Cancer Wisconsin Diagnostic dataset distributed with Scikit-learn.

It contains numerical measurements derived from digitized images of breast-mass samples.

The dataset is used here for machine-learning education and model-evaluation practice.

This project is **not a medical diagnostic system** and should not be used for clinical decision-making.

## Pipeline

The first pipeline follows:

```text
Dataset
   ↓
Feature matrix and labels
   ↓
Train/test split
   ↓
Feature scaling
   ↓
Logistic Regression
   ↓
Predictions
   ↓
Evaluation
```

## Train/Test Split

The dataset is divided into:

* 80% training data
* 20% test data

A fixed random seed is used so experiments can be reproduced.

Stratification is enabled to preserve the approximate class distribution between training and test sets.

## Feature Scaling

`StandardScaler` is applied before Logistic Regression.

Scaling is placed inside a Scikit-learn `Pipeline`, ensuring that preprocessing is fitted only on the training data.

This helps prevent data leakage.

## Baseline Model

The initial model is Logistic Regression.

It was selected because it provides a relatively interpretable baseline for binary classification and exposes class probabilities.

More complex models should only be added after the baseline is understood and evaluated.

## Evaluation

The first implementation reports:

* Accuracy
* Precision
* Recall
* F1-score
* Confusion matrix
* ROC-AUC

Multiple metrics are used because accuracy alone may hide important classification errors.

## Model Persistence

After training, the complete preprocessing and classification pipeline is saved using `joblib`.

This makes it possible to reuse the exact trained pipeline during inference.

## Future Experiments

Possible future extensions include:

* Random Forest comparison
* Cross-validation
* Hyperparameter tuning
* Feature-importance analysis
* ROC and precision-recall visualizations
* Custom CSV datasets
* Command-line prediction input
* FastAPI inference endpoint
* Experiment tracking
* Automated tests
