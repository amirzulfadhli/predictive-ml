# Predictive-ML

A small machine-learning project for learning how predictive classification systems are built, evaluated, saved, and reused.

Predictive-ML focuses on building the complete pipeline rather than only training a model inside a notebook.

## Current Status

**Baseline classification pipeline implemented / learning project.**

The initial version uses Scikit-learn's Breast Cancer Wisconsin dataset and Logistic Regression.

The project is intended for machine-learning education and experimentation. It is not intended for medical diagnosis or clinical use.

## What It Does

The current pipeline:

* Loads a real classification dataset
* Separates features and target labels
* Creates reproducible training and test sets
* Preserves class distribution through stratified splitting
* Standardizes numerical features
* Trains a Logistic Regression classifier
* Generates class predictions and probabilities
* Calculates multiple evaluation metrics
* Saves the trained pipeline for later inference
* Reloads the saved model for prediction

## Technology

* Python
* NumPy
* Pandas
* Scikit-learn
* Joblib

## Repository Structure

```text
predictive-ml/
├── README.md
├── requirements.txt
├── data/
│   └── README.md
├── src/
│   ├── train.py
│   └── predict.py
├── models/
│   └── .gitkeep
└── docs/
    └── methodology.md
```

## Machine-Learning Pipeline

```text
Dataset
   ↓
Train/Test Split
   ↓
StandardScaler
   ↓
Logistic Regression
   ↓
Prediction Probabilities
   ↓
Evaluation
   ↓
Saved Model
```

## Setup

Clone the repository and create a Python environment.

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Train the Model

Run:

```bash
python src/train.py
```

The script trains the model, evaluates it on the held-out test data, and saves the resulting pipeline to:

```text
models/predictive_model.joblib
```

## Run a Prediction

After training:

```bash
python src/predict.py
```

The prediction script reloads the persisted pipeline and performs inference on a sample from the dataset.

## Evaluation

The baseline currently reports:

* Accuracy
* Precision
* Recall
* F1-score
* Confusion matrix
* ROC-AUC

The goal is to evaluate models using several metrics instead of relying only on accuracy.

## Why a Pipeline?

Feature scaling and the classifier are stored in one Scikit-learn `Pipeline`.

This ensures that the same preprocessing used during training is automatically applied when making predictions.

It also reduces the risk of accidentally fitting preprocessing steps on test data.

## What I Am Learning

This project is being developed to understand:

* Supervised machine learning
* Classification
* Feature preprocessing
* Train/test splitting
* Data leakage
* Model evaluation
* Probability-based predictions
* Model persistence
* Reproducible ML workflows

## Roadmap

The project will gradually expand through increasingly advanced experiments:

1. Logistic Regression baseline
2. Random Forest comparison
3. Cross-validation
4. Hyperparameter tuning
5. Visualization of ROC and precision-recall curves
6. Feature analysis
7. Custom dataset support
8. Automated tests
9. Prediction CLI
10. Optional inference API

The intention is to understand each stage before adding additional complexity.

## Documentation

See [`docs/methodology.md`](docs/methodology.md) for details about the current experiment design.
