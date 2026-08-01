
# 🧠 Predictive-ML — Probability & Analytics Engine

## 📝 Intro
Predictive-ML is a standardized machine learning data pipeline designed for classification and probabilistic analysis. It automates dataset ingestion, feature engineering, and statistical evaluations, giving developers a structured playground for building and testing predictive models.

## 🛠 Technologies I Used
- **Language:** Python 3.x
- **Core ML & Data Libraries:** NumPy, Pandas, Scikit-Learn
- **Visualization:** Matplotlib, Seaborn

## ✨ Features
- **Standardized Pipeline:** Pre-built modular structure for dataset loading, cleaning, model training, and evaluation.
- **Automated Feature Engineering:** Automated handling of missing values, categorical encoding, and feature scaling.
- **Precision Tracking:** Comprehensive output metrics including precision, recall, confusion matrices, and ROC curves.

## 🔄 The Process
1. **Data Ingestion:** Developed flexible Pandas loaders capable of taking raw CSVs and handling missing data safely.
2. **Preprocessing Pipeline:** Designed reusable transformers for feature normalization and encoding using Scikit-Learn tools.
3. **Model Selection:** Implemented multiple baseline algorithms (Logistic Regression, Random Forest) to compare performance.
4. **Evaluation Engine:** Formatted automatic metric logging to quickly assess model reliability and probability distributions.

## 💡 What I Learned
- Deepened understanding of data leakage prevention during train-test splitting and feature scaling.
- Learned how to properly interpret ROC-AUC curves and precision-recall trade-offs instead of relying solely on baseline accuracy.
- Gained experience structuring machine learning projects cleanly into production-ready Python modules.

## 🚀 How It Could Be Improved
- **Hyperparameter Tuning:** Integrate automated grid search or Optuna pipelines for hyperparameter optimization.
- **API Endpoint:** Wrap the trained model in a lightweight FastAPI application for real-time inference requests.
- **Model Drift Monitoring:** Implement tracking metrics to monitor performance decay over dynamic incoming datasets.

## ⚙️ Running the Project

### Prerequisites
- Python 3.8+ installed

### Steps
```bash
# Clone the repository
git clone [https://github.com/amirzulfadhli/predictive-ml.git](https://github.com/amirzulfadhli/predictive-ml.git)
cd predictive-ml

# Install dependencies
pip install -r requirements.txt

# Run model training and evaluation
python main.py
