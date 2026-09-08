from pathlib import Path

import joblib
import pandas as pd
from sklearn.datasets import load_breast_cancer


MODEL_PATH = Path("models/predictive_model.joblib")


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model not found. Run `python src/train.py` first."
        )

    model = joblib.load(MODEL_PATH)

    dataset = load_breast_cancer(as_frame=True)

    sample = dataset.data.iloc[[0]]

    prediction = model.predict(sample)[0]
    probability = model.predict_proba(sample)[0]

    label = dataset.target_names[prediction]

    print("Sample prediction")
    print("-----------------")
    print(f"Predicted class: {label}")
    print(f"Class 0 probability: {probability[0]:.4f}")
    print(f"Class 1 probability: {probability[1]:.4f}")


if __name__ == "__main__":
    main()
