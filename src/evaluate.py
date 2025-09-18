# src/evaluate.py
import os
import time
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from preprocess import (
    load_and_clean,
    split_features_labels,
    encode_labels,
    select_important_features
)

# Paths
VAL_PATH = "data/validation/validation.csv"
TEST_PATH = "data/test/test.csv"
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "decision_tree_model.pkl")

def evaluate(dataset_path, name, clf, le):
    print(f"\n📥 Loading {name} data...")
    df = load_and_clean(dataset_path, chunksize=50000)
    X, y_raw = split_features_labels(df)

    # ✅ Select only important features
    X = select_important_features(X)

    # Encode labels
    y, _ = encode_labels(y_raw, le)

    preds = clf.predict(X)
    print(f"📊 {name} Results:")
    print("   Accuracy :", accuracy_score(y, preds))
    print("   Precision:", precision_score(y, preds, average='weighted'))
    print("   Recall   :", recall_score(y, preds, average='weighted'))
    print("   F1 Score :", f1_score(y, preds, average='weighted'))

    # ✅ Inference Time (on 1 sample)
    sample = X.iloc[[0]]  # ek hi row (DataFrame form me)
    start_time = time.time()
    _ = clf.predict(sample)
    inference_time = (time.time() - start_time) * 1000  # ms
    print(f"   Inference Time (1 sample): {inference_time:.4f} ms")

    # ✅ Memory Usage (model size)
    model_size = os.path.getsize(MODEL_PATH) / 1024 / 1024  # MB
    print(f"   Model Size: {model_size:.2f} MB")

def main():
    print("🔄 Loading model and encoder...")
    clf = joblib.load(MODEL_PATH)
    le = joblib.load(os.path.join(MODEL_DIR, "label_encoder.pkl"))

    evaluate(VAL_PATH, "Validation", clf, le)
    evaluate(TEST_PATH, "Test", clf, le)

if __name__ == "__main__":
    main()
