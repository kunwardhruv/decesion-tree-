# src/report.py
import os
import joblib
import pandas as pd
import time
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from preprocess import load_and_clean, split_features_labels, encode_labels

# Paths
VAL_PATH = "data/validation/validation.csv"
TEST_PATH = "data/test/test.csv"
MODEL_DIR = "models"
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def evaluate_and_collect(dataset_path, name, clf, le, feature_names):
    df = load_and_clean(dataset_path, chunksize=50000)
    X, y_raw = split_features_labels(df)
    y, _ = encode_labels(y_raw, le)

    # ensure same features order
    X = X[feature_names]

    # inference time (single sample)
    start = time.time()
    _ = clf.predict(X.iloc[[0]])  
    end = time.time()
    inference_time = (end - start) * 1000  # ms

    preds = clf.predict(X)

    results = {
        "Model": "DecisionTree",
        "Dataset": name,
        "Accuracy": accuracy_score(y, preds),
        "Precision": precision_score(y, preds, average="weighted"),
        "Recall": recall_score(y, preds, average="weighted"),
        "F1 Score": f1_score(y, preds, average="weighted"),
        "Inference Time (ms)": inference_time,
        "Model Size (MB)": os.path.getsize(os.path.join(MODEL_DIR, "decision_tree_model.pkl")) / (1024 * 1024)
    }
    return results

def main():
    print("📄 Generating baseline report...")

    clf = joblib.load(os.path.join(MODEL_DIR, "decision_tree_model.pkl"))
    le = joblib.load(os.path.join(MODEL_DIR, "label_encoder.pkl"))
    feature_names = joblib.load(os.path.join(MODEL_DIR, "feature_names.pkl"))

    results = []
    results.append(evaluate_and_collect(VAL_PATH, "Validation", clf, le, feature_names))
    results.append(evaluate_and_collect(TEST_PATH, "Test", clf, le, feature_names))

    df = pd.DataFrame(results)
    output_path = os.path.join(OUTPUT_DIR, "report_baseline.csv")
    df.to_csv(output_path, index=False)
    print(f"✅ Baseline report saved at {output_path}")


if __name__ == "__main__":
    main()
