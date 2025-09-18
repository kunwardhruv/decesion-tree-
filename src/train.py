# src/train.py
import os
import joblib
from sklearn.tree import DecisionTreeClassifier
from preprocess import (
    load_and_clean,
    split_features_labels,
    encode_labels,
    select_important_features   # ✅ feature selection import
)

# Paths
TRAIN_PATH = "data/train/train.csv"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

def main():
    print("🚀 Loading and preprocessing training data...")
    train_df = load_and_clean(TRAIN_PATH, chunksize=50000)
    X_train, y_train_raw = split_features_labels(train_df)

    # ✅ Select only important features
    X_train = select_important_features(X_train)

    # Encode labels
    y_train, le = encode_labels(y_train_raw)  # fit encoder on train set

    # Train model
    print("🛠 Training DecisionTreeClassifier...")
    clf = DecisionTreeClassifier(random_state=42)
    clf.fit(X_train, y_train)
    
    # Save feature names also
    feature_path = os.path.join(MODEL_DIR, "feature_names.pkl")
    joblib.dump(list(X_train.columns), feature_path)
    print(f"📂 Feature names saved at {feature_path}")


    # Save model + label encoder
    joblib.dump(clf, os.path.join(MODEL_DIR, "decision_tree_model.pkl"))
    joblib.dump(le, os.path.join(MODEL_DIR, "label_encoder.pkl"))
    print("💾 Model and encoder saved in 'models/'")

if __name__ == "__main__":
    main()

