import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from preprocess import load_and_clean, split_features_labels, encode_labels

TRAIN_PATH = "data/train/train.csv"
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)   # <-- yeh line add kar

def main():
    print("🔍 Loading training data...")
    df = load_and_clean(TRAIN_PATH, chunksize=50000)
    X, y_raw = split_features_labels(df)
    y, le = encode_labels(y_raw)

    # 1. Correlation Heatmap
    print("📊 Generating correlation heatmap...")
    corr = X.corr()
    plt.figure(figsize=(12, 8))
    sns.heatmap(corr, cmap="coolwarm", annot=False)
    plt.title("Feature Correlation Heatmap")
    plt.savefig(os.path.join(OUTPUT_DIR, "correlation_heatmap.png"))
    plt.close()
    print("✅ Heatmap saved at outputs/correlation_heatmap.png")

    # 2. Feature Importance with RandomForest
    print("🌲 Training RandomForest for feature importance...")
    rf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
    rf.fit(X, y)

    feature_importances = pd.Series(rf.feature_importances_, index=X.columns)
    feature_importances = feature_importances.sort_values(ascending=False)

    print("📌 Top 10 Important Features:")
    print(feature_importances.head(10))

    # Save feature importance plot
    plt.figure(figsize=(10, 6))
    feature_importances.head(20).plot(kind="bar")
    plt.title("Top 20 Feature Importances (RandomForest)")
    plt.ylabel("Importance")
    plt.savefig(os.path.join(OUTPUT_DIR, "feature_importance.png"))
    plt.close()
    print("✅ Feature importance plot saved at outputs/feature_importance.png")


if __name__ == "__main__":
    main()

