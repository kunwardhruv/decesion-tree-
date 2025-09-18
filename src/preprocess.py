# src/preprocess.py
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# ------------------------------
# ✅ STEP 1: Important Features
# ------------------------------
IMPORTANT_FEATURES = [
    "IAT", "Tot size", "syn_count", "Protocol Type",
    "Magnitue", "Min", "AVG", "psh_flag_number",
    "Tot sum", "fin_flag_number"
]

def select_important_features(X):
    """
    Select only the most important features based on feature importance analysis.
    """
    # Only keep the features that exist in the dataset
    available_features = [f for f in IMPORTANT_FEATURES if f in X.columns]
    return X[available_features]

# ------------------------------
# Existing Functions
# ------------------------------

def load_and_clean(csv_path, chunksize=None, use_float32=True):
    """
    Load CSV in a memory-efficient way.
    Handles missing values and duplicates.
    Converts float64 → float32 if required.
    """
    if chunksize:
        chunks = []
        for chunk in pd.read_csv(csv_path, chunksize=chunksize):
            # clean each chunk
            chunk = chunk.dropna().drop_duplicates()

            if use_float32:
                num_cols = chunk.select_dtypes(include="float64").columns
                chunk[num_cols] = chunk[num_cols].astype("float32")

            chunks.append(chunk)

        df = pd.concat(chunks, ignore_index=True)

    else:
        df = pd.read_csv(csv_path).dropna().drop_duplicates()

        if use_float32:
            num_cols = df.select_dtypes(include="float64").columns
            df[num_cols] = df[num_cols].astype("float32")

    return df


def split_features_labels(df, label_col="label"):
    """
    Separate features (X) and labels (y).
    Assumes dataset has a 'label' column.
    """
    X = df.drop(label_col, axis=1)
    y = df[label_col]
    return X, y


def encode_labels(y, label_encoder=None):
    """
    Encode labels using sklearn LabelEncoder.
    - If label_encoder is None, fit a new one (train set).
    - If label_encoder is provided, transform with the same encoder (val/test).
    """
    if label_encoder is None:
        le = LabelEncoder()
        y_encoded = le.fit_transform(y)
        return y_encoded, le
    else:
        y_encoded = label_encoder.transform(y)
        return y_encoded, label_encoder
