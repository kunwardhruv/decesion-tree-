📂 data/ → train, test, validation splits

📂 models/ → trained Decision Tree model, feature names, label encoder

📂 outputs/ → correlation heatmap, feature importance, baseline report

📂 src/ → scripts for preprocessing, feature selection, evaluation, report generation


Dataset

Dataset Used: CICIOT-23 (Intrusion Detection dataset for IoT)

Source: https://www.unb.ca/cic/datasets/iot23.html

The dataset was split into train, test, and validation sets for model development.


Dataset was split into:

train/ → Training data

test/ → Testing data

validation/ → Validation data


Project Workflow

Data Preprocessing (preprocess.py)

Handle missing values

Encode categorical features (label_encoder.pkl)

Normalize numerical data

Feature Selection (feature_selection.py)

Feature importance analysis

Generated correlation heatmap & feature importance plots

Model Training

Trained Decision Tree Classifier (decision_tree_model.pkl)

Stored model and feature mappings (feature_names.pkl)

Evaluation (evaluate.py)

Evaluated model on validation/test data

Generated accuracy, precision, recall, F1-score

Saved evaluation report (report_baseline.csv)

Reporting (report.py)

Produced detailed metrics

Generated plots & CSV reports




├── data/
│   ├── train/train.csv
│   ├── test/test.csv
│   └── validation/validation.csv
│
├── models/
│   ├── decision_tree_model.pkl
│   ├── feature_names.pkl
│   └── label_encoder.pkl
│
├── outputs/
│   ├── correlation_heatmap.png
│   ├── feature_importance.png
│   └── report_baseline.csv
│
├── src/
│   ├── preprocess.py
│   ├── feature_selection.py
│   ├── evaluate.py
│   └── report.py



📈 Results

✅ Decision Tree achieved high accuracy on validation data

✅ Generated feature importance plots for explainability

✅ Useful baseline for further ML/DL models.


🛠️ Requirements

Create a virtual environment and install dependencies:

pip install -r requirements.txt


Preprocess the dataset

python src/preprocess.


Feature Selection & Visualization

python src/feature_selection.py

Train & Save Model

python src/evaluate.py


Generate Reports

python src/report.py


📌 Future Work

Extend models to Random Forest, XGBoost, Deep Learning

Implement real-time intrusion detection system (IDS)

Deploy with Flask/Django for IoT network monitoring
