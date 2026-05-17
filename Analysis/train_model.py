import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

print("Starting model training process...")

# --- 1. Load Data ---
DATA_PATH = os.path.join("analysis", "outputs", "rockfall_features.csv")
MODEL_PATH = os.path.join("analysis", "outputs", "rockfall_model.joblib")

try:
    df = pd.read_csv(DATA_PATH)
    print(f"Successfully loaded data from {DATA_PATH}. Shape: {df.shape}")
except FileNotFoundError:
    print(f"ERROR: Data file not found at {DATA_PATH}")
    print("Please run the 'rockfall_data_eda.py' script first to generate the features.")
    raise SystemExit(1)

# --- 2. Label the Data (Crucial Step) ---
# Placeholder labeling rule
conditions = (df['mean_slope'] > 30) | (df['elevation_range'] > 15)
df['risk_label'] = np.where(conditions, 1, 0)

n_high = int(df['risk_label'].sum())
n_total = len(df)
print(f"Generated labels. High-risk cells found: {n_high} / {n_total}")

# If no positive labels exist, warn and create a tiny synthetic positive set (only for development)
if n_high == 0:
    print("⚠️ No high-risk labels found with the rule. Creating a small synthetic set for training (development only).")
    # mark top N slope cells as positive (temporary)
    topk = max(1, int(0.02 * n_total))
    idx_top = df['mean_slope'].nlargest(topk).index
    df.loc[idx_top, 'risk_label'] = 1
    n_high = int(df['risk_label'].sum())
    print(f"Updated high-risk cells: {n_high} / {n_total}")

# --- 3. Prepare Data for Training ---
features = ['mean_elevation', 'mean_slope', 'point_density', 'elevation_range']
target = 'risk_label'

X = df[features].fillna(0.0)  # simple imputation
y = df[target]

# Handle stratify when not possible
stratify_arg = y if len(np.unique(y)) > 1 and min(np.bincount(y)) > 0 else None

if stratify_arg is None:
    print("⚠️ Stratified split not possible (single class). Using random split without stratify.")
else:
    print("Using stratified train/test split.")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=stratify_arg
)

print(f"Data split into training and testing sets.")
print(f"Training set size: {len(X_train)}")
print(f"Testing set size: {len(X_test)}")

# --- 4. Train a Random Forest Model ---
print("\nTraining Random Forest Classifier...")
model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced' if len(np.unique(y_train)) > 1 else None)
model.fit(X_train, y_train)
print("Model training complete.")

# --- 5. Evaluate the Model ---
print("\nEvaluating model performance...")
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# --- 6. Save the Trained Model ---
print(f"\nSaving trained model to {MODEL_PATH}...")
joblib.dump(model, MODEL_PATH)
print("✅ Model saved successfully.")
