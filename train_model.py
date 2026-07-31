"""
Training script for the Student Exam Score prediction model.

Your dataset is already included at:  data/student_score_dataset.csv

Run from the project root:
    python train_model.py

This saves all model artifacts into backend/models/, which the FastAPI
backend loads at startup.
"""

import os
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "student_score_dataset.csv")
MODELS_DIR = os.path.join(BASE_DIR, "backend", "models")
os.makedirs(MODELS_DIR, exist_ok=True)

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Dataset not found at {DATA_PATH}\n"
        f"Put your student_score_dataset.csv file inside the 'data' folder."
    )

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
print("Shape:", df.shape)
print(df.info())

print("\nMissing Values:\n", df.isnull().sum())
print("\nCorrelation with exam_score (numeric cols):")
print(df.corr(numeric_only=True)["exam_score"].sort_values(ascending=False))

X = df.drop(columns=["exam_score"])
y = df["exam_score"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

categorical_features = ["tutoring"]
numeric_features = [
    "study_hours", "attendance", "previous_score",
    "sleep_hours", "part_time_job_hours",
]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("num", StandardScaler(), numeric_features),
    ]
)

linreg_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", LinearRegression()),
])

rf_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42)),
])


def evaluate(pipeline, name):
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    print(f"\n{name}")
    print(f"  RMSE: {rmse:.2f}")
    print(f"  MAE:  {mae:.2f}")
    print(f"  R^2:  {r2:.4f}")

    return {"rmse": rmse, "mae": mae, "r2": r2}


lr_metrics = evaluate(linreg_pipeline, "Linear Regression")
rf_metrics = evaluate(rf_pipeline, "Random Forest")

# ---------------------------------------------------------------------------
# Save artifacts into backend/models/  <-- FastAPI reads from here
# ---------------------------------------------------------------------------
joblib.dump(linreg_pipeline, os.path.join(MODELS_DIR, "model_linear_regression.pkl"))
joblib.dump(rf_pipeline, os.path.join(MODELS_DIR, "model_random_forest.pkl"))
print("\nSaved model_linear_regression.pkl")
print("Saved model_random_forest.pkl")

metrics = {
    "Linear Regression": lr_metrics,
    "Random Forest": rf_metrics,
}
joblib.dump(metrics, os.path.join(MODELS_DIR, "model_metrics.pkl"))
print("Saved model_metrics.pkl")

schema_info = {
    "categorical_features": categorical_features,
    "numeric_features": numeric_features,
    "categories": {col: sorted(df[col].unique().tolist()) for col in categorical_features},
    "numeric_ranges": {col: [float(df[col].min()), float(df[col].max())] for col in numeric_features},
}
joblib.dump(schema_info, os.path.join(MODELS_DIR, "schema_info.pkl"))
print("Saved schema_info.pkl (feature names/ranges, used by the API + UI)")

feature_names = (
    list(rf_pipeline.named_steps["preprocessor"].transformers_[0][1].get_feature_names_out(categorical_features))
    + numeric_features
)
importances = rf_pipeline.named_steps["model"].feature_importances_
importance_df = pd.DataFrame({"feature": feature_names, "importance": importances})
importance_df = importance_df.sort_values("importance", ascending=False)
joblib.dump(importance_df, os.path.join(MODELS_DIR, "feature_importance.pkl"))
print("\nRandom Forest feature importances:")
print(importance_df.to_string(index=False))

print("\nAll artifacts saved to:", MODELS_DIR)
print("Now you can start the backend:  cd backend && uvicorn main:app --reload")
