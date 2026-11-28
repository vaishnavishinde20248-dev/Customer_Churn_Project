
from pathlib import Path
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# 1. Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_DIR / "customer_churn_dataset.csv"
DATA_DIR = PROJECT_DIR / "data"
MODEL_DIR = PROJECT_DIR / "models"
OUTPUT_DIR = PROJECT_DIR / "outputs"

DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# 2. Load dataset
df = pd.read_csv(DATA_PATH)
df.columns = df.columns.str.strip()

print("\nDataset loaded successfully!")
print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())

# 3. Validate required columns
required_columns = [
    "Tenure",
    "MonthlyCharges",
    "Contract",
    "InternetService",
    "TechSupport",
    "Churn"
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(f"Missing columns: {missing}")

# 4. Clean data
df = df[required_columns].copy()

df["Tenure"] = pd.to_numeric(
    df["Tenure"], errors="coerce"
)

df["MonthlyCharges"] = pd.to_numeric(
    df["MonthlyCharges"], errors="coerce"
)

df["Churn"] = (
    df["Churn"].astype(str).str.strip().str.title()
)

df = df[df["Churn"].isin(["Yes", "No"])].copy()

df["Churn"] = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

df.to_csv(
    DATA_DIR / "cleaned_customer_data.csv",
    index=False
)

# 5. Separate features and target
X = df.drop(columns=["Churn"])
y = df["Churn"].astype(int)

if y.nunique() != 2 or y.value_counts().min() < 2:
    raise ValueError(
        "Dataset must contain enough Yes and No churn examples."
    )

# 6. Column types
numeric_features = ["Tenure", "MonthlyCharges"]

categorical_features = [
    "Contract",
    "InternetService",
    "TechSupport"
]

# 7. Preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# 8. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 9. Machine Learning algorithms
algorithms = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=6,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42
    )
}

results = []
trained_models = {}

# 10. Train and evaluate
for name, algorithm in algorithms.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", algorithm)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    metrics = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, zero_division=0
        )
    }

    results.append(metrics)
    trained_models[name] = pipeline

    print(f"\n--- {name} ---")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

# 11. Compare models
results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_DIR / "model_comparison.csv",
    index=False
)

print("\nMODEL COMPARISON")
print(results_df.round(3).to_string(index=False))

# 12. Select best model by F1 score
best_name = results_df.sort_values(
    "F1 Score",
    ascending=False
).iloc[0]["Model"]

best_model = trained_models[best_name]

# 13. Save best model
joblib.dump(
    best_model,
    MODEL_DIR / "churn_model.pkl"
)

# 14. Save test predictions
probabilities = best_model.predict_proba(X_test)[:, 1]
predictions = best_model.predict(X_test)

prediction_results = pd.DataFrame({
    "Actual_Churn": y_test.to_numpy(),
    "Predicted_Churn": predictions,
    "Churn_Risk_Percent": (probabilities * 100).round(2)
})

prediction_results.to_csv(
    OUTPUT_DIR / "predictions.csv",
    index=False
)

# 15. Confusion matrix
cm = confusion_matrix(y_test, predictions, labels=[0, 1])

plt.figure(figsize=(6, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Churn", "Churn"],
    yticklabels=["No Churn", "Churn"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title(f"Confusion Matrix - {best_name}")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "confusion_matrix.png",
    dpi=150
)

plt.close()

print("\nBest model:", best_name)
print("Saved model:", MODEL_DIR / "churn_model.pkl")
print("Saved comparison:", OUTPUT_DIR / "model_comparison.csv")
print("Saved predictions:", OUTPUT_DIR / "predictions.csv")
print("Saved confusion matrix:", OUTPUT_DIR / "confusion_matrix.png")
print("\nModel training completed successfully!")