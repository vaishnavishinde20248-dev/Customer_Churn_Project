import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Step 1: Create folders
os.makedirs("graphs", exist_ok=True)

# Step 2: Create sample dataset
np.random.seed(42)
n = 600

df = pd.DataFrame({
    "Tenure": np.random.randint(1, 73, n),
    "MonthlyCharges": np.random.randint(300, 1501, n),
    "Contract": np.random.choice(
        ["Month-to-month", "One year", "Two year"], n
    ),
    "InternetService": np.random.choice(
        ["DSL", "Fiber optic", "No"], n
    ),
    "TechSupport": np.random.choice(["Yes", "No"], n)
})

# Generate sample churn labels
risk = (
    0.8
    + (df["Contract"] == "Month-to-month") * 1.2
    + (df["TechSupport"] == "No") * 0.5
    - df["Tenure"] / 40
)

probability = 1 / (1 + np.exp(-risk))
df["Churn"] = np.where(
    np.random.random(n) < probability, "Yes", "No"
)

# Save dataset
df.to_csv("customer_churn_dataset.csv", index=False)

print("Dataset created successfully!")
print("\nFirst 5 rows:")
print(df.head())
print("\nDataset shape:", df.shape)
print("\nChurn counts:")
print(df["Churn"].value_counts())

# Graph 1: Churn distribution
sns.countplot(data=df, x="Churn")
plt.title("Customer Churn Distribution")
plt.savefig("graphs/1_churn_distribution.png")
plt.close()

# Graph 2: Contract vs Churn
sns.countplot(data=df, x="Contract", hue="Churn")
plt.title("Contract vs Churn")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("graphs/2_contract_churn.png")
plt.close()

# Graph 3: Monthly charges vs Churn
sns.boxplot(data=df, x="Churn", y="MonthlyCharges")
plt.title("Monthly Charges vs Churn")
plt.savefig("graphs/3_monthly_charges.png")
plt.close()

# Graph 4: Tenure vs Churn
sns.boxplot(data=df, x="Churn", y="Tenure")
plt.title("Tenure vs Churn")
plt.savefig("graphs/4_tenure_churn.png")
plt.close()

# Prepare machine learning data
X = df.drop("Churn", axis=1)
y = df["Churn"].map({"No": 0, "Yes": 1})

# Convert categorical columns into numeric columns
X = pd.get_dummies(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train Random Forest model
model = RandomForestClassifier(
    n_estimators=100, random_state=42
)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate model
print("\nModel Accuracy:",
      round(accuracy_score(y_test, y_pred) * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test, y_pred,
    target_names=["No Churn", "Churn"],
    zero_division=0
))

# Graph 5: Confusion matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("graphs/5_confusion_matrix.png")
plt.close()

# Predict a new customer
new_customer = pd.DataFrame([{
    "Tenure": 3,
    "MonthlyCharges": 1200,
    "Contract": "Month-to-month",
    "InternetService": "Fiber optic",
    "TechSupport": "No"
}])

new_customer = pd.get_dummies(new_customer)
new_customer = new_customer.reindex(
    columns=X.columns, fill_value=0
)

prediction = model.predict(new_customer)[0]
churn_probability = model.predict_proba(new_customer)[0][1]

print("\nNew Customer Prediction:",
      "Churn" if prediction == 1 else "No Churn")
print("Churn Probability:",
      round(churn_probability * 100, 2), "%")

print("\n5 graphs saved in the graphs folder.")
print("PROJECT COMPLETED SUCCESSFULLY!")