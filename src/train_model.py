
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# 1. Load dataset
df = pd.read_csv("dataset.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# 2. Remove unnecessary and leakage columns
X = df.drop(columns=[
    "UDI",
    "Product ID",
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF"
])

# 3. Encode categorical column
X = pd.get_dummies(X, columns=["Type"], drop_first=True)

# Target variable
y = df["Machine failure"]

# 4. Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# 5. Train Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)

# 6. Make predictions
y_pred = model.predict(X_test)

# 7. Evaluate model
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

print("\nMODEL EVALUATION")
print("--------------------")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 8. Save trained model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/random_forest_v1.pkl")

# 9. Save evaluation results
os.makedirs("reports", exist_ok=True)

results = pd.DataFrame([{
    "Model": "Random Forest",
    "Version": "v1.0",
    "Trees": 100,
    "Max Depth": 10,
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1
}])

results.to_csv("reports/model_results.csv", index=False)

print("\nModel saved successfully!")
print("Results saved successfully!")
