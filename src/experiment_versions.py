
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# Load dataset
df = pd.read_csv("dataset.csv")

# Preprocessing
X = df.drop(columns=[
    "UDI",
    "Product ID",
    "Machine failure",
    "TWF", "HDF", "PWF", "OSF", "RNF"
])

X = pd.get_dummies(X, columns=["Type"], drop_first=True)
y = df["Machine failure"]

# Same train-test split for fair comparison
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Model configurations
versions = [
    {"version": "v1.1", "trees": 150, "depth": 15},
    {"version": "v1.2", "trees": 200, "depth": 20}
]

results = []

os.makedirs("models", exist_ok=True)

for config in versions:

    model = RandomForestClassifier(
        n_estimators=config["trees"],
        max_depth=config["depth"],
        random_state=42,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    # Save each model separately
    filename = f"models/random_forest_{config['version']}.pkl"
    joblib.dump(model, filename)

    results.append({
        "Model": "Random Forest",
        "Version": config["version"],
        "Trees": config["trees"],
        "Max Depth": config["depth"],
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    print("\nVersion:", config["version"])
    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)
    print("Model saved:", filename)

# Update experiment tracking CSV
new_results = pd.DataFrame(results)

result_file = "reports/model_results.csv"

if os.path.exists(result_file):
    old_results = pd.read_csv(result_file)

    old_results = old_results[
        ~old_results["Version"].isin(new_results["Version"])
    ]

    final_results = pd.concat(
        [old_results, new_results],
        ignore_index=True
    )
else:
    final_results = new_results

final_results.to_csv(result_file, index=False)

print("\nAll model experiments completed!")
print(final_results.to_string(index=False))
