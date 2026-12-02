import pandas as pd
import cv2

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Load benchmark results
df = pd.read_csv("results/benchmark_results.csv")

methods = ["Serial", "Multithreading", "Multiprocessing"]

# Prepare AI training data
training_data = []

for _, row in df.iterrows():

    image = cv2.imread(row["Image"])

    if image is None:
        print("Could not read:", row["Image"])
        continue

    height, width = image.shape[:2]
    pixels = width * height

    for method in methods:

        workers = 1 if method == "Serial" else 4

        training_data.append({
            "Width": width,
            "Height": height,
            "Pixels": pixels,
            "Method": methods.index(method),
            "Workers": workers,
            "Execution_Time": row[method],
            "Image": row["Image"]
        })

training_df = pd.DataFrame(training_data)

# Input features and target
features = [
    "Width",
    "Height",
    "Pixels",
    "Method",
    "Workers"
]

X = training_df[features]
y = training_df["Execution_Time"]
groups = training_df["Image"]

# Keep all repetitions of an image size together
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=1/3,
    random_state=42
)

train_indices, test_indices = next(
    splitter.split(X, y, groups)
)

X_train = X.iloc[train_indices]
X_test = X.iloc[test_indices]

y_train = y.iloc[train_indices]
y_test = y.iloc[test_indices]

# Train model using training data only
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Predict unseen test data
predictions = model.predict(X_test)

# Calculate evaluation metrics
mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\n===== AI MODEL EVALUATION =====")

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("\nMean Absolute Error (MAE):", round(mae, 6))
print("Mean Squared Error (MSE):", round(mse, 6))
print("R2 Score:", round(r2, 4))

# Display actual vs predicted values
comparison = pd.DataFrame({
    "Actual Time": y_test.values,
    "Predicted Time": predictions
})

print("\n===== ACTUAL VS PREDICTED =====")
print(comparison.round(6).to_string(index=False))

# Save evaluation results
comparison.to_csv(
    "results/ai_evaluation_results.csv",
    index=False
)

print("\nEvaluation results saved successfully!")