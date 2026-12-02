import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load advanced benchmark data
df = pd.read_csv("results/advanced_benchmark_results.csv")

# Convert processing methods into numeric values
method_mapping = {
    "Serial": 0,
    "Multithreading": 1,
    "Multiprocessing": 2
}

df["Method_Code"] = df["Method"].map(method_mapping)

# Features used by the AI model
features = [
    "Width",
    "Height",
    "Method_Code",
    "Workers"
]

X = df[features]
y = df["Execution_Time"]

# Keep all measurements of an image size together
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=1/3,
    random_state=42
)

train_indices, test_indices = next(
    splitter.split(X, y, groups=df["Image"])
)

X_train = X.iloc[train_indices]
X_test = X.iloc[test_indices]

y_train = y.iloc[train_indices]
y_test = y.iloc[test_indices]

# Train Random Forest model
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\n===== ADVANCED AI MODEL =====")

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("\nMAE:", round(mae, 6))
print("MSE:", round(mse, 6))
print("R2 Score:", round(r2, 4))

# Save model
import joblib

joblib.dump(
    model,
    "results/advanced_performance_model.pkl"
)

print("\nAI model saved successfully!")

# Save actual vs predicted results
comparison = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": predictions
})

comparison.to_csv(
    "results/advanced_ai_predictions.csv",
    index=False
)

print("Prediction results saved successfully!")