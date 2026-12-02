import pandas as pd
import cv2

from sklearn.ensemble import RandomForestRegressor

# Load benchmark dataset
df = pd.read_csv("results/benchmark_results.csv")

methods = [
    "Serial",
    "Multithreading",
    "Multiprocessing"
]

# Prepare training data
training_data = []

for _, row in df.iterrows():

    image = cv2.imread(row["Image"])

    if image is None:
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
            "Execution_Time": row[method]
        })

training_df = pd.DataFrame(training_data)

X = training_df[
    ["Width", "Height", "Pixels", "Method", "Workers"]
]

y = training_df["Execution_Time"]

# Train Random Forest
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X, y)

print("\n===== AI MODEL TRAINED SUCCESSFULLY =====")

# Ask user for image dimensions
print("\nEnter image dimensions for prediction")

width = int(input("Enter image width: "))
height = int(input("Enter image height: "))

if width <= 0 or height <= 0:
    raise ValueError("Image dimensions must be positive.")

pixels = width * height

predictions = {}

print("\n===== AI PERFORMANCE PREDICTIONS =====")

for method in methods:

    workers = 1 if method == "Serial" else 4

    input_data = pd.DataFrame([{
        "Width": width,
        "Height": height,
        "Pixels": pixels,
        "Method": methods.index(method),
        "Workers": workers
    }])

    predicted_time = model.predict(input_data)[0]

    predictions[method] = predicted_time

    print(method, ":", round(predicted_time, 6), "seconds")

# Recommend fastest predicted method
best_method = min(predictions, key=predictions.get)

print("\n===== AI RECOMMENDATION =====")
print("Recommended processing method:", best_method)
print("Predicted execution time:",
      round(predictions[best_method], 6), "seconds")

# Save training data
training_df.to_csv(
    "results/ai_training_data.csv",
    index=False
)

print("\nAI prediction completed!")