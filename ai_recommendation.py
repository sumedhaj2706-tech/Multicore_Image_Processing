import cv2
import time
import joblib
import pandas as pd
import os

from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor


# Load trained AI model
model = joblib.load(
    "results/advanced_performance_model.pkl"
)


# Image processing function
def process_chunk(image):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    blurred = cv2.GaussianBlur(
        gray, (5, 5), 0
    )

    edges = cv2.Canny(
        blurred, 100, 200
    )

    return edges


# Divide image into chunks
def divide_image(image, workers):

    height = image.shape[0]

    return [
        image[i * height // workers:
              (i + 1) * height // workers, :]
        for i in range(workers)
    ]


# Predict execution times
def get_recommendation(width, height):

    methods = {
        0: ("Serial", 1),
        1: ("Multithreading", 2),
        2: ("Multithreading", 4),
        3: ("Multithreading", 8),
        4: ("Multiprocessing", 2),
        5: ("Multiprocessing", 4),
        6: ("Multiprocessing", 8)
    }

    predictions = []

    for method_code, (method, workers) in methods.items():

        input_data = pd.DataFrame([{
            "Width": width,
            "Height": height,
            "Method_Code": (
                0 if method == "Serial"
                else 1 if method == "Multithreading"
                else 2
            ),
            "Workers": workers
        }])

        predicted_time = model.predict(input_data)[0]

        predictions.append({
            "Method": method,
            "Workers": workers,
            "Predicted_Time": predicted_time
        })

    return predictions


# Execute selected processing method
def execute_processing(image, method, workers):

    start_time = time.perf_counter()

    if method == "Serial":

        output = process_chunk(image)

    else:

        chunks = divide_image(image, workers)

        executor_class = (
            ThreadPoolExecutor
            if method == "Multithreading"
            else ProcessPoolExecutor
        )

        with executor_class(max_workers=workers) as executor:

            results = list(
                executor.map(process_chunk, chunks)
            )

        output = cv2.vconcat(results)

    execution_time = time.perf_counter() - start_time

    return output, execution_time


def main():

    image_path = input(
        "Enter image path (example: images/large.jpg): "
    )

    image = cv2.imread(image_path)

    if image is None:
        print("Error: Image not found!")
        return

    height, width = image.shape[:2]

    print("\n===== IMAGE INFORMATION =====")
    print("Width:", width)
    print("Height:", height)
    print("Total pixels:", width * height)

    # Get AI predictions
    predictions = get_recommendation(width, height)

    print("\n===== AI PERFORMANCE PREDICTIONS =====")

    for item in predictions:

        print(
            item["Method"],
            "| Workers:", item["Workers"],
            "| Predicted time:",
            round(item["Predicted_Time"], 6),
            "seconds"
        )

    # Find best configuration
    best = min(
        predictions,
        key=lambda x: x["Predicted_Time"]
    )

    print("\n===== AI RECOMMENDATION =====")
    print("Recommended method:", best["Method"])
    print("Recommended workers:", best["Workers"])
    print(
        "Predicted execution time:",
        round(best["Predicted_Time"], 6),
        "seconds"
    )

    # Execute recommendation
    print("\nProcessing image using AI recommendation...")

    output, actual_time = execute_processing(
        image,
        best["Method"],
        best["Workers"]
    )

    os.makedirs("results", exist_ok=True)

    output_path = "results/ai_recommended_output.jpg"

    cv2.imwrite(output_path, output)

    print("\n===== ACTUAL PERFORMANCE =====")
    print("Actual execution time:", round(actual_time, 6), "seconds")
    print("Output saved at:", output_path)

    # Save predictions
    pd.DataFrame(predictions).to_csv(
        "results/ai_recommendations.csv",
        index=False
    )

    print("\nAI recommendation completed successfully!")


if __name__ == "__main__":
    main()