import os
import cv2
import time
import joblib
import pandas as pd

from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor


# =====================================
# IMAGE PROCESSING FUNCTION
# =====================================

def process_chunk(image):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 100, 200)

    return edges


# =====================================
# DIVIDE IMAGE INTO CHUNKS
# =====================================

def divide_image(image, workers):

    height = image.shape[0]

    return [
        image[i * height // workers:
              (i + 1) * height // workers, :]
        for i in range(workers)
    ]


# =====================================
# SERIAL PROCESSING
# =====================================

def serial_processing(image):

    start = time.perf_counter()

    output = process_chunk(image)

    return output, time.perf_counter() - start


# =====================================
# PARALLEL PROCESSING
# =====================================

def parallel_processing(image, workers, method):

    chunks = divide_image(image, workers)

    executor = (
        ThreadPoolExecutor
        if method == "Multithreading"
        else ProcessPoolExecutor
    )

    start = time.perf_counter()

    with executor(max_workers=workers) as pool:

        results = list(pool.map(process_chunk, chunks))

    output = cv2.vconcat(results)

    return output, time.perf_counter() - start


# =====================================
# AI PREDICTION
# =====================================

def ai_prediction(image, model):

    height, width = image.shape[:2]

    configurations = [
        ("Serial", 0, 1),
        ("Multithreading", 1, 2),
        ("Multithreading", 1, 4),
        ("Multithreading", 1, 8),
        ("Multiprocessing", 2, 2),
        ("Multiprocessing", 2, 4),
        ("Multiprocessing", 2, 8)
    ]

    predictions = []

    for method, method_code, workers in configurations:

        features = pd.DataFrame([{
            "Width": width,
            "Height": height,
            "Method_Code": method_code,
            "Workers": workers
        }])

        predicted_time = model.predict(features)[0]

        predictions.append({
            "Method": method,
            "Workers": workers,
            "Predicted_Time": predicted_time
        })

    return predictions


# =====================================
# MAIN PROGRAM
# =====================================

def main():

    print("\n======================================")
    print(" MULTICORE IMAGE PROCESSING PROJECT")
    print("======================================")

    model_path = "results/advanced_performance_model.pkl"

    if not os.path.exists(model_path):
        print("AI model not found. Train it first.")
        return

    model = joblib.load(model_path)

    image_path = input(
        "\nEnter image path (example: images/large.jpg): "
    )

    image = cv2.imread(image_path)

    if image is None:
        print("Error: Image not found!")
        return

    os.makedirs("results", exist_ok=True)

    height, width = image.shape[:2]

    print("\nImage dimensions:", width, "x", height)

    # Run all three methods for comparison
    print("\n===== ACTUAL PERFORMANCE =====")

    serial_output, serial_time = serial_processing(image)

    print("Serial:", round(serial_time, 6), "seconds")

    thread_output, thread_time = parallel_processing(
        image, 4, "Multithreading"
    )

    print("Multithreading:", round(thread_time, 6), "seconds")

    process_output, process_time = parallel_processing(
        image, 4, "Multiprocessing"
    )

    print("Multiprocessing:", round(process_time, 6), "seconds")

    # Save actual outputs
    cv2.imwrite("results/final_serial.jpg", serial_output)
    cv2.imwrite("results/final_thread.jpg", thread_output)
    cv2.imwrite("results/final_process.jpg", process_output)

    # Calculate speedup
    print("\n===== SPEEDUP =====")

    print("Thread speedup:", round(serial_time / thread_time, 3))
    print("Process speedup:", round(serial_time / process_time, 3))

    # AI prediction
    print("\n===== AI PERFORMANCE PREDICTION =====")

    predictions = ai_prediction(image, model)

    for item in predictions:

        print(
            item["Method"],
            "| Workers:", item["Workers"],
            "| Predicted:", round(item["Predicted_Time"], 6),
            "seconds"
        )

    # Best predicted configuration
    best = min(
        predictions,
        key=lambda item: item["Predicted_Time"]
    )

    print("\n===== AI RECOMMENDATION =====")

    print("Best method:", best["Method"])
    print("Best workers:", best["Workers"])
    print(
        "Predicted time:",
        round(best["Predicted_Time"], 6),
        "seconds"
    )

    # Execute AI-selected configuration
    print("\n===== EXECUTING AI RECOMMENDATION =====")

    if best["Method"] == "Serial":

        recommended_output, actual_time = serial_processing(image)

    else:

        recommended_output, actual_time = parallel_processing(
            image,
            best["Workers"],
            best["Method"]
        )

    cv2.imwrite(
        "results/final_ai_output.jpg",
        recommended_output
    )

    print("Actual recommended execution time:", round(actual_time, 6), "seconds")

    print("\nAll output images saved in results folder.")

    print("\n======================================")
    print(" PROJECT EXECUTION COMPLETED!")
    print("======================================")


if __name__ == "__main__":
    main()