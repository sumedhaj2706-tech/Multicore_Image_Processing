import cv2
import time
import pandas as pd
import os

from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor


def process_chunk(chunk):
    gray = cv2.cvtColor(chunk, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 100, 200)
    return edges


def divide_image(image, workers):
    height = image.shape[0]

    return [
        image[i * height // workers:
              (i + 1) * height // workers, :]
        for i in range(workers)
    ]


def serial_processing(image):
    start = time.perf_counter()

    process_chunk(image)

    return time.perf_counter() - start


def parallel_processing(image, workers, method):
    chunks = divide_image(image, workers)

    start = time.perf_counter()

    executor_class = (
        ThreadPoolExecutor
        if method == "Multithreading"
        else ProcessPoolExecutor
    )

    with executor_class(max_workers=workers) as executor:
        results = list(executor.map(process_chunk, chunks))

    elapsed = time.perf_counter() - start

    return elapsed


def run_advanced_benchmark():

    image_paths = [
        "images/small.jpg",
        "images/medium.jpg",
        "images/large.jpg"
    ]

    worker_counts = [2, 4, 8]
    repetitions = 3

    results = []

    print("\n===== ADVANCED BENCHMARK =====")

    for image_path in image_paths:

        image = cv2.imread(image_path)

        if image is None:
            print("Image not found:", image_path)
            continue

        height, width = image.shape[:2]

        print("\nTesting:", image_path)

        for run in range(1, repetitions + 1):

            # Serial measurement
            serial_time = serial_processing(image)

            results.append({
                "Image": image_path,
                "Width": width,
                "Height": height,
                "Method": "Serial",
                "Workers": 1,
                "Run": run,
                "Execution_Time": serial_time
            })

            # Parallel measurements
            for workers in worker_counts:

                for method in [
                    "Multithreading",
                    "Multiprocessing"
                ]:

                    elapsed = parallel_processing(
                        image, workers, method
                    )

                    results.append({
                        "Image": image_path,
                        "Width": width,
                        "Height": height,
                        "Method": method,
                        "Workers": workers,
                        "Run": run,
                        "Execution_Time": elapsed
                    })

                    print(
                        method,
                        "Workers:", workers,
                        "Time:", round(elapsed, 5)
                    )

    os.makedirs("results", exist_ok=True)

    df = pd.DataFrame(results)

    df.to_csv(
        "results/advanced_benchmark_results.csv",
        index=False
    )

    print("\n===== BENCHMARK COMPLETED =====")
    print("Total measurements:", len(df))
    print("Saved: results/advanced_benchmark_results.csv")


if __name__ == "__main__":
    run_advanced_benchmark()