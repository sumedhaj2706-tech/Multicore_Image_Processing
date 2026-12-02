import pandas as pd
import matplotlib.pyplot as plt
import os

from serial import serial_processing
from parallel import multithread_processing
from multiprocess_image import multiprocessing_processing


def run_benchmark():

    image_paths = [
        "images/small.jpg",
        "images/medium.jpg",
        "images/large.jpg"
    ]

    all_results = []

    os.makedirs("results", exist_ok=True)

    print("\n===== IMAGE PROCESSING BENCHMARK =====")

    for image_path in image_paths:

        print("\nTesting:", image_path)

        for run in range(1, 4):

            print("\nRun:", run)

            serial_time = serial_processing(image_path)

            thread_time = multithread_processing(image_path)

            process_time = multiprocessing_processing(image_path)

            all_results.append({
                "Image": image_path,
                "Run": run,
                "Serial": serial_time,
                "Multithreading": thread_time,
                "Multiprocessing": process_time
            })

    # Store all measurements
    df = pd.DataFrame(all_results)

    df.to_csv(
        "results/benchmark_results.csv",
        index=False
    )

    # Calculate average execution time for each image
    average = df.groupby("Image")[
        ["Serial", "Multithreading", "Multiprocessing"]
    ].mean()

    print("\n===== AVERAGE EXECUTION TIMES =====")
    print(average)

    # Plot graph
    average.plot(kind="bar", figsize=(10, 6))

    plt.title("Performance Comparison for Different Image Sizes")
    plt.xlabel("Image Size")
    plt.ylabel("Execution Time (Seconds)")
    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig("results/performance_comparison.png")

    plt.show()

    print("\nBenchmark completed successfully!")
    print("CSV and graph saved in results folder.")


if __name__ == "__main__":
    run_benchmark()