import cv2
import time
import os
from concurrent.futures import ProcessPoolExecutor


# Process one image section
def process_chunk(chunk):
    gray = cv2.cvtColor(chunk, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 100, 200)
    return edges


def multiprocessing_processing(image_path):

    image = cv2.imread(image_path)

    if image is None:
        print("Error: Image not found!")
        return None

    # Divide image into 4 horizontal sections
    chunks = [
        image[i * image.shape[0] // 4:(i + 1) * image.shape[0] // 4, :]
        for i in range(4)
    ]

    start_time = time.perf_counter()

    # Process sections using 4 separate processes
    with ProcessPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(process_chunk, chunks))

    end_time = time.perf_counter()

    # Combine processed sections
    final_image = cv2.vconcat(results)

    execution_time = end_time - start_time

    os.makedirs("results", exist_ok=True)
    cv2.imwrite("results/multiprocess_output.jpg", final_image)

    print("\n--- MULTIPROCESSING ---")
    print("Number of processes: 4")
    print("Image dimensions:", image.shape)
    print("Execution time:", execution_time, "seconds")
    print("Output saved successfully!")

    return execution_time


if __name__ == "__main__":
    multiprocessing_processing("images/sample.jpg")