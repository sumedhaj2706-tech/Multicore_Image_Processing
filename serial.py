import cv2
import time
import os

def serial_processing(image_path):

    image = cv2.imread(image_path)

    if image is None:
        print("Error: Image not found!")
        return None

    start_time = time.perf_counter()

    # Step 1: Convert image to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Step 2: Apply Gaussian Blur
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Step 3: Detect edges
    edges = cv2.Canny(blurred, 100, 200)

    end_time = time.perf_counter()

    execution_time = end_time - start_time

    os.makedirs("results", exist_ok=True)

    cv2.imwrite("results/serial_output.jpg", edges)

    print("\n--- SERIAL PROCESSING ---")
    print("Image dimensions:", image.shape)
    print("Execution time:", execution_time, "seconds")
    print("Output saved successfully!")

    return execution_time


if __name__ == "__main__":
    serial_processing("images/sample.jpg")