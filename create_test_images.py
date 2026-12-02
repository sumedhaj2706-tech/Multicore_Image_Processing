import cv2
import os

# Read the original image
image = cv2.imread("images/sample.jpg")

if image is None:
    print("Error: Could not find sample.jpg")
    exit()

# Create images folder if it doesn't exist
os.makedirs("images", exist_ok=True)

# Get original dimensions
height, width = image.shape[:2]

# Create different image sizes
sizes = {
    "small.jpg": 1,
    "medium.jpg": 2,
    "large.jpg": 3
}

for filename, scale in sizes.items():

    new_width = width * scale
    new_height = height * scale

    resized = cv2.resize(
        image,
        (new_width, new_height)
    )

    cv2.imwrite("images/" + filename, resized)

    print(
        filename,
        "created:",
        new_width,
        "x",
        new_height
    )

print("\nAll test images created successfully!")