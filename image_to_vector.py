import os
import cv2
import numpy as np

folder = "frames"

for file in os.listdir(folder):
    if file.lower().endswith((".jpg", ".jpeg", ".png")):
        path = os.path.join(folder, file)

        image = cv2.imread(path)

        if image is None:
            print(f"Skipping {file} (could not read)")
            continue

        array = np.array(image)
        vector = array.flatten()

        print(file)
        print("Array shape:", array.shape)
        print("Vector shape:", vector.shape)
        print()