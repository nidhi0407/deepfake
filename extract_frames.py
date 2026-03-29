import cv2
import os

video_path = "videoplayback copy.mp4"   
output_folder = "frames"

os.makedirs(output_folder, exist_ok=True)

cap = cv2.VideoCapture(video_path)

count = 0
saved = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    if count % 30 == 0 and saved < 10:  # extract 10 frames
        filename = os.path.join(output_folder, f"frame_{saved}.jpg")
        cv2.imwrite(filename, frame)
        saved += 1

    count += 1

cap.release()

print("Frames extracted successfully.")