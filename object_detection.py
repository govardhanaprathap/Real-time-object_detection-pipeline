import cv2
import time
import csv
import numpy as np
from ultralytics import YOLO
from datetime import datetime
import os

# -----------------------------
# Load YOLOv8 Nano model
# -----------------------------
model = YOLO("yolov8n.pt")

# -----------------------------
# Ask User Input Source
# -----------------------------
print("Select Input Source:")
print("1 - Webcam")
print("2 - Video File")

choice = input("Enter your choice (1 or 2): ")

if choice == "1":
    cap = cv2.VideoCapture(0)
elif choice == "2":
    video_path = input("Enter full video file path: ")
    if not os.path.exists(video_path):
        print("❌ Video file not found!")
        exit()
    cap = cv2.VideoCapture(video_path)
else:
    print("❌ Invalid choice")
    exit()

# -----------------------------
# CSV Setup
# -----------------------------
csv_file = "detections.csv"
with open(csv_file, mode="w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["timestamp", "object", "confidence", "source"])

# -----------------------------
# Performance Variables
# -----------------------------
frame_count = 0
start_time = time.time()
total_detections = 0
confidence_list = []

# -----------------------------
# Main Loop
# -----------------------------
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    # YOLO Inference
    results = model(frame, stream=True)

    for result in results:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            confidence = float(box.conf[0])
            label = model.names[cls_id]

            total_detections += 1
            confidence_list.append(confidence)

            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            # Log CSV
            with open(csv_file, mode="a", newline="") as file:
                writer = csv.writer(file)
                writer.writerow([
                    timestamp,
                    label,
                    round(confidence, 3),
                    "Webcam" if choice == "1" else os.path.basename(video_path)
                ])

            # Draw Bounding Box
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Label
            cv2.putText(
                frame,
                f"{label} {confidence:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    # FPS
    elapsed_time = time.time() - start_time
    fps = frame_count / elapsed_time

    cv2.putText(
        frame,
        f"FPS: {fps:.2f}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        2
    )

    cv2.imshow("Real-Time Object Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# -----------------------------
# Cleanup
# -----------------------------
cap.release()
cv2.destroyAllWindows()

# -----------------------------
# Performance Report
# -----------------------------
average_conf = np.mean(confidence_list) if confidence_list else 0

with open("performance_report.txt", "w") as file:
    file.write("Real-Time Object Detection Performance Report\n")
    file.write("---------------------------------------------\n")
    file.write(f"Input Source: {'Webcam' if choice == '1' else video_path}\n")
    file.write(f"Total Frames Processed: {frame_count}\n")
    file.write(f"Total Detections: {total_detections}\n")
    file.write(f"Average Confidence Score: {average_conf:.3f}\n")
    file.write(f"Average FPS: {fps:.2f}\n")

print("✅ Detection Completed Successfully")
print(f"Average FPS: {fps:.2f}")
