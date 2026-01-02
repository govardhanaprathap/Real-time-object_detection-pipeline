## Model Limitations
The YOLOv8 Nano model is pre-trained on the COCO dataset with 80 object classes. 
Objects outside this set may be misclassified as visually similar classes. 
To improve output clarity, a confidence threshold and optional class filtering 
were applied without altering the model predictions.

The YOLOv8 Nano model is pre-trained on the COCO (Common Objects in Context) dataset and can detect the following 80 object categories:

person, bicycle, car, motorcycle, airplane, bus, train, truck, boat,
traffic light, fire hydrant, stop sign, parking meter, bench,
bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe,
backpack, umbrella, handbag, tie, suitcase,
frisbee, skis, snowboard, sports ball, kite, baseball bat, baseball glove,
skateboard, surfboard, tennis racket,
bottle, wine glass, cup, fork, knife, spoon, bowl,
banana, apple, sandwich, orange, broccoli, carrot, hot dog, pizza, donut, cake,
chair, couch, potted plant, bed, dining table, toilet,
tv, laptop, mouse, remote, keyboard, cell phone,
microwave, oven, toaster, sink, refrigerator,
book, clock, vase, scissors, teddy bear, hair drier, toothbrush



## Project Overview
This project implements a real-time object detection system using a pre-trained YOLOv8 Nano model. The system supports both live webcam input and prerecorded video files. It detects objects in real time, draws bounding boxes with confidence scores, logs detection data, and reports performance metrics such as FPS.

The solution is designed to be lightweight, easy to run on CPU-only systems, and suitable for real-world deployment scenarios.

---

##  Objectives
- Perform real-time object detection using a pre-trained YOLO model
- Support both webcam and video file input
- Display bounding boxes and confidence scores
- Log detection details to a CSV file
- Measure and report FPS and detection statistics

---

## Tech Stack
- Python
- OpenCV
- YOLOv8 (Ultralytics)
- NumPy
- Pandas

---


---

##  How to Run the Project

###  Install Dependencies
```bash
pip install -r requirements.txt

python object_detection.py

1 - Webcam
2 - Video File


