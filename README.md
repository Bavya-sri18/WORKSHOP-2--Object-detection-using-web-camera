# WORKSHOP-2--Object-detection-using-web-camera

## NAME: BAVYA SRI B
## REGISTER NUMBER: 212224230034

## Aim
To access the laptop camera, capture an image, and detect objects using YOLOv8.

## Requirements

Anaconda

Jupyter Notebook

Laptop Camera

## Steps

Open Jupyter Notebook using Anaconda.

Access your laptop camera using OpenCV.

Wait for 5 seconds and capture an image.

Display the captured image.

Apply YOLOv8 object detection.

Display the detected image with bounding boxes and labels.

## Algorithm

Laptop Camera
      ↓
Capture Image
      ↓
Display Image
      ↓
YOLOv8 Detection
      ↓
Display Detected Objects

## Student Task

Capture your own image using the laptop camera.

Detect the objects present in the image.

Display the final output.

Perform the experiment with 3 different scenes.

## Submission

Jupyter Notebook (.ipynb)

Original captured images

YOLOv8 output images

Screenshot of the final result

## Platform: Anaconda + Jupyter Notebook only.

## Program

```python

from ultralytics import YOLO
import cv2

# Load YOLO model
model = YOLO("yolov8n.pt")

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")

else:
    try:
        while True:
            ret, frame = cap.read()

            if not ret:
                print("Failed to capture frame.")
                break

            # Object detection
            results = model(frame, conf=0.60, verbose=False)

            # Draw detection boxes
            annotated_frame = results[0].plot()

            # Display webcam output
            cv2.imshow("Real-Time Object Detection", annotated_frame)

            # Press Q to stop
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()


```


## Output

<img width="640" height="480" alt="image" src="https://github.com/user-attachments/assets/3eda98ea-053c-452f-b277-baf87b48fa4c" />


## Result

Thus we implemented YOLOv8 using laptop camera
