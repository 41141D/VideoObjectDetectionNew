# VideoObjectDetectionNew

A lightweight desktop GUI application built with **PyQt6**, **OpenCV**, and **Ultralytics YOLOv8** for real-time object detection across images, video files, and live webcam feeds.

## Features

- **Image Detection:** Load `.jpg`, `.jpeg`, or `.png` images and run instant object detection.
- **Video File Processing:** Open `.mp4` videos for frame-by-frame detection.
- **Live Webcam Feed:** Stream and detect objects in real time using your default camera.
- **Responsive UI:** Uses multithreading (`QThread`) to process video streams smoothly without freezing the interface.

## Prerequisites

Make sure you have Python 3.8+ installed. You will need the following libraries:

- `PyQt6`
- `opencv-python`
- `ultralytics`

## Installation
pip install PyQt6 opencv-python ultralytics
1. **Clone the repository:**
   ```bash
   git clone [https://github.com/41141D/VideoObjectDetectionNew.git](https://github.com/41141D/VideoObjectDetectionNew.git)
   cd VideoObjectDetectionNew
