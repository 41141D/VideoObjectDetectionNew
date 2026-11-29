import sys
import cv2
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QApplication, QWidget, QLabel,
    QPushButton, QFileDialog, QVBoxLayout
)
from ultralytics import YOLO


class VideoDetection(QThread):
    frame_detected = pyqtSignal(QImage)

    def __init__(self, video_path):
        super().__init__()
        self.video_path = video_path
        self.running = True
        self.model = YOLO("yolov8n.pt")

    def run(self):
        cap = cv2.VideoCapture(self.video_path)
        while self.running and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            result = self.model(frame, verbose=False)
            annotated_frame = result[0].plot()
            rgb_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_frame.shape
            qt_image = QImage(rgb_frame.data, w, h, QImage.Format.Format_RGB888).copy()
            self.frame_detected.emit(qt_image)
        cap.release()

    def stop(self):
        self.running = False


class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.model = YOLO("yolov8n.pt")   #
        self.initUI()
        self.styling()

    def initUI(self):
        self.setWindowTitle("YOLOobjectDetection")
        self.setGeometry(410, 200, 1280, 720)

        self.button = QPushButton("open video file", self)
        self.button.clicked.connect(self.start_webcam)

        self.button_camera = QPushButton("Start live camera", self)
        self.button_camera.clicked.connect(self.start_camera)

        self.button_image = QPushButton("Open image", self)
        self.button_image.clicked.connect(self.open_image)

        self.button1 = QPushButton("Stop detection", self)
        self.button1.clicked.connect(self.stop_detection)

        self.video_label = QLabel("Select a video file, image, or camera to start detection", self)
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setStyleSheet("background-color: #222; color: #fff; font-size: 16px;")
        self.video_thread = None

    def styling(self):
        self.setStyleSheet("""
            QPushButton {
                color: black;
                font-weight: bold;
                font-size:12px;
                border-radius: 3px;
                border:3px solid black;
            }
            QPushButton:hover {
            color:black;
            background-color:gray;
            }
        """)
        self.vbox = QVBoxLayout()
        self.vbox.addWidget(self.video_label)
        self.vbox.addWidget(self.button)
        self.vbox.addWidget(self.button_camera)   # NEW
        self.vbox.addWidget(self.button_image)    # NEW
        self.vbox.addWidget(self.button1)
        self.setLayout(self.vbox)

    def start_webcam(self):
        self.stop_detection()
        file, _ = QFileDialog.getOpenFileName(self, "Open Video File", directory="", filter="Video Files (*.mp4)")
        if file:
            self.video_thread = VideoDetection(file)
            self.video_thread.frame_detected.connect(self.update_screen)
            self.video_thread.start()

    def start_camera(self):   # NEW
        self.stop_detection()
        self.video_thread = VideoDetection(0)
        self.video_thread.frame_detected.connect(self.update_screen)
        self.video_thread.start()

    def open_image(self):   # NEW
        self.stop_detection()
        file, _ = QFileDialog.getOpenFileName(self, "Open Image", directory="", filter="Images (*.jpg *.jpeg *.png)")
        if file:
            frame = cv2.imread(file)
            result = self.model(frame, verbose=False)
            annotated_frame = result[0].plot()
            rgb_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_frame.shape
            qt_image = QImage(rgb_frame.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
            self.update_screen(qt_image)

    def stop_detection(self):
        if self.video_thread and self.video_thread.isRunning():
            self.video_thread.stop()
            self.video_label.setText("Detection Stopped")

    def update_screen(self, qtimage):
        pixmap = QPixmap.fromImage(qtimage)
        scaled_pixmap = pixmap.scaled(self.video_label.width(), self.video_label.height(), Qt.AspectRatioMode.KeepAspectRatio)
        self.video_label.setPixmap(scaled_pixmap)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
