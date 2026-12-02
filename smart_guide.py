"""
SmartGuide: YOLOv8 + vibration motor + MPU6050
Target: Raspberry Pi 4 Model B (2 GB RAM)

Known wiring:
  MPU6050 GY-521: VCC=3.3V (physical 1), GND (6),
                  SDA=GPIO2 (physical 3), SCL=GPIO3 (physical 5)
  Vibration module: VCC=5V (physical 2), GND (physical 14),
                    IN=GPIO18 (physical 12)
  USB webcam: USB port

This is an experimental prototype, not a certified mobility aid.
The MPU6050 tilt reading is NOT a reliable fall detector.
"""

import os
import time
import math
import queue
import threading
from datetime import datetime

import cv2
from ultralytics import YOLO

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

try:
    import RPi.GPIO as GPIO
except ImportError as exc:
    raise SystemExit(
        "RPi.GPIO is unavailable. Run this script on the Raspberry Pi, "
        "not on Windows, and install/configure RPi.GPIO."
    ) from exc

try:
    from smbus2 import SMBus
except ImportError as exc:
    raise SystemExit("Missing smbus2. Install it with: pip install smbus2") from exc


# --------------------------- Configuration ---------------------------

MODEL_PATH = os.getenv("YOLO_MODEL", "yolov8n.pt")
CAMERA_INDEX = int(os.getenv("WEBCAM_INDEX", "0"))
CONFIDENCE = float(os.getenv("CONFIDENCE_THRESHOLD", "0.50"))

# Smaller input and camera frames reduce CPU/RAM load on the Pi 4.
FRAME_WIDTH = int(os.getenv("CAMERA_WIDTH", "640"))
FRAME_HEIGHT = int(os.getenv("CAMERA_HEIGHT", "480"))
YOLO_IMAGE_SIZE = int(os.getenv("YOLO_IMAGE_SIZE", "416"))
INFERENCE_EVERY_N_FRAMES = max(1, int(os.getenv("INFERENCE_EVERY_N_FRAMES", "1")))

SHOW_PREVIEW = os.getenv("SHOW_PREVIEW", "true").lower() == "true"
SAVE_SCREENSHOTS = os.getenv("SAVE_DETECTION_SCREENSHOTS", "false").lower() == "true"
SCREENSHOT_COOLDOWN = 10.0
DETECTION_VIBRATION_COOLDOWN = 2.0

# COCO class IDs used by your original script.
TARGET_CLASSES = {
    0: "person",
    1: "bicycle",
    2: "car",
    56: "chair",
    60: "table",  # dining table
}

CLASS_COLORS = {
    "person": (0, 255, 0),
    "bicycle": (255, 0, 255),
    "car": (0, 0, 255),
    "chair": (255, 144, 30),
    "table": (0, 165, 255),
}

# GPIO numbering is BCM, not physical pin numbering.
MOTOR_GPIO = 18
MOTOR_ACTIVE_HIGH = True  # Change to False only if your module behaves active-low.

MPU_ADDRESS = 0x68
I2C_BUS_NUMBER = 1
MPU_UPDATE_INTERVAL = 0.20

# Keep disabled initially. Enable only after testing normal cane movement.
# This is a sustained-tilt alert, NOT fall detection.
TILT_ALERT_ENABLED = os.getenv("TILT_ALERT_ENABLED", "false").lower() == "true"
TILT_LIMIT_DEGREES = float(os.getenv("TILT_LIMIT_DEGREES", "55"))
TILT_CONFIRM_SECONDS = 1.0
TILT_ALERT_COOLDOWN = 5.0

os.makedirs("detections", exist_ok=True)
