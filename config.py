"""
Configuration file for Video Anomaly Detection System
"""
import os

# Dataset paths
DATASET_ROOT = "UCSD_Anomaly_Dataset/UCSD_Anomaly_Dataset.v1p2"
PED1_PATH = os.path.join(DATASET_ROOT, "UCSDped1")
PED2_PATH = os.path.join(DATASET_ROOT, "UCSDped2")

# Model paths
YOLO_MODEL = "yolov8n.pt"  # Using YOLOv8 nano for faster inference
MODEL_SAVE_PATH = "models"
CHECKPOINT_PATH = os.path.join(MODEL_SAVE_PATH, "anomaly_detector.pth")

# Training parameters
BATCH_SIZE = 32
LEARNING_RATE = 0.001
EPOCHS = 100
SEQUENCE_LENGTH = 30  # Number of frames to analyze for temporal patterns
HIDDEN_SIZE = 128
NUM_LAYERS = 2

# Detection parameters
CONFIDENCE_THRESHOLD = 0.5
NMS_THRESHOLD = 0.4
ANOMALY_THRESHOLD = 0.7

# Enhanced anomaly detection parameters
LOITERING_DURATION_THRESHOLD = 30  # seconds
MOVEMENT_VARIANCE_THRESHOLD = 1000  # pixels^2
CROWDING_DISTANCE_THRESHOLD = 100  # pixels
ABANDONED_OBJECT_TIMEOUT = 60  # seconds
SUSPICIOUS_ACTIVITY_THRESHOLD = 0.8

# Real-time video analysis parameters
REALTIME_FPS = 30  # Target FPS for real-time processing
OBJECT_TRACKING_DISTANCE_THRESHOLD = 150  # pixels between frames for tracking
ANOMALY_DETECTION_INTERVAL = 2  # seconds between anomaly checks
ALERT_QUEUE_SIZE = 100  # Maximum alerts in real-time queue

# Context-specific anomaly detection
CONTEXT_ANOMALY_RULES = {
    'park': {
        'forbidden_objects': ['motorcycle', 'truck', 'bus'],
        'speed_limits': {'person': 15, 'bicycle': 25, 'car': 30},
        'duration_limits': {'person': 300, 'bicycle': 180, 'car': 120}
    },
    'office': {
        'forbidden_objects': ['bicycle', 'motorcycle', 'truck'],
        'speed_limits': {'person': 10, 'car': 15},
        'duration_limits': {'person': 600, 'car': 300}
    },
    'street': {
        'forbidden_objects': [],
        'speed_limits': {'person': 20, 'bicycle': 30, 'car': 40},
        'duration_limits': {'person': 120, 'bicycle': 60, 'car': 180}
    },
    'shopping_mall': {
        'forbidden_objects': ['bicycle', 'motorcycle', 'truck'],
        'speed_limits': {'person': 12, 'car': 20},
        'duration_limits': {'person': 900, 'car': 600}
    }
}

# Video processing
FRAME_RATE = 10  # FPS for processing
RESIZE_DIM = (640, 480)

# Dashboard settings
DASHBOARD_PORT = 5000
DASHBOARD_HOST = "0.0.0.0"

# Output paths
OUTPUT_DIR = "output"
ALERTS_DIR = os.path.join(OUTPUT_DIR, "alerts")
SCREENSHOTS_DIR = os.path.join(OUTPUT_DIR, "screenshots")
LOGS_DIR = os.path.join(OUTPUT_DIR, "logs")

# Create directories if they don't exist
for path in [MODEL_SAVE_PATH, OUTPUT_DIR, ALERTS_DIR, SCREENSHOTS_DIR, LOGS_DIR]:
    os.makedirs(path, exist_ok=True) 