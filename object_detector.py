"""
Object Detection Module using YOLOv8
Detects people and objects in video frames for anomaly detection
"""
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from typing import List, Dict, Tuple, Optional
import config
import time

class ObjectDetector:
    """YOLOv8-based object detector for video frames"""
    
    def __init__(self, model_path: str = "yolov8n.pt", confidence_threshold: float = 0.5):
        """
        Args:
            model_path: Path to YOLO model weights
            confidence_threshold: Minimum confidence for detections
        """
        self.confidence_threshold = confidence_threshold
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load YOLO model
        self._load_model(model_path)
        
        # Class names for COCO dataset
        self.class_names = [
            'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
            'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
            'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
            'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
            'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
            'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
            'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake',
            'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop',
            'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
            'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
        ]
        
        # Focus on relevant classes for surveillance
        self.relevant_classes = ['person', 'car', 'truck', 'bus', 'motorcycle', 'bicycle']
        self.relevant_class_ids = [self.class_names.index(cls) for cls in self.relevant_classes]
        
    def _load_model(self, model_path: str):
        """Load YOLO model"""
        try:
            print(f"Loading YOLO model from {model_path}...")
            self.model = YOLO(model_path)
            print(f"Model loaded successfully on {self.device}")
        except Exception as e:
            print(f"Error loading model: {e}")
            print("Downloading YOLOv8n model...")
            self.model = YOLO('yolov8n.pt')
    
    def detect_objects(self, frame: np.ndarray) -> List[Dict]:
        """
        Detect objects in a single frame
        
        Args:
            frame: Input frame (BGR format)
            
        Returns:
            List of detection dictionaries with bbox, confidence, class_id, class_name
        """
        if self.model is None:
            return []
        
        # Run inference
        results = self.model(frame, verbose=False)
        
        detections = []
        
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Get box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    
                    # Get confidence and class
                    confidence = float(box.conf[0].cpu().numpy())
                    class_id = int(box.cls[0].cpu().numpy())
                    
                    # Filter by confidence threshold
                    if confidence < self.confidence_threshold:
                        continue
                    
                    # Filter by relevant classes
                    if class_id not in self.relevant_class_ids:
                        continue
                    
                    detection = {
                        'bbox': [int(x1), int(y1), int(x2), int(y2)],
                        'confidence': confidence,
                        'class_id': class_id,
                        'class_name': self.class_names[class_id],
                        'center': [int((x1 + x2) / 2), int((y1 + y2) / 2)]
                    }
                    
                    detections.append(detection)
        
        return detections
    
    def detect_objects_batch(self, frames: List[np.ndarray]) -> List[List[Dict]]:
        """Detect objects in multiple frames"""
        return [self.detect_objects(frame) for frame in frames]
    
    def track_objects(self, frame: np.ndarray, tracker) -> Tuple[np.ndarray, List[Dict]]:
        """
        Track objects across frames using OpenCV tracker
        
        Args:
            frame: Input frame
            tracker: OpenCV tracker object
            
        Returns:
            Tuple of (annotated_frame, tracked_objects)
        """
        # Detect objects
        detections = self.detect_objects(frame)
        
        # Update tracker with new detections
        tracked_objects = []
        
        for detection in detections:
            bbox = detection['bbox']
            tracker.add(frame, bbox)
            tracked_objects.append(detection)
        
        # Draw detections on frame
        annotated_frame = self.draw_detections(frame, detections)
        
        return annotated_frame, tracked_objects
    
    def draw_detections(self, frame: np.ndarray, detections: List[Dict]) -> np.ndarray:
        """Draw detection bounding boxes on frame"""
        annotated_frame = frame.copy()
        
        for detection in detections:
            bbox = detection['bbox']
            confidence = detection['confidence']
            class_name = detection['class_name']
            
            # Draw bounding box
            cv2.rectangle(annotated_frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)
            
            # Draw label
            label = f"{class_name}: {confidence:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            
            # Draw label background
            cv2.rectangle(annotated_frame, 
                         (bbox[0], bbox[1] - label_size[1] - 10),
                         (bbox[0] + label_size[0], bbox[1]),
                         (0, 255, 0), -1)
            
            # Draw label text
            cv2.putText(annotated_frame, label, (bbox[0], bbox[1] - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        
        return annotated_frame
    
    def extract_motion_features(self, detections: List[Dict], prev_detections: List[Dict]) -> Dict:
        """
        Extract motion features from consecutive detections
        
        Args:
            detections: Current frame detections
            prev_detections: Previous frame detections
            
        Returns:
            Dictionary of motion features
        """
        features = {
            'num_objects': len(detections),
            'motion_vectors': [],
            'speed_changes': [],
            'direction_changes': []
        }
        
        if not prev_detections:
            return features
        
        # Match detections between frames (simple distance-based matching)
        for det in detections:
            best_match = None
            min_distance = float('inf')
            
            for prev_det in prev_detections:
                if det['class_name'] == prev_det['class_name']:
                    # Calculate center distance
                    curr_center = np.array(det['center'])
                    prev_center = np.array(prev_det['center'])
                    distance = np.linalg.norm(curr_center - prev_center)
                    
                    if distance < min_distance and distance < 100:  # Max 100 pixels
                        min_distance = distance
                        best_match = prev_det
            
            if best_match is not None:
                # Calculate motion vector
                curr_center = np.array(det['center'])
                prev_center = np.array(best_match['center'])
                motion_vector = curr_center - prev_center
                
                features['motion_vectors'].append(motion_vector.tolist())
                
                # Calculate speed (pixels per frame)
                speed = np.linalg.norm(motion_vector)
                features['speed_changes'].append(speed)
        
        return features
    
    def get_detection_statistics(self, detections: List[Dict]) -> Dict:
        """Get statistics about detections in a frame"""
        if not detections:
            return {}
        
        class_counts = {}
        confidence_scores = []
        
        for detection in detections:
            class_name = detection['class_name']
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
            confidence_scores.append(detection['confidence'])
        
        return {
            'total_detections': len(detections),
            'class_distribution': class_counts,
            'avg_confidence': np.mean(confidence_scores) if confidence_scores else 0,
            'max_confidence': max(confidence_scores) if confidence_scores else 0
        }

class VideoProcessor:
    """Process video files for object detection"""
    
    def __init__(self, object_detector: ObjectDetector):
        self.object_detector = object_detector
    
    def process_video_file(self, video_path: str, output_path: str = None, 
                          save_frames: bool = False, frame_interval: int = 1) -> List[Dict]:
        """
        Process a video file and return detection results
        
        Args:
            video_path: Path to input video
            output_path: Path to save processed video (optional)
            save_frames: Whether to save individual frames
            frame_interval: Process every Nth frame
            
        Returns:
            List of frame-level detection results
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"Error opening video: {video_path}")
            return []
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"Processing video: {fps} FPS, {width}x{height}, {total_frames} frames")
        
        # Setup video writer if output path is provided
        video_writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        detection_results = []
        prev_detections = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process every Nth frame
            if frame_count % frame_interval == 0:
                # Detect objects
                detections = self.object_detector.detect_objects(frame)
                
                # Extract motion features
                motion_features = self.object_detector.extract_motion_features(detections, prev_detections)
                
                # Get detection statistics
                stats = self.object_detector.get_detection_statistics(detections)
                
                # Store results
                result = {
                    'frame_number': frame_count,
                    'timestamp': frame_count / fps,
                    'detections': detections,
                    'motion_features': motion_features,
                    'statistics': stats
                }
                detection_results.append(result)
                
                # Draw detections on frame
                annotated_frame = self.object_detector.draw_detections(frame, detections)
                
                # Save frame if requested
                if save_frames:
                    frame_path = f"frame_{frame_count:06d}.jpg"
                    cv2.imwrite(frame_path, annotated_frame)
                
                # Write to output video
                if video_writer:
                    video_writer.write(annotated_frame)
                
                prev_detections = detections
            
            frame_count += 1
            
            # Progress update
            if frame_count % 100 == 0:
                print(f"Processed {frame_count}/{total_frames} frames")
        
        cap.release()
        if video_writer:
            video_writer.release()
        
        print(f"Video processing complete. Processed {len(detection_results)} frames.")
        return detection_results

if __name__ == "__main__":
    # Test object detection
    print("Testing Object Detection...")
    
    # Initialize detector
    detector = ObjectDetector()
    
    # Create a test image
    test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    # Test detection
    detections = detector.detect_objects(test_image)
    print(f"Detections: {len(detections)}")
    
    # Test video processing
    processor = VideoProcessor(detector)
    
    print("Object detection module ready!") 