"""
Real-Time Video Analysis System with Object Detection, Anomaly Detection, and Video Marking
Detects objects, marks them on video, identifies anomalies, and sends real-time alerts
"""
import cv2
import numpy as np
import torch
import os
import json
import time
from datetime import datetime, timedelta
from typing import List, Dict, Tuple, Optional, Any
from collections import defaultdict, deque
import threading
import queue
import config
from object_detector import ObjectDetector
from anomaly_detector import AnomalyDetector

class RealTimeVideoAnalyzer:
    """
    Real-time video analysis system that:
    1. Detects objects in real-time
    2. Marks objects on video with bounding boxes and labels
    3. Identifies anomalies based on context and behavior
    4. Sends real-time alerts to dashboard
    5. Generates annotated video output
    """
    
    def __init__(self):
        self.object_detector = ObjectDetector()
        self.anomaly_detector = None
        
        # Load pre-trained anomaly detector if available
        if os.path.exists(config.CHECKPOINT_PATH):
            try:
                self.anomaly_detector = AnomalyDetector(model_type='lstm')
                self.anomaly_detector.load_checkpoint(config.CHECKPOINT_PATH)
                print("Loaded pre-trained anomaly detector")
            except Exception as e:
                print(f"Could not load anomaly detector: {e}")
        
        # Real-time processing queues
        self.frame_queue = queue.Queue(maxsize=100)
        self.alert_queue = queue.Queue(maxsize=50)
        self.processing_thread = None
        self.is_processing = False
        
        # Analysis results storage
        self.analysis_results = {
            'video_info': {},
            'object_tracks': {},
            'frame_detections': {},
            'anomalies': [],
            'statistics': {},
            'processing_time': 0,
            'annotated_frames': []
        }
        
        # Context-aware anomaly detection rules
        self.anomaly_rules = {
            'park': {
                'allowed_objects': ['person', 'bicycle', 'car', 'dog', 'bird'],
                'anomaly_objects': ['motorcycle', 'truck', 'bus'],
                'behavior_rules': {
                    'person': {
                        'max_speed': 15,  # pixels per frame
                        'max_duration': 300,  # seconds
                        'restricted_areas': []
                    },
                    'bicycle': {
                        'max_speed': 25,
                        'max_duration': 180,
                        'restricted_areas': ['playground', 'picnic_area']
                    }
                }
            },
            'office': {
                'allowed_objects': ['person', 'car'],
                'anomaly_objects': ['bicycle', 'motorcycle', 'truck'],
                'behavior_rules': {
                    'person': {
                        'max_speed': 10,
                        'max_duration': 600,
                        'restricted_areas': ['server_room', 'parking_lot']
                    }
                }
            },
            'street': {
                'allowed_objects': ['person', 'car', 'truck', 'bus', 'motorcycle', 'bicycle'],
                'anomaly_objects': [],
                'behavior_rules': {
                    'person': {
                        'max_speed': 20,
                        'max_duration': 120,
                        'restricted_areas': ['roadway']
                    },
                    'bicycle': {
                        'max_speed': 30,
                        'max_duration': 60,
                        'restricted_areas': ['roadway']
                    }
                }
            },
            'shopping_mall': {
                'allowed_objects': ['person', 'car'],
                'anomaly_objects': ['bicycle', 'motorcycle', 'truck'],
                'behavior_rules': {
                    'person': {
                        'max_speed': 12,
                        'max_duration': 900,
                        'restricted_areas': ['parking_lot']
                    }
                }
            }
        }
        
        # Default context (can be set dynamically)
        self.current_context = 'park'
        
        # Color scheme for different object types
        self.object_colors = {
            'person': (0, 255, 0),      # Green
            'bicycle': (255, 0, 0),     # Blue
            'car': (0, 0, 255),         # Red
            'motorcycle': (255, 255, 0), # Cyan
            'truck': (255, 0, 255),     # Magenta
            'bus': (0, 255, 255),       # Yellow
            'anomaly': (0, 0, 0)        # Black (for anomalies)
        }
        
        # Alert thresholds
        self.alert_thresholds = {
            'confidence': 0.7,
            'duration': 30,  # seconds
            'speed': 20,     # pixels per frame
            'crowding': 5    # objects in same area
        }
    
    def set_context(self, context: str):
        """Set the current surveillance context (park, office, street, etc.)"""
        if context in self.anomaly_rules:
            self.current_context = context
            print(f"Context set to: {context}")
        else:
            print(f"Unknown context: {context}. Using default: park")
            self.current_context = 'park'
    
    def analyze_video_realtime(self, video_path: str, context: str = None, 
                              save_annotated: bool = True) -> Dict[str, Any]:
        """
        Analyze video in real-time with object detection, marking, and anomaly detection
        
        Args:
            video_path: Path to input video
            context: Surveillance context (park, office, street, etc.)
            save_annotated: Whether to save annotated video
            
        Returns:
            Analysis results with annotated video path
        """
        start_time = time.time()
        
        if context:
            self.set_context(context)
        
        print(f"Starting real-time video analysis: {video_path}")
        print(f"Context: {self.current_context}")
        
        # Load video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return {'error': 'Could not open video'}
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0
        
        video_info = {
            'fps': fps,
            'width': width,
            'height': height,
            'total_frames': total_frames,
            'duration': duration,
            'path': video_path,
            'context': self.current_context
        }
        
        self.analysis_results['video_info'] = video_info
        
        # Setup video writer for annotated output
        annotated_video_path = None
        if save_annotated:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            video_name = os.path.splitext(os.path.basename(video_path))[0]
            annotated_video_path = os.path.join(
                config.OUTPUT_DIR, 
                f"annotated_{video_name}_{context}_{timestamp}.mp4"
            )
            
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(annotated_video_path, fourcc, fps, (width, height))
        
        # Processing variables
        frame_count = 0
        object_tracks = defaultdict(list)
        frame_detections = {}
        anomalies = []
        
        print("Starting real-time analysis...")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process every frame for real-time detection
            if frame_count % max(1, fps // 30) == 0:  # Process at 30 FPS max
                
                # Detect objects in current frame
                detections = self.object_detector.detect_objects(frame)
                
                # Add frame information
                for detection in detections:
                    detection['frame_number'] = frame_count
                    detection['timestamp'] = frame_count / fps
                
                frame_detections[frame_count] = detections
                
                # Track objects across frames
                self._update_object_tracks(object_tracks, detections, frame_count)
                
                # Detect anomalies in current frame
                frame_anomalies = self._detect_frame_anomalies(
                    detections, object_tracks, frame_count
                )
                anomalies.extend(frame_anomalies)
                
                # Annotate frame with detections and anomalies
                annotated_frame = self._annotate_frame(
                    frame, detections, frame_anomalies, frame_count
                )
                
                # Save annotated frame
                if save_annotated:
                    out.write(annotated_frame)
                
                # Send real-time alerts
                for anomaly in frame_anomalies:
                    self._send_realtime_alert(anomaly, frame_count, fps)
                
                # Progress update
                if frame_count % 100 == 0:
                    print(f"Processed {frame_count}/{total_frames} frames")
            
            frame_count += 1
        
        # Cleanup
        cap.release()
        if save_annotated:
            out.release()
            print(f"Annotated video saved to: {annotated_video_path}")
        
        # Generate final analysis results
        processing_time = time.time() - start_time
        statistics = self._generate_statistics(frame_detections, object_tracks, anomalies)
        
        self.analysis_results.update({
            'object_tracks': dict(object_tracks),
            'frame_detections': frame_detections,
            'anomalies': anomalies,
            'statistics': statistics,
            'processing_time': processing_time,
            'annotated_video_path': annotated_video_path
        })
        
        print(f"Real-time analysis complete in {processing_time:.2f} seconds")
        print(f"Detected {len(anomalies)} anomalies")
        print(f"Tracked {len(object_tracks)} objects")
        
        return self.analysis_results
    
    def _update_object_tracks(self, object_tracks: Dict, detections: List[Dict], frame_num: int):
        """Update object tracking across frames"""
        for detection in detections:
            best_track_id = None
            min_distance = float('inf')
            
            # Find best matching track
            for track_id, track in object_tracks.items():
                if not track:
                    continue
                
                last_detection = track[-1]
                
                # Calculate distance between centers
                curr_center = self._get_bbox_center(detection['bbox'])
                last_center = self._get_bbox_center(last_detection['bbox'])
                distance = np.linalg.norm(np.array(curr_center) - np.array(last_center))
                
                # Check if same class and reasonable distance
                if (detection['class_name'] == last_detection['class_name'] and 
                    distance < 150):  # Max 150 pixels between frames
                    
                    if distance < min_distance:
                        min_distance = distance
                        best_track_id = track_id
            
            if best_track_id is not None:
                # Add to existing track
                object_tracks[best_track_id].append(detection)
            else:
                # Create new track
                track_id = f"track_{len(object_tracks)}"
                object_tracks[track_id].append(detection)
    
    def _detect_frame_anomalies(self, detections: List[Dict], 
                               object_tracks: Dict, frame_num: int) -> List[Dict]:
        """Detect anomalies in current frame based on context and rules"""
        anomalies = []
        context_rules = self.anomaly_rules[self.current_context]
        
        for detection in detections:
            object_class = detection['class_name']
            bbox = detection['bbox']
            confidence = detection['confidence']
            
            # Check if object is allowed in current context
            if object_class in context_rules['anomaly_objects']:
                anomalies.append({
                    'type': 'forbidden_object',
                    'object_class': object_class,
                    'confidence': confidence,
                    'frame_number': frame_num,
                    'bbox': bbox,
                    'description': f"Forbidden object '{object_class}' detected in {self.current_context}",
                    'severity': 'high'
                })
                continue
            
            # Check behavior rules for allowed objects
            if object_class in context_rules['behavior_rules']:
                behavior_rules = context_rules['behavior_rules'][object_class]
                
                # Find object track for behavior analysis
                object_track = self._find_object_track(object_tracks, detection)
                
                if object_track:
                    # Check speed violations
                    speed = self._calculate_object_speed(object_track)
                    if speed > behavior_rules['max_speed']:
                        anomalies.append({
                            'type': 'speed_violation',
                            'object_class': object_class,
                            'confidence': confidence,
                            'frame_number': frame_num,
                            'bbox': bbox,
                            'description': f"Object '{object_class}' moving too fast: {speed:.1f} px/frame",
                            'severity': 'medium',
                            'speed': speed,
                            'max_allowed': behavior_rules['max_speed']
                        })
                    
                    # Check duration violations
                    duration = len(object_track) / 30  # Assuming 30 FPS
                    if duration > behavior_rules['max_duration']:
                        anomalies.append({
                            'type': 'duration_violation',
                            'object_class': object_class,
                            'confidence': confidence,
                            'frame_number': frame_num,
                            'bbox': bbox,
                            'description': f"Object '{object_class}' present too long: {duration:.1f}s",
                            'severity': 'medium',
                            'duration': duration,
                            'max_allowed': behavior_rules['max_duration']
                        })
        
        # Detect crowding
        person_detections = [d for d in detections if d['class_name'] == 'person']
        if len(person_detections) >= self.alert_thresholds['crowding']:
            crowding_score = self._calculate_crowding_score(person_detections)
            if crowding_score > 0.7:
                anomalies.append({
                    'type': 'crowding',
                    'object_class': 'person',
                    'confidence': crowding_score,
                    'frame_number': frame_num,
                    'bbox': self._get_crowd_bbox(person_detections),
                    'description': f"Crowding detected: {len(person_detections)} people",
                    'severity': 'medium',
                    'person_count': len(person_detections),
                    'crowding_score': crowding_score
                })
        
        return anomalies
    
    def _find_object_track(self, object_tracks: Dict, detection: Dict) -> Optional[List[Dict]]:
        """Find the track for a specific detection"""
        for track in object_tracks.values():
            if track and track[-1]['bbox'] == detection['bbox']:
                return track
        return None
    
    def _calculate_object_speed(self, track: List[Dict]) -> float:
        """Calculate object speed in pixels per frame"""
        if len(track) < 2:
            return 0.0
        
        # Calculate average speed over last few frames
        speeds = []
        for i in range(1, min(len(track), 5)):
            prev_center = self._get_bbox_center(track[i-1]['bbox'])
            curr_center = self._get_bbox_center(track[i]['bbox'])
            distance = np.linalg.norm(np.array(curr_center) - np.array(prev_center))
            speeds.append(distance)
        
        return np.mean(speeds) if speeds else 0.0
    
    def _calculate_crowding_score(self, person_detections: List[Dict]) -> float:
        """Calculate crowding score based on proximity"""
        if len(person_detections) < 2:
            return 0.0
        
        total_proximity = 0
        pair_count = 0
        
        for i in range(len(person_detections)):
            for j in range(i + 1, len(person_detections)):
                center1 = self._get_bbox_center(person_detections[i]['bbox'])
                center2 = self._get_bbox_center(person_detections[j]['bbox'])
                
                distance = np.linalg.norm(np.array(center1) - np.array(center2))
                
                # Normalize distance (closer = higher score)
                proximity = max(0, 1 - (distance / 200))  # 200 pixels threshold
                total_proximity += proximity
                pair_count += 1
        
        return total_proximity / pair_count if pair_count > 0 else 0.0
    
    def _get_crowd_bbox(self, person_detections: List[Dict]) -> List[int]:
        """Get bounding box encompassing all people in crowd"""
        if not person_detections:
            return [0, 0, 0, 0]
        
        x_coords = []
        y_coords = []
        
        for detection in person_detections:
            bbox = detection['bbox']
            x_coords.extend([bbox[0], bbox[2]])
            y_coords.extend([bbox[1], bbox[3]])
        
        return [min(x_coords), min(y_coords), max(x_coords), max(y_coords)]
    
    def _annotate_frame(self, frame: np.ndarray, detections: List[Dict], 
                        anomalies: List[Dict], frame_num: int) -> np.ndarray:
        """Annotate frame with object detections and anomalies"""
        annotated_frame = frame.copy()
        
        # Draw object detections
        for detection in detections:
            bbox = detection['bbox']
            class_name = detection['class_name']
            confidence = detection['confidence']
            
            # Get color for object type
            color = self.object_colors.get(class_name, (128, 128, 128))
            
            # Draw bounding box
            cv2.rectangle(annotated_frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
            
            # Draw label
            label = f"{class_name} {confidence:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            
            # Draw label background
            cv2.rectangle(annotated_frame, 
                         (bbox[0], bbox[1] - label_size[1] - 10),
                         (bbox[0] + label_size[0], bbox[1]),
                         color, -1)
            
            # Draw label text
            cv2.putText(annotated_frame, label, 
                       (bbox[0], bbox[1] - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Draw anomalies with special highlighting
        for anomaly in anomalies:
            bbox = anomaly['bbox']
            anomaly_type = anomaly['type']
            severity = anomaly.get('severity', 'medium')
            
            # Color based on severity
            if severity == 'high':
                color = (0, 0, 255)  # Red
                thickness = 4
            elif severity == 'medium':
                color = (0, 165, 255)  # Orange
                thickness = 3
            else:
                color = (0, 255, 255)  # Yellow
                thickness = 2
            
            # Draw anomaly bounding box
            cv2.rectangle(annotated_frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, thickness)
            
            # Draw anomaly label
            label = f"ANOMALY: {anomaly_type}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
            
            # Draw label background
            cv2.rectangle(annotated_frame, 
                         (bbox[0], bbox[1] - label_size[1] - 10),
                         (bbox[0] + label_size[0], bbox[1]),
                         color, -1)
            
            # Draw label text
            cv2.putText(annotated_frame, label, 
                       (bbox[0], bbox[1] - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Add frame information
        info_text = f"Frame: {frame_num} | Context: {self.current_context} | Objects: {len(detections)} | Anomalies: {len(anomalies)}"
        cv2.putText(annotated_frame, info_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return annotated_frame
    
    def _send_realtime_alert(self, anomaly: Dict, frame_num: int, fps: int):
        """Send real-time alert for detected anomaly"""
        alert = {
            'id': f"alert_{frame_num}_{int(time.time())}",
            'type': anomaly['type'],
            'description': anomaly['description'],
            'confidence': anomaly.get('confidence', 0.8),
            'timestamp': datetime.now().isoformat(),
            'frame_number': frame_num,
            'bbox': anomaly['bbox'],
            'object_class': anomaly.get('object_class', 'unknown'),
            'severity': anomaly.get('severity', 'medium'),
            'context': self.current_context,
            'status': 'active'
        }
        
        # Add to alert queue for dashboard
        try:
            self.alert_queue.put_nowait(alert)
        except queue.Full:
            # Remove oldest alert if queue is full
            try:
                self.alert_queue.get_nowait()
                self.alert_queue.put_nowait(alert)
            except:
                pass
        
        print(f"ALERT: {anomaly['type']} - {anomaly['description']}")
    
    def _generate_statistics(self, frame_detections: Dict, object_tracks: Dict, 
                           anomalies: List[Dict]) -> Dict[str, Any]:
        """Generate comprehensive statistics"""
        total_frames = len(frame_detections)
        total_detections = sum(len(detections) for detections in frame_detections.values())
        
        # Object class statistics
        class_counts = defaultdict(int)
        for detections in frame_detections.values():
            for detection in detections:
                class_counts[detection['class_name']] += 1
        
        # Anomaly statistics
        anomaly_types = defaultdict(int)
        for anomaly in anomalies:
            anomaly_types[anomaly['type']] += 1
        
        # Severity statistics
        severity_counts = defaultdict(int)
        for anomaly in anomalies:
            severity_counts[anomaly.get('severity', 'medium')] += 1
        
        return {
            'total_frames': total_frames,
            'total_detections': total_detections,
            'avg_detections_per_frame': total_detections / total_frames if total_frames > 0 else 0,
            'object_classes': dict(class_counts),
            'total_tracks': len(object_tracks),
            'total_anomalies': len(anomalies),
            'anomaly_types': dict(anomaly_types),
            'severity_distribution': dict(severity_counts),
            'context': self.current_context
        }
    
    def _get_bbox_center(self, bbox: List[int]) -> Tuple[int, int]:
        """Get center point of bounding box"""
        center_x = (bbox[0] + bbox[2]) // 2
        center_y = (bbox[1] + bbox[3]) // 2
        return (center_x, center_y)
    
    def get_realtime_alerts(self) -> List[Dict]:
        """Get current real-time alerts"""
        alerts = []
        while not self.alert_queue.empty():
            try:
                alert = self.alert_queue.get_nowait()
                alerts.append(alert)
            except queue.Empty:
                break
        return alerts
    
    def get_analysis_summary(self) -> Dict[str, Any]:
        """Get summary of analysis results"""
        if not self.analysis_results.get('anomalies'):
            return {'status': 'No analysis performed'}
        
        anomalies = self.analysis_results['anomalies']
        statistics = self.analysis_results.get('statistics', {})
        
        # Categorize anomalies by severity
        high_severity = [a for a in anomalies if a.get('severity') == 'high']
        medium_severity = [a for a in anomalies if a.get('severity') == 'medium']
        low_severity = [a for a in anomalies if a.get('severity') == 'low']
        
        return {
            'status': 'Analysis complete',
            'context': self.current_context,
            'total_anomalies': len(anomalies),
            'high_severity': len(high_severity),
            'medium_severity': len(medium_severity),
            'low_severity': len(low_severity),
            'most_common_anomalies': statistics.get('anomaly_types', {}),
            'processing_time': self.analysis_results.get('processing_time', 0),
            'annotated_video_path': self.analysis_results.get('annotated_video_path'),
            'video_info': self.analysis_results.get('video_info', {})
        }

if __name__ == "__main__":
    # Test the real-time video analyzer
    print("Testing Real-Time Video Analyzer...")
    
    analyzer = RealTimeVideoAnalyzer()
    
    # Test with a sample video if available
    sample_video = "output/sample_video.mp4"
    if os.path.exists(sample_video):
        print(f"Testing with sample video: {sample_video}")
        results = analyzer.analyze_video_realtime(sample_video, context='park')
        summary = analyzer.get_analysis_summary()
        print("Analysis Summary:", json.dumps(summary, indent=2))
    else:
        print("No sample video found. Real-time video analyzer is ready for use!")
        print("Use analyzer.analyze_video_realtime(video_path, context) to analyze videos.") 