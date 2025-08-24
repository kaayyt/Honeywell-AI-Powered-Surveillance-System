"""
Real-time Video Anomaly Detection Inference
Processes video streams and detects anomalies using trained models
"""
import cv2
import numpy as np
import torch
import time
import argparse
import os
from typing import List, Dict, Optional, Tuple
import config
from object_detector import ObjectDetector, VideoProcessor
from anomaly_detector import AnomalyDetector
import json
from datetime import datetime

class RealTimeAnomalyDetector:
    """Real-time anomaly detection for video streams"""
    
    def __init__(self, model_path: str = None, model_type: str = 'lstm'):
        """
        Initialize real-time anomaly detector
        
        Args:
            model_path: Path to trained model checkpoint
            model_type: Type of model ('lstm' or 'conv_lstm')
        """
        self.model_type = model_type
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize object detector
        print("Initializing object detector...")
        self.object_detector = ObjectDetector()
        
        # Initialize anomaly detector
        print("Initializing anomaly detector...")
        if model_path and os.path.exists(model_path):
            self.anomaly_detector = AnomalyDetector(model_type=model_type)
            if self.anomaly_detector.load_checkpoint(model_path):
                print(f"Model loaded successfully from {model_path}")
            else:
                print("Failed to load model, using default initialization")
                self.anomaly_detector = None
        else:
            print("No model path provided, anomaly detection will be limited")
            self.anomaly_detector = None
        
        # Frame buffer for temporal analysis
        self.frame_buffer = []
        self.buffer_size = config.SEQUENCE_LENGTH
        
        # Detection history
        self.detection_history = []
        self.anomaly_scores = []
        
        # Alert thresholds
        self.anomaly_threshold = config.ANOMALY_THRESHOLD
        self.object_threshold = 5  # Minimum objects for anomaly
        
        # Performance metrics
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.current_fps = 0
        
    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """
        Process a single frame for anomaly detection
        
        Args:
            frame: Input frame
            
        Returns:
            Tuple of (processed_frame, detection_results)
        """
        # Update FPS counter
        self.fps_counter += 1
        if time.time() - self.fps_start_time >= 1.0:
            self.current_fps = self.fps_counter
            self.fps_counter = 0
            self.fps_start_time = time.time()
        
        # Detect objects
        detections = self.object_detector.detect_objects(frame)
        
        # Add frame to buffer
        self.frame_buffer.append(frame.copy())
        if len(self.frame_buffer) > self.buffer_size:
            self.frame_buffer.pop(0)
        
        # Analyze for anomalies
        anomaly_info = self._detect_anomalies(frame, detections)
        
        # Draw detections and annotations
        processed_frame = self._draw_annotations(frame, detections, anomaly_info)
        
        # Store detection results
        detection_results = {
            'timestamp': datetime.now().isoformat(),
            'detections': detections,
            'anomaly_info': anomaly_info,
            'fps': self.current_fps,
            'frame_count': len(self.detection_history)
        }
        
        self.detection_history.append(detection_results)
        
        return processed_frame, detection_results
    
    def _detect_anomalies(self, frame: np.ndarray, detections: List[Dict]) -> Dict:
        """Detect anomalies in the current frame"""
        anomaly_info = {
            'is_anomaly': False,
            'anomaly_type': None,
            'confidence': 0.0,
            'description': '',
            'score': 0.0
        }
        
        # Rule-based anomaly detection
        if len(detections) > self.object_threshold:
            anomaly_info['is_anomaly'] = True
            anomaly_info['anomaly_type'] = 'high_activity'
            anomaly_info['confidence'] = min(0.9, len(detections) / 10.0)
            anomaly_info['description'] = f'High activity detected: {len(detections)} objects'
            anomaly_info['score'] = len(detections) / 10.0
        
        # Check for unusual object patterns
        person_count = sum(1 for d in detections if d['class_name'] == 'person')
        vehicle_count = sum(1 for d in detections if d['class_name'] in ['car', 'truck', 'bus'])
        
        if person_count > 5 and vehicle_count > 3:
            anomaly_info['is_anomaly'] = True
            anomaly_info['anomaly_type'] = 'crowded_scene'
            anomaly_info['confidence'] = 0.8
            anomaly_info['description'] = 'Crowded scene with multiple people and vehicles'
            anomaly_info['score'] = 0.8
        
        # Model-based anomaly detection (if available)
        if self.anomaly_detector and len(self.frame_buffer) >= self.buffer_size:
            try:
                # Prepare input for model
                if self.model_type == 'lstm':
                    # Extract motion features
                    motion_features = self._extract_motion_features()
                    if motion_features is not None:
                        # Convert to tensor and add batch dimension
                        input_tensor = torch.FloatTensor(motion_features).unsqueeze(0).to(self.device)
                        
                        # Get reconstruction error
                        with torch.no_grad():
                            reconstruction_error = self.anomaly_detector.model.get_reconstruction_error(input_tensor)
                            anomaly_score = reconstruction_error.item()
                            
                            # Normalize score
                            normalized_score = min(1.0, anomaly_score / 0.1)  # Normalize to 0-1
                            
                            if normalized_score > self.anomaly_threshold:
                                anomaly_info['is_anomaly'] = True
                                anomaly_info['anomaly_type'] = 'behavioral_anomaly'
                                anomaly_info['confidence'] = normalized_score
                                anomaly_info['description'] = f'Behavioral anomaly detected (score: {normalized_score:.3f})'
                                anomaly_info['score'] = normalized_score
                
                elif self.model_type == 'conv_lstm':
                    # Prepare frame sequence for ConvLSTM
                    frame_sequence = []
                    for frame in self.frame_buffer:
                        # Resize and normalize
                        resized_frame = cv2.resize(frame, config.RESIZE_DIM)
                        gray_frame = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2GRAY)
                        normalized_frame = gray_frame.astype(np.float32) / 255.0
                        frame_sequence.append(normalized_frame)
                    
                    # Convert to tensor
                    input_tensor = torch.FloatTensor(frame_sequence).unsqueeze(0).unsqueeze(0).to(self.device)
                    
                    # Get reconstruction error
                    with torch.no_grad():
                        reconstructed, _ = self.anomaly_detector.model(input_tensor)
                        reconstruction_error = torch.nn.functional.mse_loss(reconstructed, input_tensor)
                        anomaly_score = reconstruction_error.item()
                        
                        # Normalize score
                        normalized_score = min(1.0, anomaly_score / 0.01)  # Adjust threshold
                        
                        if normalized_score > self.anomaly_threshold:
                            anomaly_info['is_anomaly'] = True
                            anomaly_info['anomaly_type'] = 'spatial_temporal_anomaly'
                            anomaly_info['confidence'] = normalized_score
                            anomaly_info['description'] = f'Spatial-temporal anomaly detected (score: {normalized_score:.3f})'
                            anomaly_info['score'] = normalized_score
                            
            except Exception as e:
                print(f"Error in model-based anomaly detection: {e}")
        
        # Store anomaly score
        self.anomaly_scores.append(anomaly_info['score'])
        if len(self.anomaly_scores) > 100:  # Keep last 100 scores
            self.anomaly_scores.pop(0)
        
        return anomaly_info
    
    def _extract_motion_features(self) -> Optional[np.ndarray]:
        """Extract motion features from frame buffer"""
        if len(self.frame_buffer) < 2:
            return None
        
        features = []
        for i in range(1, len(self.frame_buffer)):
            # Convert to grayscale
            prev_frame = cv2.cvtColor(self.frame_buffer[i-1], cv2.COLOR_BGR2GRAY)
            curr_frame = cv2.cvtColor(self.frame_buffer[i], cv2.COLOR_BGR2GRAY)
            
            # Calculate frame difference
            frame_diff = cv2.absdiff(prev_frame, curr_frame)
            
            # Extract global features
            mean_diff = np.mean(frame_diff)
            std_diff = np.std(frame_diff)
            max_diff = np.max(frame_diff)
            
            features.append([mean_diff, std_diff, max_diff])
        
        # Pad or truncate to sequence length
        if len(features) < self.buffer_size:
            # Pad with zeros
            padding = [[0, 0, 0]] * (self.buffer_size - len(features))
            features = padding + features
        else:
            # Truncate to sequence length
            features = features[-self.buffer_size:]
        
        return np.array(features)
    
    def _draw_annotations(self, frame: np.ndarray, detections: List[Dict], 
                          anomaly_info: Dict) -> np.ndarray:
        """Draw detections and anomaly information on frame"""
        annotated_frame = frame.copy()
        
        # Draw object detections
        for detection in detections:
            bbox = detection['bbox']
            class_name = detection['class_name']
            confidence = detection['confidence']
            
            # Draw bounding box
            color = (0, 255, 0) if not anomaly_info['is_anomaly'] else (0, 0, 255)
            cv2.rectangle(annotated_frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
            
            # Draw label
            label = f"{class_name}: {confidence:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            
            # Label background
            cv2.rectangle(annotated_frame, 
                         (bbox[0], bbox[1] - label_size[1] - 10),
                         (bbox[0] + label_size[0], bbox[1]),
                         color, -1)
            
            # Label text
            cv2.putText(annotated_frame, label, (bbox[0], bbox[1] - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        # Draw anomaly information
        if anomaly_info['is_anomaly']:
            # Anomaly alert box
            alert_text = f"ANOMALY: {anomaly_info['anomaly_type']}"
            cv2.rectangle(annotated_frame, (10, 10), (400, 80), (0, 0, 255), -1)
            cv2.putText(annotated_frame, alert_text, (20, 35),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(annotated_frame, f"Confidence: {anomaly_info['confidence']:.3f}", (20, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        # Draw FPS and frame count
        cv2.putText(annotated_frame, f"FPS: {self.current_fps}", (10, annotated_frame.shape[0] - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(annotated_frame, f"Frame: {len(self.detection_history)}", (10, annotated_frame.shape[0] - 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Draw anomaly score trend
        if len(self.anomaly_scores) > 1:
            self._draw_anomaly_trend(annotated_frame)
        
        return annotated_frame
    
    def _draw_anomaly_trend(self, frame: np.ndarray):
        """Draw anomaly score trend on frame"""
        if len(self.anomaly_scores) < 2:
            return
        
        # Create trend visualization
        trend_height = 60
        trend_width = 200
        trend_x = frame.shape[1] - trend_width - 10
        trend_y = frame.shape[0] - trend_height - 10
        
        # Draw background
        cv2.rectangle(frame, (trend_x, trend_y), (trend_x + trend_width, trend_y + trend_height), (0, 0, 0), -1)
        
        # Draw trend line
        points = []
        for i, score in enumerate(self.anomaly_scores[-50:]):  # Last 50 scores
            x = trend_x + int((i / 49) * trend_width)
            y = trend_y + trend_height - int(score * trend_height)
            points.append((x, y))
        
        if len(points) > 1:
            for i in range(1, len(points)):
                cv2.line(frame, points[i-1], points[i], (0, 255, 0), 2)
        
        # Draw threshold line
        threshold_y = trend_y + trend_height - int(self.anomaly_threshold * trend_height)
        cv2.line(frame, (trend_x, threshold_y), (trend_x + trend_width, threshold_y), (0, 0, 255), 1)
        
        # Draw label
        cv2.putText(frame, "Anomaly Trend", (trend_x, trend_y - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
    def process_video_file(self, video_path: str, output_path: str = None, 
                          save_frames: bool = False) -> List[Dict]:
        """Process a video file for anomaly detection"""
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
        
        # Setup video writer
        video_writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        all_results = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process frame
            processed_frame, detection_results = self.process_frame(frame)
            
            # Save frame if requested
            if save_frames and detection_results['anomaly_info']['is_anomaly']:
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
                frame_filename = f"anomaly_{timestamp}.jpg"
                frame_path = os.path.join(config.SCREENSHOTS_DIR, frame_filename)
                cv2.imwrite(frame_path, processed_frame)
                detection_results['screenshot_path'] = frame_path
            
            # Write to output video
            if video_writer:
                video_writer.write(processed_frame)
            
            all_results.append(detection_results)
            frame_count += 1
            
            # Progress update
            if frame_count % 100 == 0:
                print(f"Processed {frame_count}/{total_frames} frames")
        
        cap.release()
        if video_writer:
            video_writer.release()
        
        print(f"Video processing complete. Processed {len(all_results)} frames.")
        return all_results
    
    def process_webcam(self, camera_id: int = 0):
        """Process real-time webcam feed"""
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            print(f"Error opening camera {camera_id}")
            return
        
        print("Press 'q' to quit, 's' to save screenshot")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process frame
            processed_frame, detection_results = self.process_frame(frame)
            
            # Display frame
            cv2.imshow('Video Anomaly Detection', processed_frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                screenshot_path = os.path.join(config.SCREENSHOTS_DIR, f"screenshot_{timestamp}.jpg")
                cv2.imwrite(screenshot_path, processed_frame)
                print(f"Screenshot saved: {screenshot_path}")
        
        cap.release()
        cv2.destroyAllWindows()
    
    def get_statistics(self) -> Dict:
        """Get detection statistics"""
        if not self.detection_history:
            return {}
        
        total_frames = len(self.detection_history)
        anomaly_frames = sum(1 for r in self.detection_history if r['anomaly_info']['is_anomaly'])
        
        # Calculate average anomaly score
        avg_anomaly_score = np.mean(self.anomaly_scores) if self.anomaly_scores else 0
        
        # Get detection counts by class
        class_counts = {}
        for result in self.detection_history:
            for detection in result['detections']:
                class_name = detection['class_name']
                class_counts[class_name] = class_counts.get(class_name, 0) + 1
        
        return {
            'total_frames': total_frames,
            'anomaly_frames': anomaly_frames,
            'anomaly_rate': anomaly_frames / total_frames if total_frames > 0 else 0,
            'avg_anomaly_score': avg_anomaly_score,
            'class_distribution': class_counts,
            'avg_fps': np.mean([r['fps'] for r in self.detection_history if r['fps'] > 0])
        }

def main():
    parser = argparse.ArgumentParser(description='Real-time Video Anomaly Detection')
    parser.add_argument('--input', type=str, help='Input video file path')
    parser.add_argument('--output', type=str, help='Output video file path')
    parser.add_argument('--model', type=str, help='Path to trained model checkpoint')
    parser.add_argument('--model_type', type=str, default='lstm', choices=['lstm', 'conv_lstm'],
                       help='Type of model to use')
    parser.add_argument('--webcam', action='store_true', help='Use webcam input')
    parser.add_argument('--camera_id', type=int, default=0, help='Camera ID for webcam')
    parser.add_argument('--save_frames', action='store_true', help='Save anomalous frames')
    
    args = parser.parse_args()
    
    # Initialize detector
    detector = RealTimeAnomalyDetector(args.model, args.model_type)
    
    if args.webcam:
        # Process webcam feed
        detector.process_webcam(args.camera_id)
    elif args.input:
        # Process video file
        results = detector.process_video_file(args.input, args.output, args.save_frames)
        
        # Print statistics
        stats = detector.get_statistics()
        print("\nDetection Statistics:")
        print(f"Total frames: {stats['total_frames']}")
        print(f"Anomaly frames: {stats['anomaly_frames']}")
        print(f"Anomaly rate: {stats['anomaly_rate']:.2%}")
        print(f"Average anomaly score: {stats['avg_anomaly_score']:.3f}")
        print(f"Average FPS: {stats['avg_fps']:.1f}")
        
        # Save results
        results_file = os.path.join(config.OUTPUT_DIR, f"inference_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to: {results_file}")
    else:
        print("Please specify either --input for video file or --webcam for live feed")

if __name__ == "__main__":
    main() 