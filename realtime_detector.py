"""
Real-Time Anomaly Detection System
Processes live video streams and detects anomalies in real-time
"""
import cv2
import torch
import numpy as np
import threading
import time
import queue
from datetime import datetime
from typing import Optional, Dict, List, Tuple
import config
from anomaly_detector import AnomalyDetector
from object_detector import ObjectDetector
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RealTimeAnomalyDetector:
    """Real-time anomaly detection for live video streams"""
    
    def __init__(self, model_path: str = None, camera_source: int = 0):
        """
        Initialize real-time detector
        
        Args:
            model_path: Path to trained anomaly detection model
            camera_source: Camera source (0 for default webcam, or IP camera URL)
        """
        self.camera_source = camera_source
        self.is_running = False
        self.frame_queue = queue.Queue(maxsize=100)  # Frame buffer
        self.result_queue = queue.Queue(maxsize=50)  # Result buffer
        
        # Initialize models
        self.anomaly_detector = None
        self.object_detector = ObjectDetector()
        
        # Load anomaly detection model if available
        if model_path and os.path.exists(model_path):
            try:
                self.anomaly_detector = AnomalyDetector(model_type='lstm')
                self.anomaly_detector.load_checkpoint(model_path)
                logger.info(f"Loaded anomaly detection model from {model_path}")
            except Exception as e:
                logger.error(f"Failed to load anomaly detection model: {e}")
        else:
            logger.warning("No anomaly detection model loaded - using object detection only")
        
        # Processing parameters
        self.frame_skip = 2  # Process every Nth frame for performance
        self.sequence_length = 30  # Frames for anomaly detection
        self.frame_buffer = []  # Buffer for temporal analysis
        self.alert_cooldown = 5.0  # Seconds between similar alerts
        self.last_alert_time = {}  # Track last alert time per type
        
        # Performance metrics
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.current_fps = 0
        
        # Alert callback
        self.alert_callback = None
        
    def set_alert_callback(self, callback_func):
        """Set callback function for alerts"""
        self.alert_callback = callback_func
    
    def start_detection(self):
        """Start real-time anomaly detection"""
        if self.is_running:
            logger.warning("Detection already running")
            return
        
        self.is_running = True
        
        # Start video capture thread
        self.capture_thread = threading.Thread(target=self._capture_frames, daemon=True)
        self.capture_thread.start()
        
        # Start processing thread
        self.processing_thread = threading.Thread(target=self._process_frames, daemon=True)
        self.processing_thread.start()
        
        logger.info("Real-time anomaly detection started")
    
    def stop_detection(self):
        """Stop real-time anomaly detection"""
        self.is_running = False
        
        # Wait for threads to finish
        if hasattr(self, 'capture_thread'):
            self.capture_thread.join(timeout=2.0)
        if hasattr(self, 'processing_thread'):
            self.processing_thread.join(timeout=2.0)
        
        logger.info("Real-time anomaly detection stopped")
    
    def _capture_frames(self):
        """Capture frames from camera source"""
        cap = None
        retry_count = 0
        max_retries = 3
        
        while self.is_running and retry_count < max_retries:
            try:
                cap = cv2.VideoCapture(self.camera_source)
                
                if not cap.isOpened():
                    logger.error(f"Failed to open camera source: {self.camera_source}")
                    retry_count += 1
                    time.sleep(2)
                    continue
                
                # Set camera properties for better performance
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_FPS, 30)
                
                logger.info(f"Camera {self.camera_source} opened successfully")
                break
                
            except Exception as e:
                logger.error(f"Error opening camera: {e}")
                retry_count += 1
                time.sleep(2)
        
        if not cap or not cap.isOpened():
            logger.error("Failed to open camera after all retries")
            return
        
        frame_count = 0
        
        try:
            while self.is_running:
                ret, frame = cap.read()
                if not ret:
                    logger.warning("Failed to read frame from camera")
                    time.sleep(0.1)
                    continue
                
                # Resize frame for processing
                frame = cv2.resize(frame, config.RESIZE_DIM)
                
                # Add frame to queue (non-blocking)
                try:
                    if not self.frame_queue.full():
                        self.frame_queue.put_nowait({
                            'frame': frame,
                            'timestamp': time.time(),
                            'frame_number': frame_count
                        })
                    else:
                        # Remove oldest frame if queue is full
                        try:
                            self.frame_queue.get_nowait()
                            self.frame_queue.put_nowait({
                                'frame': frame,
                                'timestamp': time.time(),
                                'frame_number': frame_count
                            })
                        except queue.Empty:
                            pass
                except queue.Full:
                    pass
                
                frame_count += 1
                
                # Calculate FPS
                self.fps_counter += 1
                if time.time() - self.fps_start_time >= 1.0:
                    self.current_fps = self.fps_counter
                    self.fps_counter = 0
                    self.fps_start_time = time.time()
                
                # Small delay to prevent overwhelming the system
                time.sleep(0.01)
                
        except Exception as e:
            logger.error(f"Error in frame capture: {e}")
        finally:
            cap.release()
            logger.info("Frame capture stopped")
    
    def _process_frames(self):
        """Process frames for anomaly detection"""
        while self.is_running:
            try:
                # Get frame from queue with timeout
                frame_data = self.frame_queue.get(timeout=0.1)
                frame = frame_data['frame']
                timestamp = frame_data['timestamp']
                frame_number = frame_data['frame_number']
                
                # Process every Nth frame for performance
                if frame_number % self.frame_skip != 0:
                    continue
                
                # Add frame to buffer for temporal analysis
                self.frame_buffer.append({
                    'frame': frame,
                    'timestamp': timestamp,
                    'frame_number': frame_number
                })
                
                # Keep only recent frames
                if len(self.frame_buffer) > self.sequence_length:
                    self.frame_buffer.pop(0)
                
                # Perform detection
                results = self._detect_anomalies(frame, frame_data)
                
                # Add results to queue
                if results and not self.result_queue.full():
                    self.result_queue.put_nowait(results)
                
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Error processing frame: {e}")
                time.sleep(0.1)
    
    def _detect_anomalies(self, frame: np.ndarray, frame_data: Dict) -> Optional[Dict]:
        """Detect anomalies in a single frame"""
        results = {
            'frame_number': frame_data['frame_number'],
            'timestamp': frame_data['timestamp'],
            'anomalies': [],
            'objects': [],
            'processing_time': 0
        }
        
        start_time = time.time()
        
        try:
            # Object detection
            detections = self.object_detector.detect_objects(frame)
            results['objects'] = detections
            
            # Anomaly detection if model is available
            if self.anomaly_detector and len(self.frame_buffer) >= self.sequence_length:
                anomaly_score = self._detect_temporal_anomaly()
                if anomaly_score > config.ANOMALY_THRESHOLD:
                    results['anomalies'].append({
                        'type': 'temporal_anomaly',
                        'confidence': anomaly_score,
                        'description': f'Temporal anomaly detected (score: {anomaly_score:.3f})'
                    })
            
            # Behavioral anomaly detection
            behavioral_anomalies = self._detect_behavioral_anomalies(detections, frame_data)
            results['anomalies'].extend(behavioral_anomalies)
            
            # Motion-based anomaly detection
            motion_anomalies = self._detect_motion_anomalies()
            results['anomalies'].extend(motion_anomalies)
            
            # Generate alerts for detected anomalies
            if results['anomalies']:
                self._generate_alerts(results['anomalies'], frame_data)
            
        except Exception as e:
            logger.error(f"Error in anomaly detection: {e}")
        
        results['processing_time'] = time.time() - start_time
        return results
    
    def _detect_temporal_anomaly(self) -> float:
        """Detect temporal anomalies using the trained model"""
        try:
            if not self.anomaly_detector or len(self.frame_buffer) < self.sequence_length:
                return 0.0
            
            # Extract motion features from frame buffer
            frames = [data['frame'] for data in self.frame_buffer[-self.sequence_length:]]
            
            # Convert frames to tensor format expected by the model
            if self.anomaly_detector.model_type == 'lstm':
                # Extract motion features for LSTM model
                motion_features = self._extract_motion_features_lstm(frames)
                motion_tensor = torch.tensor(motion_features, dtype=torch.float32).unsqueeze(0)
                
                # Get reconstruction error
                with torch.no_grad():
                    anomaly_score = self.anomaly_detector.model.get_reconstruction_error(motion_tensor)
                    return anomaly_score.item()
            
            elif self.anomaly_detector.model_type == 'conv_lstm':
                # Convert frames to tensor for ConvLSTM model
                frame_tensor = self._frames_to_tensor(frames)
                
                with torch.no_grad():
                    reconstructed, _ = self.anomaly_detector.model(frame_tensor)
                    error = torch.nn.functional.mse_loss(reconstructed, frame_tensor, reduction='none')
                    anomaly_score = error.mean().item()
                    return anomaly_score
            
        except Exception as e:
            logger.error(f"Error in temporal anomaly detection: {e}")
            return 0.0
        
        return 0.0
    
    def _extract_motion_features_lstm(self, frames: List[np.ndarray]) -> np.ndarray:
        """Extract motion features for LSTM model"""
        features = []
        
        for i in range(1, len(frames)):
            # Calculate frame difference
            diff = cv2.absdiff(frames[i], frames[i-1])
            
            # Convert to grayscale if needed
            if len(diff.shape) == 3:
                diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
            
            # Extract motion features
            mean_motion = np.mean(diff)
            std_motion = np.std(diff)
            abs_motion = np.mean(np.abs(diff))
            
            features.append([mean_motion, std_motion, abs_motion])
        
        # Pad or truncate to sequence length
        if len(features) < self.sequence_length:
            padding = [[0, 0, 0]] * (self.sequence_length - len(features))
            features.extend(padding)
        else:
            features = features[:self.sequence_length]
        
        return np.array(features)
    
    def _frames_to_tensor(self, frames: List[np.ndarray]) -> torch.Tensor:
        """Convert frames to tensor for ConvLSTM model"""
        # Convert frames to grayscale and normalize
        processed_frames = []
        for frame in frames:
            if len(frame.shape) == 3:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            else:
                gray = frame
            
            # Normalize to [0, 1]
            normalized = gray.astype(np.float32) / 255.0
            processed_frames.append(normalized)
        
        # Stack frames and add batch dimension
        frame_tensor = torch.tensor(processed_frames, dtype=torch.float32)
        frame_tensor = frame_tensor.unsqueeze(0)  # Add batch dimension
        
        return frame_tensor
    
    def _detect_behavioral_anomalies(self, detections: List[Dict], frame_data: Dict) -> List[Dict]:
        """Detect behavioral anomalies based on object detections"""
        anomalies = []
        
        try:
            # High activity detection
            if len(detections) > 5:  # Threshold for high activity
                anomalies.append({
                    'type': 'high_activity',
                    'confidence': min(0.8, len(detections) / 10),
                    'description': f'High activity detected: {len(detections)} objects'
                })
            
            # Unusual object combinations
            object_types = [det['class_name'] for det in detections]
            if 'person' in object_types and len([obj for obj in object_types if obj == 'person']) > 3:
                anomalies.append({
                    'type': 'crowding',
                    'confidence': 0.7,
                    'description': 'Multiple people detected in close proximity'
                })
            
            # Suspicious object detection
            suspicious_objects = ['knife', 'gun', 'weapon']
            for det in detections:
                if det['class_name'] in suspicious_objects and det['confidence'] > 0.8:
                    anomalies.append({
                        'type': 'suspicious_object',
                        'confidence': det['confidence'],
                        'description': f'Suspicious object detected: {det["class_name"]}'
                    })
            
        except Exception as e:
            logger.error(f"Error in behavioral anomaly detection: {e}")
        
        return anomalies
    
    def _detect_motion_anomalies(self) -> List[Dict]:
        """Detect motion-based anomalies"""
        anomalies = []
        
        try:
            if len(self.frame_buffer) < 10:
                return anomalies
            
            # Calculate motion intensity over recent frames
            motion_scores = []
            for i in range(1, len(self.frame_buffer)):
                prev_frame = self.frame_buffer[i-1]['frame']
                curr_frame = self.frame_buffer[i]['frame']
                
                # Convert to grayscale
                if len(prev_frame.shape) == 3:
                    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
                    curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
                else:
                    prev_gray = prev_frame
                    curr_gray = curr_frame
                
                # Calculate motion
                diff = cv2.absdiff(prev_gray, curr_gray)
                motion_score = np.mean(diff)
                motion_scores.append(motion_score)
            
            if motion_scores:
                avg_motion = np.mean(motion_scores)
                motion_variance = np.var(motion_scores)
                
                # Sudden motion change
                if motion_variance > 1000:  # Threshold for motion variance
                    anomalies.append({
                        'type': 'sudden_motion',
                        'confidence': min(0.8, motion_variance / 2000),
                        'description': f'Sudden motion change detected (variance: {motion_variance:.1f})'
                    })
                
                # Unusual motion pattern
                if avg_motion > 50:  # High motion threshold
                    anomalies.append({
                        'type': 'high_motion',
                        'confidence': min(0.7, avg_motion / 100),
                        'description': f'Unusually high motion detected (avg: {avg_motion:.1f})'
                    })
        
        except Exception as e:
            logger.error(f"Error in motion anomaly detection: {e}")
        
        return anomalies
    
    def _generate_alerts(self, anomalies: List[Dict], frame_data: Dict):
        """Generate alerts for detected anomalies"""
        current_time = time.time()
        
        for anomaly in anomalies:
            anomaly_type = anomaly['type']
            
            # Check cooldown period
            if anomaly_type in self.last_alert_time:
                if current_time - self.last_alert_time[anomaly_type] < self.alert_cooldown:
                    continue
            
            # Update last alert time
            self.last_alert_time[anomaly_type] = current_time
            
            # Create alert
            alert = {
                'type': anomaly_type,
                'description': anomaly['description'],
                'confidence': anomaly['confidence'],
                'timestamp': datetime.fromtimestamp(current_time),
                'frame_number': frame_data['frame_number'],
                'severity': 'high' if anomaly['confidence'] > 0.8 else 'medium'
            }
            
            # Call alert callback if set
            if self.alert_callback:
                try:
                    self.alert_callback(alert)
                except Exception as e:
                    logger.error(f"Error in alert callback: {e}")
            
            logger.info(f"Alert generated: {anomaly_type} - {anomaly['description']}")
    
    def get_latest_results(self) -> Optional[Dict]:
        """Get latest detection results"""
        try:
            return self.result_queue.get_nowait()
        except queue.Empty:
            return None
    
    def get_performance_stats(self) -> Dict:
        """Get current performance statistics"""
        return {
            'fps': self.current_fps,
            'frame_buffer_size': len(self.frame_buffer),
            'frame_queue_size': self.frame_queue.qsize(),
            'result_queue_size': self.result_queue.qsize(),
            'is_running': self.is_running
        }
    
    def save_screenshot(self, frame: np.ndarray, filename: str = None) -> str:
        """Save current frame as screenshot"""
        if filename is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"realtime_screenshot_{timestamp}.jpg"
        
        filepath = os.path.join(config.SCREENSHOTS_DIR, filename)
        cv2.imwrite(filepath, frame)
        return filepath

# Example usage and testing
if __name__ == "__main__":
    import os
    
    # Test real-time detection
    print("Testing Real-Time Anomaly Detection...")
    
    # Initialize detector
    model_path = config.CHECKPOINT_PATH if os.path.exists(config.CHECKPOINT_PATH) else None
    detector = RealTimeAnomalyDetector(model_path=model_path, camera_source=0)
    
    # Set up alert callback
    def alert_handler(alert):
        print(f"ALERT: {alert['type']} - {alert['description']}")
    
    detector.set_alert_callback(alert_handler)
    
    try:
        # Start detection
        detector.start_detection()
        
        print("Real-time detection started. Press Ctrl+C to stop.")
        
        # Monitor for a while
        start_time = time.time()
        while time.time() - start_time < 30:  # Run for 30 seconds
            results = detector.get_latest_results()
            if results:
                print(f"Frame {results['frame_number']}: {len(results['anomalies'])} anomalies detected")
            
            # Print performance stats every 5 seconds
            if int(time.time() - start_time) % 5 == 0:
                stats = detector.get_performance_stats()
                print(f"Performance: FPS={stats['fps']}, Buffer={stats['frame_buffer_size']}")
            
            time.sleep(0.1)
    
    except KeyboardInterrupt:
        print("\nStopping detection...")
    
    finally:
        detector.stop_detection()
        print("Detection stopped.") 