"""
Suspicious Behavior Detection Module
Detects loitering, weird movements, and abandoned objects in CCTV videos
"""
import cv2
import numpy as np
import time
from typing import List, Dict, Tuple, Optional
from collections import defaultdict, deque
import math
from datetime import datetime, timedelta
import config

class SuspiciousBehaviorDetector:
    """Advanced suspicious behavior detection for CCTV surveillance"""
    
    def __init__(self, config_params: Dict = None):
        """
        Initialize suspicious behavior detector
        
        Args:
            config_params: Configuration parameters for detection thresholds
        """
        self.config = config_params or {
            'loitering_threshold': 30.0,  # seconds
            'abandoned_object_threshold': 60.0,  # seconds
            'motion_variance_threshold': 1000.0,
            'speed_change_threshold': 50.0,
            'direction_change_threshold': 45.0,  # degrees
            'tracking_history_size': 300,  # frames
            'min_tracking_confidence': 0.6,
            'suspicious_area_threshold': 0.1,  # 10% of frame
            'night_mode_threshold': 50  # brightness threshold
        }
        
        # Object tracking history
        self.object_tracks = defaultdict(lambda: {
            'positions': deque(maxlen=self.config['tracking_history_size']),
            'timestamps': deque(maxlen=self.config['tracking_history_size']),
            'class_name': None,
            'bbox_history': deque(maxlen=self.config['tracking_history_size']),
            'motion_history': deque(maxlen=self.config['tracking_history_size']),
            'last_seen': None,
            'first_seen': None,
            'total_distance': 0.0,
            'speed_variance': 0.0,
            'direction_changes': 0,
            'area_covered': 0.0
        })
        
        # Suspicious activity tracking
        self.suspicious_activities = []
        self.alert_history = deque(maxlen=100)
        
        # Frame analysis history
        self.frame_history = deque(maxlen=30)
        self.motion_history = deque(maxlen=30)
        
        # Performance metrics
        self.detection_stats = {
            'total_frames_processed': 0,
            'suspicious_events_detected': 0,
            'loitering_events': 0,
            'abandoned_objects': 0,
            'weird_movements': 0,
            'processing_time_avg': 0.0
        }
    
    def analyze_frame(self, frame: np.ndarray, detections: List[Dict], 
                     frame_number: int, timestamp: float) -> Dict:
        """
        Analyze frame for suspicious behaviors
        
        Args:
            frame: Current video frame
            detections: Object detections from current frame
            frame_number: Frame number
            timestamp: Timestamp in seconds
            
        Returns:
            Dictionary containing suspicious behavior analysis results
        """
        start_time = time.time()
        
        # Update frame history
        self.frame_history.append({
            'frame': frame.copy(),
            'detections': detections,
            'frame_number': frame_number,
            'timestamp': timestamp
        })
        
        # Update object tracks
        self._update_object_tracks(detections, timestamp)
        
        # Analyze for suspicious behaviors
        analysis_results = {
            'frame_number': frame_number,
            'timestamp': timestamp,
            'suspicious_behaviors': [],
            'risk_level': 'low',
            'processing_time': 0.0
        }
        
        # Detect loitering
        loitering_events = self._detect_loitering(timestamp)
        analysis_results['suspicious_behaviors'].extend(loitering_events)
        
        # Detect abandoned objects
        abandoned_events = self._detect_abandoned_objects(timestamp)
        analysis_results['suspicious_behaviors'].extend(abandoned_events)
        
        # Detect weird movements
        movement_events = self._detect_weird_movements()
        analysis_results['suspicious_behaviors'].extend(movement_events)
        
        # Detect suspicious patterns
        pattern_events = self._detect_suspicious_patterns(frame, detections)
        analysis_results['suspicious_behaviors'].extend(pattern_events)
        
        # Calculate overall risk level
        risk_score = self._calculate_risk_level(analysis_results['suspicious_behaviors'])
        analysis_results['risk_level'] = self._get_risk_level(risk_score)
        
        # Update statistics
        self._update_statistics(analysis_results)
        
        # Calculate processing time
        processing_time = time.time() - start_time
        analysis_results['processing_time'] = processing_time
        
        # Update performance metrics
        self._update_performance_metrics(processing_time)
        
        return analysis_results
    
    def _update_object_tracks(self, detections: List[Dict], timestamp: float):
        """Update object tracking history"""
        current_objects = set()
        
        for detection in detections:
            # Generate unique object ID based on position and class
            object_id = self._generate_object_id(detection)
            current_objects.add(object_id)
            
            # Update or create track
            if object_id not in self.object_tracks:
                self.object_tracks[object_id]['first_seen'] = timestamp
                self.object_tracks[object_id]['class_name'] = detection['class_name']
            
            track = self.object_tracks[object_id]
            track['last_seen'] = timestamp
            
            # Add position and bbox to history
            center = detection['center']
            track['positions'].append(center)
            track['bbox_history'].append(detection['bbox'])
            track['timestamps'].append(timestamp)
            
            # Calculate motion features
            if len(track['positions']) > 1:
                prev_pos = track['positions'][-2]
                curr_pos = track['positions'][-1]
                
                # Calculate distance moved
                distance = math.sqrt((curr_pos[0] - prev_pos[0])**2 + (curr_pos[1] - prev_pos[1])**2)
                track['total_distance'] += distance
                
                # Calculate speed
                if len(track['timestamps']) > 1:
                    time_diff = track['timestamps'][-1] - track['timestamps'][-2]
                    if time_diff > 0:
                        speed = distance / time_diff
                        track['motion_history'].append(speed)
                        
                        # Calculate speed variance
                        if len(track['motion_history']) > 1:
                            speeds = list(track['motion_history'])
                            track['speed_variance'] = np.var(speeds)
                
                # Calculate direction change
                if len(track['positions']) > 2:
                    prev_prev_pos = track['positions'][-3]
                    angle1 = math.atan2(prev_pos[1] - prev_prev_pos[1], prev_pos[0] - prev_prev_pos[0])
                    angle2 = math.atan2(curr_pos[1] - prev_pos[1], curr_pos[0] - prev_pos[0])
                    angle_diff = abs(angle2 - angle1)
                    if angle_diff > math.pi:
                        angle_diff = 2 * math.pi - angle_diff
                    
                    if math.degrees(angle_diff) > self.config['direction_change_threshold']:
                        track['direction_changes'] += 1
        
        # Mark objects as no longer visible
        for object_id in list(self.object_tracks.keys()):
            if object_id not in current_objects:
                # Object no longer visible, check if it's abandoned
                track = self.object_tracks[object_id]
                time_since_last_seen = timestamp - track['last_seen']
                
                if time_since_last_seen > self.config['abandoned_object_threshold']:
                    # Remove abandoned object track
                    del self.object_tracks[object_id]
    
    def _generate_object_id(self, detection: Dict) -> str:
        """Generate unique object ID based on detection properties"""
        center = detection['center']
        class_name = detection['class_name']
        confidence = detection['confidence']
        
        # Create ID based on position, class, and confidence
        id_parts = [
            class_name,
            f"{center[0]//20}",  # Quantize position to reduce ID changes
            f"{center[1]//20}",
            f"{int(confidence*10)}"  # Quantize confidence
        ]
        
        return "_".join(id_parts)
    
    def _detect_loitering(self, current_timestamp: float) -> List[Dict]:
        """Detect objects that are loitering in the same area"""
        loitering_events = []
        
        for object_id, track in self.object_tracks.items():
            if len(track['positions']) < 10:  # Need minimum frames for analysis
                continue
            
            # Calculate time spent in view
            time_in_view = current_timestamp - track['first_seen']
            
            if time_in_view > self.config['loitering_threshold']:
                # Calculate area covered by the object
                positions = list(track['positions'])
                if len(positions) > 1:
                    # Calculate bounding box of all positions
                    x_coords = [pos[0] for pos in positions]
                    y_coords = [pos[1] for pos in positions]
                    
                    area_covered = (max(x_coords) - min(x_coords)) * (max(y_coords) - min(y_coords))
                    track['area_covered'] = area_covered
                    
                    # Check if object is moving significantly
                    total_movement = track['total_distance']
                    movement_ratio = total_movement / max(area_covered, 1)
                    
                    # High confidence loitering if object stays in small area
                    if movement_ratio < 0.5 and area_covered < 10000:  # Small area, little movement
                        confidence = min(0.95, time_in_view / 120.0)  # Higher confidence for longer duration
                        
                        loitering_events.append({
                            'type': 'loitering',
                            'object_id': object_id,
                            'class_name': track['class_name'],
                            'confidence': confidence,
                            'description': f'{track["class_name"]} loitering for {time_in_view:.1f} seconds',
                            'duration': time_in_view,
                            'area_covered': area_covered,
                            'total_movement': total_movement,
                            'timestamp': current_timestamp
                        })
                        
                        self.detection_stats['loitering_events'] += 1
        
        return loitering_events
    
    def _detect_abandoned_objects(self, current_timestamp: float) -> List[Dict]:
        """Detect objects that appear to be abandoned"""
        abandoned_events = []
        
        for object_id, track in self.object_tracks.items():
            if track['class_name'] in ['backpack', 'suitcase', 'handbag', 'bottle', 'package']:
                # Check if object has been stationary for too long
                if len(track['positions']) > 5:
                    recent_positions = list(track['positions'])[-5:]
                    recent_bboxes = list(track['bbox_history'])[-5:]
                    
                    # Check if object is stationary
                    position_variance = np.var([pos[0] for pos in recent_positions]) + np.var([pos[1] for pos in recent_positions])
                    
                    if position_variance < 100:  # Very little movement
                        time_stationary = current_timestamp - track['first_seen']
                        
                        if time_stationary > self.config['abandoned_object_threshold']:
                            confidence = min(0.9, time_stationary / 120.0)
                            
                            abandoned_events.append({
                                'type': 'abandoned_object',
                                'object_id': object_id,
                                'class_name': track['class_name'],
                                'confidence': confidence,
                                'description': f'{track["class_name"]} appears abandoned for {time_stationary:.1f} seconds',
                                'duration': time_stationary,
                                'position_variance': position_variance,
                                'timestamp': current_timestamp
                            })
                            
                            self.detection_stats['abandoned_objects'] += 1
        
        return abandoned_events
    
    def _detect_weird_movements(self) -> List[Dict]:
        """Detect unusual movement patterns"""
        weird_movement_events = []
        
        for object_id, track in self.object_tracks.items():
            if len(track['motion_history']) < 5:
                continue
            
            # Check for erratic speed changes
            if track['speed_variance'] > self.config['speed_change_threshold']:
                confidence = min(0.85, track['speed_variance'] / 100.0)
                
                weird_movement_events.append({
                    'type': 'erratic_movement',
                    'object_id': object_id,
                    'class_name': track['class_name'],
                    'confidence': confidence,
                    'description': f'{track["class_name"]} showing erratic movement patterns',
                    'speed_variance': track['speed_variance'],
                    'timestamp': track['last_seen']
                })
            
            # Check for frequent direction changes
            if track['direction_changes'] > 3:
                confidence = min(0.8, track['direction_changes'] / 5.0)
                
                weird_movement_events.append({
                    'type': 'frequent_direction_changes',
                    'object_id': object_id,
                    'class_name': track['class_name'],
                    'confidence': confidence,
                    'description': f'{track["class_name"]} changing direction frequently',
                    'direction_changes': track['direction_changes'],
                    'timestamp': track['last_seen']
                })
            
            # Check for unusual motion patterns
            if len(track['motion_history']) > 10:
                recent_speeds = list(track['motion_history'])[-10:]
                speed_pattern = np.array(recent_speeds)
                
                # Detect sudden stops or starts
                speed_changes = np.diff(speed_pattern)
                sudden_changes = np.sum(np.abs(speed_changes) > 20)
                
                if sudden_changes > 3:
                    confidence = min(0.75, sudden_changes / 5.0)
                    
                    weird_movement_events.append({
                        'type': 'sudden_motion_changes',
                        'object_id': object_id,
                        'class_name': track['class_name'],
                        'confidence': confidence,
                        'description': f'{track["class_name"]} showing sudden motion changes',
                        'sudden_changes': sudden_changes,
                        'timestamp': track['last_seen']
                    })
        
        self.detection_stats['weird_movements'] += len(weird_movement_events)
        return weird_movement_events
    
    def _detect_suspicious_patterns(self, frame: np.ndarray, detections: List[Dict]) -> List[Dict]:
        """Detect suspicious patterns in the current frame"""
        suspicious_patterns = []
        
        # Check for high activity in unusual areas
        if len(detections) > 5:
            # Analyze spatial distribution
            centers = [det['center'] for det in detections]
            x_coords = [center[0] for center in centers]
            y_coords = [center[1] for center in centers]
            
            # Check if objects are clustered in a small area
            x_range = max(x_coords) - min(x_coords)
            y_range = max(y_coords) - min(y_coords)
            cluster_area = x_range * y_range
            frame_area = frame.shape[0] * frame.shape[1]
            
            if cluster_area < frame_area * self.config['suspicious_area_threshold']:
                suspicious_patterns.append({
                    'type': 'crowded_small_area',
                    'confidence': 0.7,
                    'description': f'High activity ({len(detections)} objects) in small area',
                    'object_count': len(detections),
                    'cluster_area': cluster_area,
                    'frame_area': frame_area
                })
        
        # Check for night mode suspicious activity
        if self._is_night_mode(frame):
            person_detections = [det for det in detections if det['class_name'] == 'person']
            if len(person_detections) > 2:
                suspicious_patterns.append({
                    'type': 'night_activity',
                    'confidence': 0.6,
                    'description': f'Multiple people ({len(person_detections)}) detected at night',
                    'object_count': len(person_detections),
                    'brightness': self._calculate_brightness(frame)
                })
        
        # Check for unusual object combinations
        class_names = [det['class_name'] for det in detections]
        if 'person' in class_names and 'car' in class_names:
            person_count = class_names.count('person')
            car_count = class_names.count('car')
            
            if person_count > 3 and car_count > 2:
                suspicious_patterns.append({
                    'type': 'unusual_vehicle_person_ratio',
                    'confidence': 0.65,
                    'description': f'Unusual ratio: {person_count} people, {car_count} vehicles',
                    'person_count': person_count,
                    'car_count': car_count
                })
        
        return suspicious_patterns
    
    def _is_night_mode(self, frame: np.ndarray) -> bool:
        """Check if frame appears to be in night mode"""
        # Convert to grayscale and calculate average brightness
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness = np.mean(gray)
        return brightness < self.config['night_mode_threshold']
    
    def _calculate_brightness(self, frame: np.ndarray) -> float:
        """Calculate average brightness of frame"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return float(np.mean(gray))
    
    def _calculate_risk_level(self, suspicious_behaviors: List[Dict]) -> float:
        """Calculate overall risk level based on suspicious behaviors"""
        if not suspicious_behaviors:
            return 0.0
        
        # Weight different types of suspicious behaviors
        risk_weights = {
            'loitering': 0.8,
            'abandoned_object': 0.9,
            'erratic_movement': 0.7,
            'frequent_direction_changes': 0.6,
            'sudden_motion_changes': 0.7,
            'crowded_small_area': 0.5,
            'night_activity': 0.6,
            'unusual_vehicle_person_ratio': 0.4
        }
        
        total_risk = 0.0
        for behavior in suspicious_behaviors:
            behavior_type = behavior['type']
            confidence = behavior.get('confidence', 0.5)
            weight = risk_weights.get(behavior_type, 0.5)
            
            total_risk += confidence * weight
        
        # Normalize risk score
        max_possible_risk = sum(risk_weights.values())
        normalized_risk = min(1.0, total_risk / max_possible_risk)
        
        return normalized_risk
    
    def _get_risk_level(self, risk_score: float) -> str:
        """Convert risk score to risk level string"""
        if risk_score < 0.3:
            return 'low'
        elif risk_score < 0.6:
            return 'medium'
        elif risk_score < 0.8:
            return 'high'
        else:
            return 'critical'
    
    def _update_statistics(self, analysis_results: Dict):
        """Update detection statistics"""
        self.detection_stats['total_frames_processed'] += 1
        
        if analysis_results['suspicious_behaviors']:
            self.detection_stats['suspicious_events_detected'] += len(analysis_results['suspicious_behaviors'])
    
    def _update_performance_metrics(self, processing_time: float):
        """Update performance metrics"""
        current_avg = self.detection_stats['processing_time_avg']
        total_frames = self.detection_stats['total_frames_processed']
        
        # Update running average
        self.detection_stats['processing_time_avg'] = (
            (current_avg * (total_frames - 1) + processing_time) / total_frames
        )
    
    def get_detection_summary(self) -> Dict:
        """Get summary of all detected suspicious behaviors"""
        return {
            'total_suspicious_events': self.detection_stats['suspicious_events_detected'],
            'loitering_events': self.detection_stats['loitering_events'],
            'abandoned_objects': self.detection_stats['abandoned_objects'],
            'weird_movements': self.detection_stats['weird_movements'],
            'total_frames_processed': self.detection_stats['total_frames_processed'],
            'average_processing_time': self.detection_stats['processing_time_avg'],
            'active_tracks': len(self.object_tracks),
            'recent_alerts': list(self.alert_history)[-10:] if self.alert_history else []
        }
    
    def clear_history(self):
        """Clear detection history and reset statistics"""
        self.object_tracks.clear()
        self.suspicious_activities.clear()
        self.alert_history.clear()
        self.frame_history.clear()
        self.motion_history.clear()
        
        # Reset statistics
        for key in self.detection_stats:
            if isinstance(self.detection_stats[key], int):
                self.detection_stats[key] = 0
            elif isinstance(self.detection_stats[key], float):
                self.detection_stats[key] = 0.0
    
    def export_detection_log(self, filepath: str):
        """Export detection log to file"""
        try:
            with open(filepath, 'w') as f:
                f.write("Suspicious Behavior Detection Log\n")
                f.write("=" * 50 + "\n\n")
                f.write(f"Generated: {datetime.now().isoformat()}\n")
                f.write(f"Total Frames Processed: {self.detection_stats['total_frames_processed']}\n")
                f.write(f"Total Suspicious Events: {self.detection_stats['suspicious_events_detected']}\n\n")
                
                f.write("Detection Statistics:\n")
                for key, value in self.detection_stats.items():
                    f.write(f"  {key}: {value}\n")
                
                f.write("\nRecent Alerts:\n")
                for alert in list(self.alert_history)[-20:]:
                    f.write(f"  - {alert}\n")
            
            print(f"Detection log exported to {filepath}")
            
        except Exception as e:
            print(f"Error exporting detection log: {e}")

if __name__ == "__main__":
    # Test suspicious behavior detector
    print("Testing Suspicious Behavior Detector...")
    
    detector = SuspiciousBehaviorDetector()
    
    # Create test frame
    test_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    # Create test detections
    test_detections = [
        {
            'bbox': [100, 100, 200, 200],
            'confidence': 0.8,
            'class_name': 'person',
            'center': [150, 150]
        }
    ]
    
    # Test analysis
    results = detector.analyze_frame(test_frame, test_detections, 1, 1.0)
    print(f"Analysis results: {results}")
    
    print("Suspicious behavior detector ready!") 