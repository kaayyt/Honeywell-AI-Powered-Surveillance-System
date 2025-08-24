"""
Comprehensive CCTV Video Analysis System
Implements the 5-step process: Load video → Detect objects → Analyze behavior → Flag anomalies → Show alerts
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
import config
from object_detector import ObjectDetector
from anomaly_detector import AnomalyDetector

class BehaviorAnalyzer:
    """Analyzes behavioral patterns in video sequences"""
    
    def __init__(self):
        self.loitering_threshold = 30  # seconds
        self.movement_threshold = 50   # pixels
        self.stationary_threshold = 10  # frames
        self.crowding_threshold = 5    # people in same area
        
    def analyze_loitering(self, object_tracks: Dict[str, List[Dict]]) -> List[Dict]:
        """Detect objects that stay in view too long"""
        loitering_events = []
        
        for obj_id, track in object_tracks.items():
            if len(track) < 10:  # Need minimum frames for analysis
                continue
                
            # Calculate duration in view
            first_frame = track[0]['frame_number']
            last_frame = track[-1]['frame_number']
            duration = (last_frame - first_frame) / 30  # Assuming 30 FPS
            
            if duration > self.loitering_threshold:
                # Calculate area coverage
                areas = [self._calculate_bbox_area(det['bbox']) for det in track]
                avg_area = np.mean(areas)
                
                # Calculate movement pattern
                movement_score = self._calculate_movement_score(track)
                
                loitering_events.append({
                    'type': 'loitering',
                    'object_id': obj_id,
                    'duration': duration,
                    'confidence': min(0.95, duration / 60),  # Higher confidence for longer duration
                    'area_coverage': avg_area,
                    'movement_score': movement_score,
                    'start_frame': first_frame,
                    'end_frame': last_frame,
                    'class_name': track[0]['class_name'],
                    'bbox': track[-1]['bbox']  # Current position
                })
        
        return loitering_events
    
    def analyze_movement_patterns(self, object_tracks: Dict[str, List[Dict]]) -> List[Dict]:
        """Detect unusual movement patterns"""
        movement_events = []
        
        for obj_id, track in object_tracks.items():
            if len(track) < 5:
                continue
            
            # Calculate movement vectors
            movements = []
            for i in range(1, len(track)):
                prev_center = self._get_bbox_center(track[i-1]['bbox'])
                curr_center = self._get_bbox_center(track[i]['bbox'])
                movement = np.array(curr_center) - np.array(prev_center)
                movements.append(movement)
            
            if not movements:
                continue
            
            # Analyze movement patterns
            movement_magnitudes = [np.linalg.norm(m) for m in movements]
            avg_movement = np.mean(movement_magnitudes)
            movement_variance = np.var(movement_magnitudes)
            
            # Detect erratic movement
            if movement_variance > 1000:  # High variance indicates erratic movement
                movement_events.append({
                    'type': 'erratic_movement',
                    'object_id': obj_id,
                    'confidence': min(0.9, movement_variance / 2000),
                    'movement_variance': movement_variance,
                    'avg_movement': avg_movement,
                    'class_name': track[0]['class_name'],
                    'bbox': track[-1]['bbox']
                })
            
            # Detect sudden stops
            if len(movements) >= 3:
                recent_movements = movement_magnitudes[-3:]
                if all(m < 5 for m in recent_movements) and avg_movement > 20:
                    movement_events.append({
                        'type': 'sudden_stop',
                        'object_id': obj_id,
                        'confidence': 0.8,
                        'avg_movement': avg_movement,
                        'class_name': track[0]['class_name'],
                        'bbox': track[-1]['bbox']
                    })
        
        return movement_events
    
    def analyze_crowding(self, frame_detections: Dict[int, List[Dict]]) -> List[Dict]:
        """Detect crowding situations"""
        crowding_events = []
        
        for frame_num, detections in frame_detections.items():
            person_detections = [d for d in detections if d['class_name'] == 'person']
            
            if len(person_detections) >= self.crowding_threshold:
                # Check if people are close to each other
                crowding_score = self._calculate_crowding_score(person_detections)
                
                if crowding_score > 0.7:  # High crowding
                    crowding_events.append({
                        'type': 'crowding',
                        'frame_number': frame_num,
                        'confidence': crowding_score,
                        'person_count': len(person_detections),
                        'crowding_score': crowding_score,
                        'bboxes': [d['bbox'] for d in person_detections]
                    })
        
        return crowding_events
    
    def analyze_abandoned_objects(self, object_tracks: Dict[str, List[Dict]]) -> List[Dict]:
        """Detect abandoned objects"""
        abandoned_events = []
        
        for obj_id, track in object_tracks.items():
            if len(track) < self.stationary_threshold:
                continue
            
            # Check if object has been stationary
            recent_positions = track[-self.stationary_threshold:]
            positions = [self._get_bbox_center(d['bbox']) for d in recent_positions]
            
            # Calculate position variance
            if len(positions) > 1:
                positions_array = np.array(positions)
                position_variance = np.var(positions_array, axis=0)
                total_variance = np.sum(position_variance)
                
                if total_variance < 100:  # Very low movement
                    duration = len(track) / 30  # Assuming 30 FPS
                    
                    abandoned_events.append({
                        'type': 'abandoned_object',
                        'object_id': obj_id,
                        'confidence': min(0.9, (self.stationary_threshold / 10) * 0.8),
                        'duration_stationary': duration,
                        'position_variance': total_variance,
                        'class_name': track[0]['class_name'],
                        'bbox': track[-1]['bbox']
                    })
        
        return abandoned_events
    
    def _calculate_bbox_area(self, bbox: List[int]) -> float:
        """Calculate area of bounding box"""
        width = bbox[2] - bbox[0]
        height = bbox[3] - bbox[1]
        return width * height
    
    def _get_bbox_center(self, bbox: List[int]) -> Tuple[int, int]:
        """Get center point of bounding box"""
        center_x = (bbox[0] + bbox[2]) // 2
        center_y = (bbox[1] + bbox[3]) // 2
        return (center_x, center_y)
    
    def _calculate_movement_score(self, track: List[Dict]) -> float:
        """Calculate movement score for an object track"""
        if len(track) < 2:
            return 0.0
        
        total_movement = 0
        for i in range(1, len(track)):
            prev_center = self._get_bbox_center(track[i-1]['bbox'])
            curr_center = self._get_bbox_center(track[i]['bbox'])
            movement = np.linalg.norm(np.array(curr_center) - np.array(prev_center))
            total_movement += movement
        
        return total_movement / (len(track) - 1)
    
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

class VideoAnalyzer:
    """Main video analysis class implementing the 5-step process"""
    
    def __init__(self):
        self.object_detector = ObjectDetector()
        self.behavior_analyzer = BehaviorAnalyzer()
        self.anomaly_detector = None
        
        # Load pre-trained anomaly detector if available
        if os.path.exists(config.CHECKPOINT_PATH):
            try:
                self.anomaly_detector = AnomalyDetector(model_type='lstm')
                self.anomaly_detector.load_checkpoint(config.CHECKPOINT_PATH)
                print("Loaded pre-trained anomaly detector")
            except Exception as e:
                print(f"Could not load anomaly detector: {e}")
        
        # Analysis results storage
        self.analysis_results = {
            'video_info': {},
            'object_tracks': {},
            'frame_detections': {},
            'anomalies': [],
            'statistics': {},
            'processing_time': 0
        }
    
    def analyze_video(self, video_path: str, save_output: bool = True) -> Dict[str, Any]:
        """
        Main analysis method implementing the 5-step process
        
        Step 1: Load video
        Step 2: Detect objects/persons
        Step 3: Analyze behavior using ML
        Step 4: Flag anomalies
        Step 5: Generate alerts
        """
        start_time = time.time()
        
        print(f"Starting comprehensive video analysis: {video_path}")
        
        # Step 1: Load video and extract frames
        print("Step 1: Loading video and extracting frames...")
        frames, video_info = self._load_video_frames(video_path)
        
        if not frames:
            return {'error': 'Could not load video frames'}
        
        self.analysis_results['video_info'] = video_info
        print(f"Loaded {len(frames)} frames, {video_info['fps']} FPS, Duration: {video_info['duration']:.2f}s")
        
        # Step 2: Detect objects in frames
        print("Step 2: Detecting objects and persons...")
        frame_detections = self._detect_objects_in_frames(frames)
        self.analysis_results['frame_detections'] = frame_detections
        
        # Step 3: Track objects across frames
        print("Step 3: Tracking objects and analyzing behavior...")
        object_tracks = self._track_objects_across_frames(frame_detections)
        self.analysis_results['object_tracks'] = object_tracks
        
        # Step 4: Analyzing behavior patterns and detecting anomalies...
        print("  - Analyzing loitering patterns...")
        loitering_events = self.behavior_analyzer.analyze_loitering(object_tracks)
        
        print("  - Analyzing movement patterns...")
        movement_events = self.behavior_analyzer.analyze_movement_patterns(object_tracks)
        
        print("  - Analyzing crowding situations...")
        crowding_events = self.behavior_analyzer.analyze_crowding(frame_detections)
        
        print("  - Analyzing abandoned objects...")
        abandoned_events = self.behavior_analyzer.analyze_abandoned_objects(object_tracks)
        
        # Step 4.5: Enhanced suspicious activity detection
        print("  - Performing suspicious activity analysis...")
        
        # Create simple video features for analysis (placeholder for ML models)
        video_features = self._extract_simple_video_features(frames, frame_detections)
        
        if self.anomaly_detector:
            suspicious_activities = self.anomaly_detector.detect_suspicious_activity(
                video_features, object_tracks, {
                    'loitering': loitering_events,
                    'erratic_movement': movement_events,
                    'crowding': crowding_events,
                    'abandoned_object': abandoned_events
                }
            )
        else:
            # Fallback: create basic suspicious activity detection
            print("  - Using fallback suspicious activity detection...")
            suspicious_activities = self._fallback_suspicious_activity_detection(
                object_tracks, {
                    'loitering': loitering_events,
                    'erratic_movement': movement_events,
                    'crowding': crowding_events,
                    'abandoned_object': abandoned_events
                }
            )
        
        # Combine all anomalies
        all_anomalies = []
        all_anomalies.extend(loitering_events)
        all_anomalies.extend(movement_events)
        all_anomalies.extend(crowding_events)
        all_anomalies.extend(abandoned_events)
        
        # Add suspicious activities as high-priority anomalies
        for activity in suspicious_activities.get('suspicious_activities', []):
            all_anomalies.append({
                'type': 'suspicious_activity',
                'description': f"Suspicious activity detected: {', '.join(activity['anomaly_indicators'])}",
                'confidence': activity['suspicious_score'],
                'object_id': activity['object_id'],
                'class_name': activity['class_name'],
                'bbox': activity['bbox'],
                'severity': activity['severity'],
                'duration': activity['track_duration']
            })

        self.analysis_results['anomalies'] = all_anomalies
        self.analysis_results['suspicious_activities'] = suspicious_activities
        
        # Step 5: Generate statistics and results
        print("Step 5: Generating analysis results and statistics...")
        statistics = self._generate_statistics(frame_detections, object_tracks, all_anomalies)
        self.analysis_results['statistics'] = statistics
        
        # Calculate processing time
        processing_time = time.time() - start_time
        self.analysis_results['processing_time'] = processing_time
        
        print(f"Analysis complete in {processing_time:.2f} seconds")
        print(f"Detected {len(all_anomalies)} anomalies")
        
        # Save results if requested
        if save_output:
            self._save_analysis_results(video_path)
        
        return self.analysis_results
    
    def _load_video_frames(self, video_path: str) -> Tuple[List[np.ndarray], Dict]:
        """Load video and extract frames"""
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"Error opening video: {video_path}")
            return [], {}
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Prevent division by zero
        if fps <= 0:
            fps = 30  # Default to 30 FPS if video doesn't provide valid FPS
            print(f"Warning: Invalid FPS detected, using default: {fps}")
        
        duration = total_frames / fps if fps > 0 else 0
        
        video_info = {
            'fps': fps,
            'width': width,
            'height': height,
            'total_frames': total_frames,
            'duration': duration,
            'path': video_path
        }
        
        frames = []
        frame_count = 0
        
        # Extract frames (every 3rd frame for efficiency)
        frame_interval = max(1, fps // 10)  # Target 10 FPS processing
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_count % frame_interval == 0:
                # Resize frame for consistent processing
                frame_resized = cv2.resize(frame, config.RESIZE_DIM)
                frames.append(frame_resized)
            
            frame_count += 1
            
            # Progress update
            if frame_count % 100 == 0:
                print(f"Loaded {frame_count}/{total_frames} frames")
        
        cap.release()
        return frames, video_info
    
    def _detect_objects_in_frames(self, frames: List[np.ndarray]) -> Dict[int, List[Dict]]:
        """Detect objects in all frames"""
        frame_detections = {}
        
        for i, frame in enumerate(frames):
            # Detect objects using YOLO
            detections = self.object_detector.detect_objects(frame)
            
            # Add frame information
            for detection in detections:
                detection['frame_number'] = i
                detection['timestamp'] = i / 30  # Assuming 30 FPS
            
            frame_detections[i] = detections
            
            # Progress update
            if (i + 1) % 50 == 0:
                print(f"Processed {i + 1}/{len(frames)} frames for object detection")
        
        return frame_detections
    
    def _track_objects_across_frames(self, frame_detections: Dict[int, List[Dict]]) -> Dict[str, List[Dict]]:
        """Track objects across frames using simple distance-based matching"""
        object_tracks = defaultdict(list)
        next_track_id = 0
        
        for frame_num in sorted(frame_detections.keys()):
            detections = frame_detections[frame_num]
            
            # Match detections with existing tracks
            matched_tracks = set()
            
            for detection in detections:
                best_track_id = None
                min_distance = float('inf')
                
                # Find best matching track
                for track_id, track in object_tracks.items():
                    if track_id in matched_tracks:
                        continue
                    
                    if not track:
                        continue
                    
                    last_detection = track[-1]
                    
                    # Calculate distance between centers
                    curr_center = self._get_bbox_center(detection['bbox'])
                    last_center = self._get_bbox_center(last_detection['bbox'])
                    distance = np.linalg.norm(np.array(curr_center) - np.array(last_center))
                    
                    # Check if same class and reasonable distance
                    if (detection['class_name'] == last_detection['class_name'] and 
                        distance < 100):  # Max 100 pixels between frames
                        
                        if distance < min_distance:
                            min_distance = distance
                            best_track_id = track_id
                
                if best_track_id is not None:
                    # Add to existing track
                    object_tracks[best_track_id].append(detection)
                    matched_tracks.add(best_track_id)
                else:
                    # Create new track
                    track_id = f"track_{next_track_id}"
                    next_track_id += 1
                    object_tracks[track_id].append(detection)
        
        return dict(object_tracks)
    
    def _analyze_behavior_patterns(self, object_tracks: Dict[str, List[Dict]], 
                                 frame_detections: Dict[int, List[Dict]]) -> List[Dict]:
        """Analyze behavior patterns and detect anomalies"""
        anomalies = []
        
        # Analyze loitering
        print("  - Analyzing loitering patterns...")
        loitering_events = self.behavior_analyzer.analyze_loitering(object_tracks)
        anomalies.extend(loitering_events)
        
        # Analyze movement patterns
        print("  - Analyzing movement patterns...")
        movement_events = self.behavior_analyzer.analyze_movement_patterns(object_tracks)
        anomalies.extend(movement_events)
        
        # Analyze crowding
        print("  - Analyzing crowding situations...")
        crowding_events = self.behavior_analyzer.analyze_crowding(frame_detections)
        anomalies.extend(crowding_events)
        
        # Analyze abandoned objects
        print("  - Analyzing abandoned objects...")
        abandoned_events = self.behavior_analyzer.analyze_abandoned_objects(object_tracks)
        anomalies.extend(abandoned_events)
        
        # Use ML anomaly detector if available
        if self.anomaly_detector:
            print("  - Running ML-based anomaly detection...")
            ml_anomalies = self._run_ml_anomaly_detection(frame_detections)
            anomalies.extend(ml_anomalies)
        
        return anomalies
    
    def _run_ml_anomaly_detection(self, frame_detections: Dict[int, List[Dict]]) -> List[Dict]:
        """Run ML-based anomaly detection"""
        ml_anomalies = []
        
        try:
            # Extract motion features from detections
            motion_features = []
            frame_numbers = sorted(frame_detections.keys())
            
            for i in range(1, len(frame_numbers)):
                prev_frame = frame_numbers[i-1]
                curr_frame = frame_numbers[i]
                
                prev_detections = frame_detections[prev_frame]
                curr_detections = frame_detections[curr_frame]
                
                # Calculate motion features
                motion_score = abs(len(curr_detections) - len(prev_detections))
                avg_confidence = np.mean([d['confidence'] for d in curr_detections]) if curr_detections else 0
                
                features = [motion_score, avg_confidence, len(curr_detections)]
                motion_features.append(features)
            
            if len(motion_features) >= 10:
                # Convert to tensor format
                features_tensor = torch.tensor(motion_features, dtype=torch.float32)
                features_tensor = features_tensor.unsqueeze(0)  # Add batch dimension
                
                # Run anomaly detection
                with torch.no_grad():
                    reconstruction_error = self.anomaly_detector.model.get_reconstruction_error(features_tensor)
                    anomaly_scores = reconstruction_error.cpu().numpy()
                
                # Flag high anomaly scores
                for i, score in enumerate(anomaly_scores):
                    if score > config.ANOMALY_THRESHOLD:
                        frame_num = frame_numbers[i] if i < len(frame_numbers) else 0
                        ml_anomalies.append({
                            'type': 'ml_anomaly',
                            'frame_number': frame_num,
                            'confidence': min(0.9, score),
                            'anomaly_score': float(score),
                            'description': f'ML-detected anomaly with score {score:.3f}'
                        })
            else:
                print(f"  - Skipping ML detection: insufficient motion features ({len(motion_features)} < 10)")
        
        except Exception as e:
            print(f"ML anomaly detection error: {e}")
        
        return ml_anomalies
    
    def _generate_statistics(self, frame_detections: Dict[int, List[Dict]], 
                           object_tracks: Dict[str, List[Dict]], 
                           anomalies: List[Dict]) -> Dict[str, Any]:
        """Generate comprehensive statistics"""
        total_frames = len(frame_detections)
        total_detections = sum(len(detections) for detections in frame_detections.values())
        
        # Prevent division by zero
        if total_frames == 0:
            return {
                'total_frames': 0,
                'total_detections': 0,
                'avg_detections_per_frame': 0,
                'object_classes': {},
                'total_tracks': 0,
                'avg_track_length': 0,
                'total_anomalies': len(anomalies),
                'anomaly_types': {},
                'avg_confidence': 0,
                'processing_efficiency': 0
            }
        
        # Object class statistics
        class_counts = defaultdict(int)
        for detections in frame_detections.values():
            for detection in detections:
                class_counts[detection['class_name']] += 1
        
        # Track statistics
        track_lengths = [len(track) for track in object_tracks.values()]
        avg_track_length = np.mean(track_lengths) if track_lengths else 0
        
        # Anomaly statistics
        anomaly_types = defaultdict(int)
        for anomaly in anomalies:
            anomaly_types[anomaly['type']] += 1
        
        # Confidence statistics
        all_confidences = []
        for detections in frame_detections.values():
            for detection in detections:
                all_confidences.append(detection['confidence'])
        
        avg_confidence = np.mean(all_confidences) if all_confidences else 0
        
        # Safe division for processing efficiency
        processing_time = self.analysis_results.get('processing_time', 1)
        if processing_time <= 0:
            processing_efficiency = 0
        else:
            processing_efficiency = total_frames / processing_time
        
        return {
            'total_frames': total_frames,
            'total_detections': total_detections,
            'avg_detections_per_frame': total_detections / total_frames if total_frames > 0 else 0,
            'object_classes': dict(class_counts),
            'total_tracks': len(object_tracks),
            'avg_track_length': avg_track_length,
            'total_anomalies': len(anomalies),
            'anomaly_types': dict(anomaly_types),
            'avg_confidence': avg_confidence,
            'processing_efficiency': processing_efficiency
        }
    
    def _save_analysis_results(self, video_path: str):
        """Save analysis results to file"""
        try:
            # Create output filename
            video_name = os.path.splitext(os.path.basename(video_path))[0]
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_filename = f"analysis_results_{video_name}_{timestamp}.json"
            output_path = os.path.join(config.OUTPUT_DIR, output_filename)
            
            # Prepare data for JSON serialization
            serializable_results = self.analysis_results.copy()
            
            # Convert numpy arrays to lists
            for key, value in serializable_results.items():
                if isinstance(value, np.ndarray):
                    serializable_results[key] = value.tolist()
                elif isinstance(value, dict):
                    for sub_key, sub_value in value.items():
                        if isinstance(sub_value, np.ndarray):
                            value[sub_key] = sub_value.tolist()
            
            # Save to file
            with open(output_path, 'w') as f:
                json.dump(serializable_results, f, indent=2, default=str)
            
            print(f"Analysis results saved to: {output_path}")
            
        except Exception as e:
            print(f"Error saving analysis results: {e}")
    
    def _get_bbox_center(self, bbox: List[int]) -> Tuple[int, int]:
        """Get center point of bounding box"""
        center_x = (bbox[0] + bbox[2]) // 2
        center_y = (bbox[1] + bbox[3]) // 2
        return (center_x, center_y)
    
    def _fallback_suspicious_activity_detection(self, object_tracks: Dict, behavior_analysis: Dict) -> Dict:
        """
        Fallback suspicious activity detection when ML model is not available
        
        Args:
            object_tracks: Object tracking data
            behavior_analysis: Behavioral analysis results
            
        Returns:
            Dictionary containing suspicious activity detection results
        """
        suspicious_activities = []
        
        # Combine multiple anomaly indicators
        for track_id, track_data in object_tracks.items():
            suspicious_score = 0.0
            anomaly_indicators = []
            
            # Check for loitering
            if 'loitering' in behavior_analysis:
                for loiter_event in behavior_analysis['loitering']:
                    if loiter_event['object_id'] == track_id:
                        suspicious_score += 0.4
                        anomaly_indicators.append(f"Loitering: {loiter_event['duration']:.1f}s")
            
            # Check for erratic movement
            if 'erratic_movement' in behavior_analysis:
                for movement_event in behavior_analysis['erratic_movement']:
                    if movement_event['object_id'] == track_id:
                        suspicious_score += 0.3
                        anomaly_indicators.append(f"Erratic movement: {movement_event['movement_variance']:.0f}")
            
            # Check for abandoned objects
            if 'abandoned_object' in behavior_analysis:
                for abandoned_event in behavior_analysis['abandoned_object']:
                    if abandoned_event['object_id'] == track_id:
                        suspicious_score += 0.5
                        anomaly_indicators.append(f"Abandoned object: {abandoned_event['duration']:.1f}s")
            
            # Check for crowding
            if 'crowding' in behavior_analysis:
                for crowd_event in behavior_analysis['crowding']:
                    if track_id in crowd_event.get('involved_objects', []):
                        suspicious_score += 0.2
                        anomaly_indicators.append(f"Crowding: {crowd_event.get('object_count', 0)} objects")
            
            # Add temporal consistency check
            if len(track_data) > 10:
                # Check if object appears in multiple suspicious contexts
                temporal_score = self._calculate_temporal_suspicion(track_data)
                suspicious_score += temporal_score * 0.2
            
            # Normalize score
            suspicious_score = min(1.0, suspicious_score)
            
            if suspicious_score > config.SUSPICIOUS_ACTIVITY_THRESHOLD:
                suspicious_activities.append({
                    'object_id': track_id,
                    'suspicious_score': suspicious_score,
                    'anomaly_indicators': anomaly_indicators,
                    'class_name': track_data[0]['class_name'] if track_data else 'unknown',
                    'bbox': track_data[-1]['bbox'] if track_data else None,
                    'track_duration': len(track_data) / 30.0,  # Assuming 30 FPS
                    'severity': 'high' if suspicious_score > 0.9 else 'medium'
                })
        
        return {
            'suspicious_activities': suspicious_activities,
            'total_suspicious': len(suspicious_activities),
            'max_suspicious_score': max([act['suspicious_score'] for act in suspicious_activities]) if suspicious_activities else 0.0
        }
    
    def _calculate_temporal_suspicion(self, track_data: List[Dict]) -> float:
        """Calculate temporal consistency of suspicious behavior"""
        if len(track_data) < 5:
            return 0.0
        
        # Check for consistent suspicious behavior over time
        suspicious_frames = 0
        total_frames = len(track_data)
        
        for i, frame_data in enumerate(track_data):
            # Simple heuristic: check if object stays in similar area for too long
            if i > 0:
                prev_center = self._get_bbox_center(track_data[i-1]['bbox'])
                curr_center = self._get_bbox_center(frame_data['bbox'])
                distance = np.linalg.norm(np.array(curr_center) - np.array(prev_center))
                
                if distance < 20:  # Very small movement
                    suspicious_frames += 1
        
        return suspicious_frames / total_frames
    
    def _extract_simple_video_features(self, frames: List[np.ndarray], frame_detections: Dict) -> np.ndarray:
        """
        Extract simple video features for analysis (placeholder for ML models)
        
        Args:
            frames: List of video frames
            frame_detections: Object detections per frame
            
        Returns:
            Array of video features
        """
        if not frames:
            return np.random.rand(100, 128)  # Default placeholder
        
        # Simple feature extraction: motion, object density, etc.
        features = []
        
        for frame_idx in range(0, len(frames), max(1, len(frames) // 100)):  # Sample 100 frames
            frame_features = []
            
            # Motion features (simple frame difference)
            if frame_idx > 0 and frame_idx < len(frames):
                prev_frame = cv2.cvtColor(frames[frame_idx - 1], cv2.COLOR_BGR2GRAY)
                curr_frame = cv2.cvtColor(frames[frame_idx], cv2.COLOR_BGR2GRAY)
                
                # Calculate frame difference
                frame_diff = cv2.absdiff(prev_frame, curr_frame)
                motion_score = np.mean(frame_diff) / 255.0
                frame_features.append(motion_score)
            else:
                frame_features.append(0.0)
            
            # Object density features
            detections = frame_detections.get(frame_idx, [])
            object_count = len(detections)
            frame_features.append(min(object_count / 10.0, 1.0))  # Normalize to 0-1
            
            # Object confidence features
            if detections:
                avg_confidence = np.mean([d.get('confidence', 0.5) for d in detections])
                frame_features.append(avg_confidence)
            else:
                frame_features.append(0.0)
            
            # Pad to 128 features (required by ML models)
            while len(frame_features) < 128:
                frame_features.append(0.0)
            
            features.append(frame_features[:128])  # Ensure exactly 128 features
        
        # Ensure we have at least 100 feature vectors
        while len(features) < 100:
            features.append([0.0] * 128)
        
        return np.array(features[:100])  # Return exactly 100x128 features

    def get_analysis_summary(self) -> Dict[str, Any]:
        """Get a summary of the analysis results"""
        if not self.analysis_results.get('anomalies'):
            return {'status': 'No analysis performed'}
        
        anomalies = self.analysis_results['anomalies']
        statistics = self.analysis_results.get('statistics', {})
        
        # Categorize anomalies by severity
        high_severity = [a for a in anomalies if a.get('confidence', 0) > 0.8]
        medium_severity = [a for a in anomalies if 0.5 < a.get('confidence', 0) <= 0.8]
        low_severity = [a for a in anomalies if a.get('confidence', 0) <= 0.5]
        
        # Get most common anomaly types
        anomaly_types = defaultdict(int)
        for anomaly in anomalies:
            anomaly_types[anomaly['type']] += 1
        
        return {
            'status': 'Analysis complete',
            'total_anomalies': len(anomalies),
            'high_severity': len(high_severity),
            'medium_severity': len(medium_severity),
            'low_severity': len(low_severity),
            'most_common_anomalies': dict(sorted(anomaly_types.items(), key=lambda x: x[1], reverse=True)[:5]),
            'processing_time': self.analysis_results.get('processing_time', 0),
            'video_info': self.analysis_results.get('video_info', {}),
            'statistics': statistics
        }

if __name__ == "__main__":
    # Test the video analyzer
    print("Testing Video Analyzer...")
    
    analyzer = VideoAnalyzer()
    
    # Test with a sample video if available
    sample_video = "output/sample_video.mp4"
    if os.path.exists(sample_video):
        print(f"Testing with sample video: {sample_video}")
        results = analyzer.analyze_video(sample_video)
        summary = analyzer.get_analysis_summary()
        print("Analysis Summary:", json.dumps(summary, indent=2))
    else:
        print("No sample video found. Video analyzer is ready for use!")
        print("Use analyzer.analyze_video(video_path) to analyze videos.") 