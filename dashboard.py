"""
Flask Dashboard for Video Anomaly Detection System
Displays alerts, screenshots, and real-time monitoring
"""
from flask import Flask, render_template, request, jsonify, send_file
import os
import json
import cv2
import numpy as np
from datetime import datetime, timedelta
import threading
import time
from typing import List, Dict, Optional
import config
from object_detector import ObjectDetector, VideoProcessor
from anomaly_detector import AnomalyDetector
from video_analyzer import VideoAnalyzer
import base64
from flask_cors import CORS

app = Flask(__name__)

# Enable CORS for all routes
CORS(app)

# Configure Flask for file uploads
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB max file size
app.config['UPLOAD_FOLDER'] = config.OUTPUT_DIR

class AlertManager:
    """Manages anomaly alerts and notifications"""
    
    def __init__(self):
        self.alerts = []
        self.alert_id_counter = 0
        self.alerts_file = os.path.join(config.ALERTS_DIR, "alerts.json")
        self.load_alerts()
    
    def add_alert(self, alert_type: str, description: str, confidence: float, 
                  timestamp: datetime, video_path: str = None, frame_path: str = None,
                  bbox: List[int] = None, class_name: str = None, duration: float = None,
                  location: str = None, severity: str = "medium") -> int:
        """Add a new alert with enhanced suspicious activity detection"""
        alert_id = self.alert_id_counter
        self.alert_id_counter += 1
        
        # Determine severity based on alert type and confidence
        if alert_type in ["loitering", "abandoned_object", "weird_movement"]:
            severity = "high" if confidence > 0.8 else "medium"
        elif alert_type == "high_activity":
            severity = "medium" if confidence > 0.7 else "low"
        
        alert = {
            'id': alert_id,
            'type': alert_type,
            'description': description,
            'confidence': confidence,
            'timestamp': timestamp.isoformat(),
            'video_path': video_path,
            'frame_path': frame_path,
            'bbox': bbox,
            'class_name': class_name,
            'duration': duration,
            'location': location,
            'severity': severity,
            'status': 'active',
            'acknowledged': False,
            'category': self._categorize_alert(alert_type)
        }
        
        self.alerts.append(alert)
        self.save_alerts()
        return alert_id
    
    def acknowledge_alert(self, alert_id: int):
        """Mark an alert as acknowledged"""
        for alert in self.alerts:
            if alert['id'] == alert_id:
                alert['acknowledged'] = True
                break
        self.save_alerts()
    
    def resolve_alert(self, alert_id: int):
        """Mark an alert as resolved"""
        for alert in self.alerts:
            if alert['id'] == alert_id:
                alert['status'] = 'resolved'
                break
        self.save_alerts()
    
    def get_active_alerts(self) -> List[Dict]:
        """Get all active alerts"""
        return [alert for alert in self.alerts if alert['status'] == 'active']
    
    def get_alerts_by_type(self, alert_type: str) -> List[Dict]:
        """Get alerts by type"""
        return [alert for alert in self.alerts if alert['type'] == alert_type]
    
    def get_alerts_by_category(self, category: str) -> List[Dict]:
        """Get alerts by category"""
        return [alert for alert in self.alerts if alert.get('category') == category]
    
    def get_alerts_by_severity(self, severity: str) -> List[Dict]:
        """Get alerts by severity level"""
        return [alert for alert in self.alerts if alert.get('severity') == severity]
    
    def get_recent_alerts(self, hours: int = 24) -> List[Dict]:
        """Get alerts from the last N hours"""
        cutoff_time = datetime.now() - timedelta(hours=hours)
        recent_alerts = []
        
        for alert in reversed(self.alerts):
            alert_time = datetime.fromisoformat(alert['timestamp'])
            if alert_time > cutoff_time:
                recent_alerts.append(alert)
            if len(recent_alerts) >= 50:  # Limit to 50 recent alerts
                break
        
        return recent_alerts
    
    def load_alerts(self):
        """Load alerts from file"""
        if os.path.exists(self.alerts_file):
            try:
                with open(self.alerts_file, 'r') as f:
                    self.alerts = json.load(f)
                    if self.alerts:
                        self.alert_id_counter = max(alert['id'] for alert in self.alerts) + 1
            except Exception as e:
                print(f"Error loading alerts: {e}")
                self.alerts = []
    
    def save_alerts(self):
        """Save alerts to file"""
        try:
            with open(self.alerts_file, 'w') as f:
                json.dump(self.alerts, f, indent=2)
        except Exception as e:
            print(f"Error saving alerts: {e}")

    def _categorize_alert(self, alert_type: str) -> str:
        """Categorize alerts for better organization"""
        categories = {
            'loitering': 'Behavioral',
            'weird_movement': 'Behavioral', 
            'abandoned_object': 'Object',
            'high_activity': 'Activity',
            'suspicious_activity': 'Behavioral',
            'unauthorized_access': 'Security',
            'crowding': 'Activity'
        }
        return categories.get(alert_type, 'General')

class VideoMonitor:
    """Real-time video monitoring and processing"""
    
    def __init__(self):
        self.object_detector = ObjectDetector()
        self.anomaly_detector = None
        self.video_analyzer = VideoAnalyzer()
        self.is_monitoring = False
        self.current_video = None
        self.monitoring_thread = None
        
        # Load pre-trained anomaly detector if available
        if os.path.exists(config.CHECKPOINT_PATH):
            self.anomaly_detector = AnomalyDetector(model_type='lstm')
            self.anomaly_detector.load_checkpoint(config.CHECKPOINT_PATH)
    
    def start_monitoring(self, video_path: str):
        """Start monitoring a video file"""
        if self.is_monitoring:
            self.stop_monitoring()
        
        self.current_video = video_path
        self.is_monitoring = True
        self.monitoring_thread = threading.Thread(target=self._monitor_video)
        self.monitoring_thread.daemon = True
        self.monitoring_thread.start()
    
    def stop_monitoring(self):
        """Stop video monitoring"""
        self.is_monitoring = False
        if self.monitoring_thread:
            self.monitoring_thread.join()
    
    def _monitor_video(self):
        """Video monitoring loop"""
        cap = cv2.VideoCapture(self.current_video)
        
        if not cap.isOpened():
            print(f"Error opening video: {self.current_video}")
            return
        
        frame_count = 0
        frame_buffer = []
        
        while self.is_monitoring:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process every 10th frame for efficiency
            if frame_count % 10 == 0:
                # Detect objects
                detections = self.object_detector.detect_objects(frame)
                
                # Check for suspicious activities
                if self._check_suspicious_activity(detections):
                    # Save suspicious frame
                    timestamp = datetime.now()
                    frame_filename = f"suspicious_{timestamp.strftime('%Y%m%d_%H%M%S')}.jpg"
                    frame_path = os.path.join(config.SCREENSHOTS_DIR, frame_filename)
                    cv2.imwrite(frame_path, frame)
                    
                    # Create alert
                    alert_manager.add_alert(
                        alert_type="suspicious_activity",
                        description="Suspicious activity detected in video",
                        confidence=0.8,
                        timestamp=timestamp,
                        video_path=self.current_video,
                        frame_path=frame_path,
                        bbox=detections[0]['bbox'] if detections else None,
                        class_name=detections[0]['class_name'] if detections else None
                    )
                
                # Add frame to buffer for anomaly detection
                frame_buffer.append(frame)
                if len(frame_buffer) >= 30:  # 30-frame buffer
                    frame_buffer.pop(0)
            
            frame_count += 1
            time.sleep(0.1)  # 100ms delay
        
        cap.release()
    
    def _check_suspicious_activity(self, detections: List[Dict]) -> bool:
        """Check if detected objects indicate suspicious activity"""
        if not detections:
            return False
        
        # Simple heuristics for suspicious activity
        for detection in detections:
            # High confidence detections
            if detection['confidence'] > 0.9:
                return True
            
            # Multiple people in unusual locations
            if detection['class_name'] == 'person' and len(detections) > 3:
                return True
        
        return False

# Initialize global objects
alert_manager = AlertManager()
video_monitor = VideoMonitor()

@app.route('/')
def dashboard():
    """Main dashboard page"""
    # Get basic alert stats
    total_alerts = len(alert_manager.alerts)
    active_alerts = len(alert_manager.get_active_alerts())
    acknowledged_alerts = len([a for a in alert_manager.alerts if a['acknowledged']])
    resolved_alerts = len([a for a in alert_manager.alerts if a['status'] == 'resolved'])
    
    # Get category-based stats
    behavioral_alerts = len(alert_manager.get_alerts_by_category('Behavioral'))
    object_alerts = len(alert_manager.get_alerts_by_category('Object'))
    activity_alerts = len(alert_manager.get_alerts_by_category('Activity'))
    
    # Get severity-based stats
    high_severity = len(alert_manager.get_alerts_by_severity('high'))
    medium_severity = len(alert_manager.get_alerts_by_severity('medium'))
    low_severity = len(alert_manager.get_alerts_by_severity('low'))
    
    # Get specific suspicious activity counts
    loitering_alerts = len([a for a in alert_manager.alerts if a['type'] == 'loitering'])
    abandoned_object_alerts = len([a for a in alert_manager.alerts if a['type'] == 'abandoned_object'])
    
    alert_stats = {
        'total': total_alerts,
        'active': active_alerts,
        'acknowledged': acknowledged_alerts,
        'resolved': resolved_alerts,
        'behavioral': behavioral_alerts,
        'object': object_alerts,
        'activity': activity_alerts,
        'high': high_severity,
        'medium': medium_severity,
        'low': low_severity,
        'loitering': loitering_alerts,
        'abandoned': abandoned_object_alerts
    }
    
    # Get recent alerts (last 24 hours)
    recent_alerts = alert_manager.get_recent_alerts(24)
    
    return render_template('dashboard.html', 
                         alert_stats=alert_stats, 
                         alerts=recent_alerts,
                         recent_alerts=recent_alerts)  # Add this for the template

@app.route('/test')
def test_endpoint():
    """Test endpoint to verify server connectivity"""
    return jsonify({
        'status': 'success',
        'message': 'Server is running',
        'timestamp': datetime.now().isoformat()
    })

@app.route('/test_browser')
def test_browser_page():
    """Serve the browser test page for debugging upload issues"""
    return send_file('test_browser.html')

@app.route('/alerts')
def alerts_page():
    """Alerts management page"""
    all_alerts = alert_manager.alerts
    return render_template('alerts.html', alerts=all_alerts)

@app.route('/api/alerts')
def get_alerts():
    """API endpoint to get alerts"""
    alert_type = request.args.get('type')
    if alert_type:
        alerts = alert_manager.get_alerts_by_type(alert_type)
    else:
        alerts = alert_manager.alerts
    
    return jsonify(alerts)

@app.route('/api/alerts/<int:alert_id>/acknowledge', methods=['POST'])
def acknowledge_alert(alert_id):
    """API endpoint to acknowledge an alert"""
    alert_manager.acknowledge_alert(alert_id)
    return jsonify({'status': 'success'})

@app.route('/api/alerts/<int:alert_id>/resolve', methods=['POST'])
def resolve_alert(alert_id):
    """API endpoint to resolve an alert"""
    alert_manager.resolve_alert(alert_id)
    return jsonify({'status': 'success'})

@app.route('/api/monitor/start', methods=['POST'])
def start_monitoring():
    """Start video monitoring"""
    data = request.get_json()
    video_path = data.get('video_path')
    
    if not video_path or not os.path.exists(video_path):
        return jsonify({'status': 'error', 'message': 'Invalid video path'})
    
    video_monitor.start_monitoring(video_path)
    return jsonify({'status': 'success', 'message': 'Monitoring started'})

@app.route('/api/monitor/stop', methods=['POST'])
def stop_monitoring():
    """Stop video monitoring"""
    video_monitor.stop_monitoring()
    return jsonify({'status': 'success', 'message': 'Monitoring stopped'})

@app.route('/api/monitor/status')
def get_monitoring_status():
    """Get current monitoring status"""
    return jsonify({
        'is_monitoring': video_monitor.is_monitoring,
        'current_video': video_monitor.current_video
    })

@app.route('/screenshots/<filename>')
def get_screenshot(filename):
    """Serve screenshot files"""
    screenshot_path = os.path.join(config.SCREENSHOTS_DIR, filename)
    if os.path.exists(screenshot_path):
        return send_file(screenshot_path, mimetype='image/jpeg')
    else:
        return "Screenshot not found", 404

@app.route('/api/upload_video', methods=['POST'])
def upload_video():
    """Handle video file uploads"""
    try:
        if 'video' not in request.files:
            return jsonify({'status': 'error', 'message': 'No video file provided'})
        
        video_file = request.files['video']
        if video_file.filename == '':
            return jsonify({'status': 'error', 'message': 'No file selected'})
        
        # Validate file type
        allowed_extensions = {'mp4', 'avi', 'mov', 'mkv', 'wmv', 'flv', 'webm'}
        file_extension = video_file.filename.rsplit('.', 1)[1].lower() if '.' in video_file.filename else ''
        
        if file_extension not in allowed_extensions:
            return jsonify({'status': 'error', 'message': f'Invalid file type. Allowed: {", ".join(allowed_extensions)}'})
        
        # Check file size (additional validation)
        video_file.seek(0, 2)  # Seek to end
        file_size = video_file.tell()
        video_file.seek(0)  # Reset to beginning
        
        max_size = 500 * 1024 * 1024  # 500MB
        if file_size > max_size:
            return jsonify({'status': 'error', 'message': f'File too large. Maximum size: {max_size // (1024*1024)}MB'})
        
        # Save uploaded video
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"uploaded_{timestamp}_{video_file.filename}"
        video_path = os.path.join(config.OUTPUT_DIR, filename)
        
        try:
            video_file.save(video_path)
            return jsonify({
                'status': 'success',
                'message': 'Video uploaded successfully',
                'video_path': video_path
            })
        except Exception as e:
            return jsonify({'status': 'error', 'message': f'Error saving video file: {str(e)}'})
            
    except Exception as e:
        return jsonify({'status': 'error', 'message': f'Unexpected error: {str(e)}'})

@app.route('/api/process_video', methods=['POST'])
def process_video():
    """Process uploaded video for anomaly detection"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({'status': 'error', 'message': 'No data provided'})
        
        video_path = data.get('video_path')
        if not video_path or not os.path.exists(video_path):
            return jsonify({'status': 'error', 'message': 'Invalid video path'})
        
        print(f"Starting video processing for: {video_path}")
        
        # Check if video file is accessible
        try:
            with open(video_path, 'rb') as f:
                # Just check if we can read the file
                pass
        except Exception as e:
            return jsonify({'status': 'error', 'message': f'Cannot access video file: {str(e)}'})
        
        # Get video file info
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                return jsonify({'status': 'error', 'message': 'Cannot open video file'})
            
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            duration = total_frames / fps if fps > 0 else 0
            
            cap.release()
            
            print(f"Video info: {total_frames} frames, {fps} FPS, {duration:.2f}s duration")
            
            # For very long videos, return early with basic info
            if duration > 300:  # 5 minutes
                return jsonify({
                    'status': 'success',
                    'message': f'Video uploaded successfully. Duration: {duration:.1f}s. Processing long videos may take time.',
                    'video_path': video_path,
                    'video_info': {
                        'total_frames': total_frames,
                        'fps': fps,
                        'duration': duration
                    },
                    'results': {
                        'total_frames': total_frames,
                        'anomaly_count': 0,
                        'note': 'Long video - basic processing only'
                    }
                })
                
        except Exception as e:
            print(f"Error getting video info: {e}")
            # Continue without video info
        
        # Process video using comprehensive video analyzer
        try:
            print("Initializing comprehensive video analyzer...")
            
            print("Starting comprehensive video analysis...")
            analysis_results = video_monitor.video_analyzer.analyze_video(video_path, save_output=True)
            
            if 'error' in analysis_results:
                return jsonify({'status': 'error', 'message': analysis_results['error']})
            
            print(f"Analysis complete. Found {len(analysis_results.get('anomalies', []))} anomalies")
            
            # Get analysis summary
            summary = video_monitor.video_analyzer.get_analysis_summary()
            print("Analysis Summary:", summary)
            
            # Enhanced suspicious activity detection using the same logic as dataset demo
            suspicious_activities = []
            anomalies = analysis_results.get('anomalies', [])
            object_tracks = analysis_results.get('object_tracks', {})
            
            # Get suspicious activities from the analysis results
            if 'suspicious_activities' in analysis_results:
                suspicious_activities = analysis_results['suspicious_activities'].get('suspicious_activities', [])
                print(f"Enhanced suspicious activity detection found {len(suspicious_activities)} suspicious activities")
            
            # If no enhanced suspicious activities, fall back to basic anomaly conversion
            if not suspicious_activities and anomalies:
                print("Converting anomalies to suspicious activities format...")
                for anomaly in anomalies:
                    activity = {
                        'type': anomaly['type'],
                        'description': anomaly.get('description', f'{anomaly["type"].replace("_", " ").title()} detected'),
                        'confidence': anomaly.get('confidence', 0.7),
                        'duration': anomaly.get('duration', 0),
                        'object_id': anomaly.get('object_id', 'unknown'),
                        'bbox': anomaly.get('bbox', None),
                        'class_name': anomaly.get('class_name', 'unknown'),
                        'suspicious_score': anomaly.get('confidence', 0.7),
                        'severity': 'high' if anomaly.get('confidence', 0) > 0.8 else 'medium',
                        'anomaly_indicators': [f"{anomaly['type'].replace('_', ' ').title()}: {anomaly.get('confidence', 0.7):.3f}"]
                    }
                    
                    # Add specific details based on anomaly type
                    if anomaly['type'] == 'loitering':
                        activity['description'] = f'Object loitering for {anomaly.get("duration", 0):.1f} seconds'
                        activity['anomaly_indicators'] = [f"Loitering: {anomaly.get('duration', 0):.1f}s"]
                    elif anomaly['type'] == 'abandoned_object':
                        activity['description'] = f'Abandoned object detected (stationary for {anomaly.get("duration_stationary", 0):.1f}s)'
                        activity['anomaly_indicators'] = [f"Abandoned object: {anomaly.get('duration_stationary', 0):.1f}s"]
                    elif anomaly['type'] == 'crowding':
                        activity['description'] = f'Crowding detected: {anomaly.get("person_count", 0)} people in close proximity'
                        activity['anomaly_indicators'] = [f"Crowding: {anomaly.get('person_count', 0)} objects"]
                    elif anomaly['type'] == 'erratic_movement':
                        activity['description'] = f'Erratic movement detected (variance: {anomaly.get("movement_variance", 0):.1f})'
                        activity['anomaly_indicators'] = [f"Erratic movement: {anomaly.get('movement_variance', 0):.1f}"]
                    elif anomaly['type'] == 'sudden_stop':
                        activity['description'] = f'Sudden stop detected after movement'
                        activity['anomaly_indicators'] = ["Sudden stop detected"]
                    elif anomaly['type'] == 'ml_anomaly':
                        activity['description'] = f'ML-detected anomaly (score: {anomaly.get("anomaly_score", 0):.3f})'
                        activity['anomaly_indicators'] = [f"ML anomaly: {anomaly.get('anomaly_score', 0):.3f}"]
                    elif anomaly['type'] == 'suspicious_activity':
                        # Already in correct format
                        suspicious_activities.append(anomaly)
                        continue
                    
                    suspicious_activities.append(activity)
                
                print(f"Converted {len(suspicious_activities)} anomalies to suspicious activities")
            
            # Create alerts for suspicious activities
            if suspicious_activities:
                for activity in suspicious_activities:
                    alert_manager.add_alert(
                        alert_type=activity['type'],
                        description=activity['description'],
                        confidence=activity.get('suspicious_score', activity.get('confidence', 0.7)),
                        timestamp=datetime.now(),
                        video_path=video_path,
                        duration=activity.get('duration'),
                        severity=activity.get('severity', 'high' if activity['type'] in ['loitering', 'abandoned_object'] else 'medium')
                    )
                
                print(f"Created {len(suspicious_activities)} alerts for suspicious activities")
            
            # Get statistics from analysis
            statistics = analysis_results.get('statistics', {})
            
            # Prepare enhanced results with suspicious activities
            enhanced_results = {
                'total_frames': statistics.get('total_frames', 0),
                'suspicious_activities': len(suspicious_activities),
                'activities': suspicious_activities,
                'statistics': statistics,
                'suspicious_activities': {
                    'suspicious_activities': suspicious_activities,
                    'total_suspicious': len(suspicious_activities),
                    'max_suspicious_score': max([act.get('suspicious_score', 0) for act in suspicious_activities]) if suspicious_activities else 0.0
                }
            }
            
            return jsonify({
                'status': 'success',
                'message': f'Video analyzed successfully. Found {len(suspicious_activities)} suspicious activities.',
                'video_path': video_path,
                'analysis_summary': summary,
                'results': enhanced_results
            })
            
        except Exception as e:
            print(f"Error during video processing: {e}")
            return jsonify({
                'status': 'error', 
                'message': f'Error processing video: {str(e)}',
                'video_path': video_path
            })
        
    except Exception as e:
        print(f"Unexpected error in process_video: {e}")
        return jsonify({'status': 'error', 'message': f'Unexpected error: {str(e)}'})

@app.route('/api/video_status/<path:video_path>')
def get_video_status(video_path):
    """Get status of a video file"""
    try:
        # Decode the URL-encoded path
        import urllib.parse
        video_path = urllib.parse.unquote(video_path)
        
        if not os.path.exists(video_path):
            return jsonify({'status': 'error', 'message': 'Video file not found'})
        
        # Get file info
        file_size = os.path.getsize(video_path)
        file_stats = os.stat(video_path)
        
        # Try to get video properties
        try:
            cap = cv2.VideoCapture(video_path)
            if cap.isOpened():
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = int(cap.get(cv2.CAP_PROP_FPS))
                duration = total_frames / fps if fps > 0 else 0
                cap.release()
            else:
                total_frames = fps = duration = 0
        except:
            total_frames = fps = duration = 0
        
        return jsonify({
            'status': 'success',
            'video_path': video_path,
            'file_size': file_size,
            'file_size_mb': round(file_size / (1024 * 1024), 2),
            'created': file_stats.st_ctime,
            'modified': file_stats.st_mtime,
            'video_info': {
                'total_frames': total_frames,
                'fps': fps,
                'duration': duration
            }
        })
        
    except Exception as e:
        return jsonify({'status': 'error', 'message': f'Error getting video status: {str(e)}'})

@app.route('/api/analysis_results/<path:video_path>')
def get_analysis_results(video_path):
    """Get analysis results for a specific video"""
    try:
        # Decode the URL-encoded path
        import urllib.parse
        video_path = urllib.parse.unquote(video_path)
        
        if not os.path.exists(video_path):
            return jsonify({'status': 'error', 'message': 'Video file not found'})
        
        # Look for analysis results file
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        analysis_files = [f for f in os.listdir(config.OUTPUT_DIR) if f.startswith(f'analysis_results_{video_name}_') and f.endswith('.json')]
        
        if not analysis_files:
            return jsonify({'status': 'error', 'message': 'No analysis results found for this video'})
        
        # Get the most recent analysis file
        latest_file = max(analysis_files, key=lambda x: os.path.getctime(os.path.join(config.OUTPUT_DIR, x)))
        analysis_file_path = os.path.join(config.OUTPUT_DIR, latest_file)
        
        with open(analysis_file_path, 'r') as f:
            analysis_results = json.load(f)
        
        return jsonify({
            'status': 'success',
            'analysis_file': latest_file,
            'results': analysis_results
        })
        
    except Exception as e:
        return jsonify({'status': 'error', 'message': f'Error getting analysis results: {str(e)}'})

@app.route('/api/analyze_dataset')
def analyze_dataset():
    """Analyze the UCSD dataset for training"""
    try:
        print("Starting dataset analysis...")
        
        # Check if dataset exists
        if not os.path.exists(config.DATASET_ROOT):
            return jsonify({'status': 'error', 'message': 'Dataset not found'})
        
        # Analyze training data
        train_results = {}
        for dataset_name in ['UCSDped1', 'UCSDped2']:
            train_path = os.path.join(config.DATASET_ROOT, dataset_name, 'Train')
            if os.path.exists(train_path):
                train_folders = [f for f in os.listdir(train_path) if f.startswith('Train')]
                train_results[dataset_name] = {
                    'folders': len(train_folders),
                    'total_frames': 0
                }
                
                # Count frames in first few folders for sample
                for folder in train_folders[:3]:  # Sample first 3 folders
                    folder_path = os.path.join(train_path, folder)
                    if os.path.isdir(folder_path):
                        frames = [f for f in os.listdir(folder_path) if f.endswith('.tif')]
                        train_results[dataset_name]['total_frames'] += len(frames)
        
        # Analyze test data
        test_results = {}
        for dataset_name in ['UCSDped1', 'UCSDped2']:
            test_path = os.path.join(config.DATASET_ROOT, dataset_name, 'Test')
            if os.path.exists(test_path):
                test_folders = [f for f in os.listdir(test_path) if f.startswith('Test')]
                test_results[dataset_name] = {
                    'folders': len(test_folders),
                    'total_frames': 0
                }
                
                # Count frames in first few folders for sample
                for folder in test_folders[:3]:  # Sample first 3 folders
                    folder_path = os.path.join(test_path, folder)
                    if os.path.isdir(folder_path):
                        frames = [f for f in os.listdir(folder_path) if f.endswith('.tif')]
                        test_results[dataset_name]['total_frames'] += len(frames)
        
        dataset_summary = {
            'training_data': train_results,
            'test_data': test_results,
            'total_training_folders': sum(r['folders'] for r in train_results.values()),
            'total_test_folders': sum(r['folders'] for r in test_results.values()),
            'estimated_total_frames': sum(r['total_frames'] for r in train_results.values()) + sum(r['total_frames'] for r in test_results.values())
        }
        
        return jsonify({
            'status': 'success',
            'dataset_summary': dataset_summary,
            'message': 'Dataset analysis complete'
        })
        
    except Exception as e:
        return jsonify({'status': 'error', 'message': f'Error analyzing dataset: {str(e)}'})

if __name__ == '__main__':
    print("Starting Video Anomaly Detection Dashboard...")
    print(f"Dashboard will be available at http://{config.DASHBOARD_HOST}:{config.DASHBOARD_PORT}")
    
    app.run(
        host=config.DASHBOARD_HOST,
        port=config.DASHBOARD_PORT,
        debug=True,
        threaded=True
    ) 