"""
Enhanced Real-Time Video Analysis Dashboard
Integrates video upload, real-time processing, anomaly detection, and live monitoring
"""
from flask import Flask, render_template, request, jsonify, send_file, Response
import os
import json
import cv2
import numpy as np
from datetime import datetime, timedelta
import threading
import time
from typing import List, Dict, Optional, Any
import base64
from flask_cors import CORS
import config
from object_detector import ObjectDetector, VideoProcessor
from anomaly_detector import AnomalyDetector
from video_analyzer import VideoAnalyzer
import queue
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

# Configure Flask for large file uploads
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB max
app.config['UPLOAD_FOLDER'] = config.OUTPUT_DIR

class RealTimeVideoProcessor:
    """Real-time video processing with live anomaly detection"""
    
    def __init__(self):
        self.object_detector = ObjectDetector()
        self.anomaly_detector = None
        self.video_analyzer = VideoAnalyzer()
        self.processing_queue = queue.Queue()
        self.is_processing = False
        self.current_video = None
        self.processing_thread = None
        self.analysis_results = {}
        self.live_alerts = []
        self.screenshot_counter = 0
        
        # Load pre-trained anomaly detector if available
        if os.path.exists(config.CHECKPOINT_PATH):
            try:
                self.anomaly_detector = AnomalyDetector(model_type='lstm')
                self.anomaly_detector.load_checkpoint(config.CHECKPOINT_PATH)
                logger.info("Loaded pre-trained anomaly detector")
            except Exception as e:
                logger.warning(f"Could not load anomaly detector: {e}")
    
    def start_processing(self, video_path: str) -> Dict[str, Any]:
        """Start real-time video processing"""
        if self.is_processing:
            self.stop_processing()
        
        self.current_video = video_path
        self.is_processing = True
        self.live_alerts = []
        self.screenshot_counter = 0
        
        # Start processing in background thread
        self.processing_thread = threading.Thread(target=self._process_video_realtime)
        self.processing_thread.daemon = True
        self.processing_thread.start()
        
        return {
            'status': 'success',
            'message': 'Real-time processing started',
            'video_path': video_path
        }
    
    def stop_processing(self):
        """Stop video processing"""
        self.is_processing = False
        if self.processing_thread:
            self.processing_thread.join()
    
    def _process_video_realtime(self):
        """Real-time video processing loop"""
        try:
            cap = cv2.VideoCapture(self.current_video)
            
            if not cap.isOpened():
                logger.error(f"Error opening video: {self.current_video}")
                return
            
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            if fps <= 0:
                fps = 30
            
            frame_count = 0
            frame_buffer = []
            object_tracks = {}
            prev_detections = []
            
            logger.info(f"Starting real-time processing: {fps} FPS")
            
            while self.is_processing:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Process every 3rd frame for real-time performance
                if frame_count % 3 == 0:
                    # Resize frame for consistent processing
                    frame_resized = cv2.resize(frame, config.RESIZE_DIM)
                    
                    # Detect objects
                    detections = self.object_detector.detect_objects(frame_resized)
                    
                    # Track objects
                    tracked_objects = self._track_objects_simple(detections, prev_detections, object_tracks)
                    
                    # Analyze behavior patterns
                    anomalies = self._analyze_realtime_behavior(tracked_objects, frame_count, fps)
                    
                    # Process anomalies and create alerts
                    if anomalies:
                        self._process_realtime_anomalies(anomalies, frame, frame_count, fps)
                    
                    # Update tracking
                    prev_detections = detections
                    object_tracks.update(tracked_objects)
                    
                    # Add frame to buffer for temporal analysis
                    frame_buffer.append({
                        'frame': frame_resized,
                        'detections': detections,
                        'frame_number': frame_count,
                        'timestamp': frame_count / fps
                    })
                    
                    # Keep buffer size manageable
                    if len(frame_buffer) > 30:
                        frame_buffer.pop(0)
                
                frame_count += 1
                
                # Control processing speed
                time.sleep(1.0 / fps)
                
                # Progress update
                if frame_count % 100 == 0:
                    logger.info(f"Processed {frame_count} frames, {len(self.live_alerts)} alerts")
            
            cap.release()
            logger.info("Real-time processing completed")
            
        except Exception as e:
            logger.error(f"Error in real-time processing: {e}")
            self.is_processing = False
    
    def _track_objects_simple(self, detections: List[Dict], prev_detections: List[Dict], 
                             object_tracks: Dict) -> Dict:
        """Simple object tracking using distance-based matching"""
        tracked_objects = {}
        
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
                tracked_objects[best_track_id] = object_tracks[best_track_id] + [detection]
            else:
                # Create new track
                track_id = f"track_{len(object_tracks) + len(tracked_objects)}"
                tracked_objects[track_id] = [detection]
        
        return tracked_objects
    
    def _analyze_realtime_behavior(self, object_tracks: Dict, frame_count: int, fps: int) -> List[Dict]:
        """Analyze behavior patterns in real-time"""
        anomalies = []
        
        for track_id, track in object_tracks.items():
            if len(track) < 5:  # Need minimum frames for analysis
                continue
            
            # Check for loitering
            duration = len(track) / fps
            if duration > config.LOITERING_DURATION_THRESHOLD:
                anomalies.append({
                    'type': 'loitering',
                    'object_id': track_id,
                    'confidence': min(0.95, duration / 60),
                    'duration': duration,
                    'class_name': track[0]['class_name'],
                    'bbox': track[-1]['bbox'],
                    'frame_number': frame_count,
                    'severity': 'high' if duration > 60 else 'medium'
                })
            
            # Check for abandoned objects
            if len(track) >= 10:
                recent_positions = track[-10:]
                positions = [self._get_bbox_center(d['bbox']) for d in recent_positions]
                
                if len(positions) > 1:
                    positions_array = np.array(positions)
                    position_variance = np.var(positions_array, axis=0)
                    total_variance = np.sum(position_variance)
                    
                    if total_variance < 100:  # Very low movement
                        anomalies.append({
                            'type': 'abandoned_object',
                            'object_id': track_id,
                            'confidence': 0.8,
                            'duration_stationary': duration,
                            'class_name': track[0]['class_name'],
                            'bbox': track[-1]['bbox'],
                            'frame_number': frame_count,
                            'severity': 'high'
                        })
            
            # Check for vehicles in restricted areas (park context)
            if track[0]['class_name'] in ['car', 'truck', 'bus', 'motorcycle']:
                # Simple heuristic: if vehicle stays in center area for too long
                center_positions = [self._get_bbox_center(d['bbox']) for d in track[-5:]]
                center_x = np.mean([pos[0] for pos in center_positions])
                center_y = np.mean([pos[1] for pos in center_positions])
                
                # Check if vehicle is in center area (park-like context)
                frame_center_x = config.RESIZE_DIM[0] // 2
                frame_center_y = config.RESIZE_DIM[1] // 2
                
                if (abs(center_x - frame_center_x) < 100 and 
                    abs(center_y - frame_center_y) < 100 and 
                    duration > 10):
                    
                    anomalies.append({
                        'type': 'vehicle_in_restricted_area',
                        'object_id': track_id,
                        'confidence': 0.9,
                        'description': f'Vehicle ({track[0]["class_name"]}) detected in restricted area',
                        'class_name': track[0]['class_name'],
                        'bbox': track[-1]['bbox'],
                        'frame_number': frame_count,
                        'severity': 'high',
                        'location': 'center_area'
                    })
        
        return anomalies
    
    def _process_realtime_anomalies(self, anomalies: List[Dict], frame: np.ndarray, 
                                  frame_count: int, fps: int):
        """Process real-time anomalies and create alerts"""
        for anomaly in anomalies:
            # Take screenshot of anomaly
            screenshot_path = self._take_anomaly_screenshot(frame, anomaly, frame_count)
            
            # Create alert
            alert = {
                'id': len(self.live_alerts),
                'type': anomaly['type'],
                'description': anomaly.get('description', f'{anomaly["type"].replace("_", " ").title()} detected'),
                'confidence': anomaly['confidence'],
                'timestamp': datetime.now().isoformat(),
                'frame_number': frame_count,
                'video_timestamp': frame_count / fps,
                'object_id': anomaly['object_id'],
                'class_name': anomaly['class_name'],
                'bbox': anomaly['bbox'],
                'severity': anomaly.get('severity', 'medium'),
                'screenshot_path': screenshot_path,
                'status': 'active'
            }
            
            self.live_alerts.append(alert)
            logger.info(f"Alert created: {alert['type']} - {alert['description']}")
    
    def _take_anomaly_screenshot(self, frame: np.ndarray, anomaly: Dict, frame_count: int) -> str:
        """Take a screenshot of the anomaly frame"""
        try:
            # Create timestamp
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"anomaly_{anomaly['type']}_{timestamp}_frame{frame_count:06d}.jpg"
            screenshot_path = os.path.join(config.SCREENSHOTS_DIR, filename)
            
            # Draw bounding box on frame
            annotated_frame = frame.copy()
            bbox = anomaly['bbox']
            cv2.rectangle(annotated_frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 0, 255), 3)
            
            # Add text label
            label = f"{anomaly['class_name']}: {anomaly['type']}"
            cv2.putText(annotated_frame, label, (bbox[0], bbox[1] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # Save screenshot
            cv2.imwrite(screenshot_path, annotated_frame)
            self.screenshot_counter += 1
            
            return screenshot_path
            
        except Exception as e:
            logger.error(f"Error taking screenshot: {e}")
            return ""
    
    def _get_bbox_center(self, bbox: List[int]) -> tuple:
        """Get center point of bounding box"""
        center_x = (bbox[0] + bbox[2]) // 2
        center_y = (bbox[1] + bbox[3]) // 2
        return (center_x, center_y)
    
    def get_processing_status(self) -> Dict[str, Any]:
        """Get current processing status"""
        return {
            'is_processing': self.is_processing,
            'current_video': self.current_video,
            'total_alerts': len(self.live_alerts),
            'screenshots_taken': self.screenshot_counter
        }
    
    def get_live_alerts(self) -> List[Dict]:
        """Get current live alerts"""
        return self.live_alerts
    
    def get_analysis_summary(self) -> Dict[str, Any]:
        """Get analysis summary"""
        if not self.live_alerts:
            return {'status': 'No analysis performed'}
        
        # Categorize alerts by type and severity
        alert_types = {}
        severity_counts = {'high': 0, 'medium': 0, 'low': 0}
        
        for alert in self.live_alerts:
            alert_type = alert['type']
            severity = alert.get('severity', 'medium')
            
            if alert_type not in alert_types:
                alert_types[alert_type] = 0
            alert_types[alert_type] += 1
            
            if severity in severity_counts:
                severity_counts[severity] += 1
        
        return {
            'status': 'Analysis in progress' if self.is_processing else 'Analysis completed',
            'total_alerts': len(self.live_alerts),
            'alert_types': alert_types,
            'severity_distribution': severity_counts,
            'screenshots_taken': self.screenshot_counter,
            'is_processing': self.is_processing
        }

# Initialize global objects
video_processor = RealTimeVideoProcessor()

@app.route('/')
def enhanced_dashboard():
    """Enhanced dashboard with real-time video analysis"""
    return render_template('enhanced_dashboard.html')

@app.route('/favicon.ico')
def favicon():
    """Serve favicon to prevent 404 errors"""
    try:
        return send_from_directory('static', 'favicon.ico')
    except FileNotFoundError:
        # If favicon.ico doesn't exist, return a simple 1x1 transparent pixel
        from flask import Response
        import base64
        
        # Create a minimal transparent PNG favicon
        transparent_png = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==')
        
        response = Response(transparent_png, mimetype='image/png')
        response.headers['Cache-Control'] = 'public, max-age=31536000'  # Cache for 1 year
        return response

@app.route('/apple-touch-icon.png')
def apple_touch_icon():
    """Serve Apple touch icon to prevent 404 errors"""
    try:
        return send_from_directory('static', 'apple-touch-icon.png')
    except FileNotFoundError:
        # Return a simple 1x1 transparent pixel if file doesn't exist
        from flask import Response
        import base64
        
        transparent_png = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==')
        
        response = Response(transparent_png, mimetype='image/png')
        response.headers['Cache-Control'] = 'public, max-age=31536000'
        return response

@app.route('/favicon-<size>.png')
def favicon_png(size):
    """Serve PNG favicon variants to prevent 404 errors"""
    try:
        filename = f'favicon-{size}.png'
        return send_from_directory('static', filename)
    except FileNotFoundError:
        # Return a simple 1x1 transparent pixel if file doesn't exist
        from flask import Response
        import base64
        
        transparent_png = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==')
        
        response = Response(transparent_png, mimetype='image/png')
        response.headers['Cache-Control'] = 'public, max-age=31536000'
        return response

@app.route('/site.webmanifest')
def webmanifest():
    """Serve web manifest to prevent 404 errors"""
    try:
        return send_from_directory('static', 'site.webmanifest')
    except FileNotFoundError:
        # Return a minimal web manifest if file doesn't exist
        from flask import Response
        
        manifest = {
            "name": "Real-Time Video Analysis",
            "short_name": "VideoAI",
            "description": "AI-powered real-time video analysis dashboard",
            "start_url": "/",
            "display": "standalone",
            "background_color": "#ffffff",
            "theme_color": "#4facfe",
            "icons": [
                {
                    "src": "/favicon-192x192.png",
                    "sizes": "192x192",
                    "type": "image/png"
                },
                {
                    "src": "/favicon-512x512.png",
                    "sizes": "512x512",
                    "type": "image/png"
                }
            ]
        }
        
        response = Response(json.dumps(manifest), mimetype='application/manifest+json')
        response.headers['Cache-Control'] = 'public, max-age=31536000'
        return response

@app.route('/robots.txt')
def robots_txt():
    """Serve robots.txt to prevent 404 errors"""
    robots_content = """User-agent: *
Disallow: /api/
Allow: /
"""
    response = Response(robots_content, mimetype='text/plain')
    response.headers['Cache-Control'] = 'public, max-age=31536000'
    return response

@app.route('/sitemap.xml')
def sitemap_xml():
    """Serve sitemap.xml to prevent 404 errors"""
    sitemap_content = """<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
    <url>
        <loc>http://localhost:5000/</loc>
        <lastmod>2025-08-24</lastmod>
        <changefreq>daily</changefreq>
        <priority>1.0</priority>
    </url>
</urlset>"""
    response = Response(sitemap_content, mimetype='application/xml')
    response.headers['Cache-Control'] = 'public, max-age=31536000'
    return response

@app.route('/.well-known/appspecific/com.chrome.devtools.json')
def chrome_devtools_json():
    # Return 204 No Content for Chrome DevTools probe
    return '', 204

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
        
        # Check file size
        video_file.seek(0, 2)
        file_size = video_file.tell()
        video_file.seek(0)
        
        max_size = 500 * 1024 * 1024  # 500MB
        if file_size > max_size:
            return jsonify({'status': 'error', 'message': f'File too large. Maximum size: {max_size // (1024*1024)}MB'})
        
        # Save uploaded video
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"uploaded_{timestamp}_{video_file.filename}"
        video_path = os.path.join(config.OUTPUT_DIR, filename)
        
            video_file.save(video_path)
        
        # Get video info
        cap = cv2.VideoCapture(video_path)
        if cap.isOpened():
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = total_frames / fps if fps > 0 else 0
            cap.release()
        else:
            fps = width = height = total_frames = duration = 0
        
        return jsonify({
            'status': 'success',
            'message': 'Video uploaded successfully',
            'video_path': video_path,
            'video_info': {
            'filename': filename,
                'size_mb': round(file_size / (1024 * 1024), 2),
                'fps': fps,
                'resolution': f'{width}x{height}',
                'total_frames': total_frames,
                'duration': round(duration, 2)
            }
        })
        
    except Exception as e:
        logger.error(f"Upload error: {e}")
        return jsonify({'status': 'error', 'message': f'Upload failed: {str(e)}'})

@app.route('/api/start_analysis', methods=['POST'])
def start_analysis():
    """Start real-time video analysis"""
    try:
    data = request.get_json()
    video_path = data.get('video_path')
    
    if not video_path or not os.path.exists(video_path):
            return jsonify({'status': 'error', 'message': 'Invalid video path'})
        
        # Start real-time processing
        result = video_processor.start_processing(video_path)
        
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"Start analysis error: {e}")
        return jsonify({'status': 'error', 'message': f'Failed to start analysis: {str(e)}'})

@app.route('/api/stop_analysis', methods=['POST'])
def stop_analysis():
    """Stop video analysis"""
    try:
        video_processor.stop_processing()
        return jsonify({'status': 'success', 'message': 'Analysis stopped'})
        
    except Exception as e:
        logger.error(f"Stop analysis error: {e}")
        return jsonify({'status': 'error', 'message': f'Failed to stop analysis: {str(e)}'})

@app.route('/api/analysis_status')
def get_analysis_status():
    """Get current analysis status"""
    try:
        status = video_processor.get_processing_status()
        return jsonify(status)
        
    except Exception as e:
        logger.error(f"Status error: {e}")
        return jsonify({'status': 'error', 'message': str(e)})

@app.route('/api/live_alerts')
def get_live_alerts():
    """Get current live alerts"""
    try:
        alerts = video_processor.get_live_alerts()
        return jsonify(alerts)
        
    except Exception as e:
        logger.error(f"Alerts error: {e}")
        return jsonify({'status': 'error', 'message': str(e)})

@app.route('/api/analysis_summary')
def get_analysis_summary():
    """Get analysis summary"""
    try:
        summary = video_processor.get_analysis_summary()
        return jsonify(summary)
        
    except Exception as e:
        logger.error(f"Summary error: {e}")
        return jsonify({'status': 'error', 'message': str(e)})

@app.route('/screenshots/<filename>')
def get_screenshot(filename):
    """Serve screenshot files"""
    screenshot_path = os.path.join(config.SCREENSHOTS_DIR, filename)
    if os.path.exists(screenshot_path):
        return send_file(screenshot_path, mimetype='image/jpeg')
    else:
        return "Screenshot not found", 404

@app.route('/api/video_stream/<path:video_path>')
def video_stream(video_path):
    """Stream video for display"""
    try:
        # Decode URL-encoded path
        import urllib.parse
        video_path = urllib.parse.unquote(video_path)
        
        if not os.path.exists(video_path):
            return "Video not found", 404
        
        def generate():
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                return
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Resize frame for streaming
                frame_resized = cv2.resize(frame, (640, 480))
                
                # Encode frame
                ret, buffer = cv2.imencode('.jpg', frame_resized, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if not ret:
                    continue
                
                # Yield frame data
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
                
                # Control frame rate
                time.sleep(0.033)  # ~30 FPS
            
            cap.release()
        
        return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')
        
    except Exception as e:
        logger.error(f"Video stream error: {e}")
        return "Streaming error", 500

if __name__ == '__main__':
    logger.info("Starting Enhanced Video Analysis Dashboard...")
    logger.info(f"Dashboard will be available at http://{config.DASHBOARD_HOST}:{config.DASHBOARD_PORT}")
    
    app.run(
        host=config.DASHBOARD_HOST,
        port=config.DASHBOARD_PORT,
        debug=True,
        threaded=True
    ) 