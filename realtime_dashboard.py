"""
Enhanced Real-Time Anomaly Detection Dashboard
Supports live camera, video uploads, playback, and real-time analysis
"""
from flask import Flask, render_template, Response, jsonify, request, send_file
import cv2
import numpy as np
import threading
import time
import json
import os
from datetime import datetime
import config
from realtime_detector import RealTimeAnomalyDetector
from dashboard import AlertManager
from suspicious_behavior_detector import SuspiciousBehaviorDetector
import base64
from werkzeug.utils import secure_filename
import uuid

app = Flask(__name__)

# Global objects
alert_manager = AlertManager()
realtime_detector = None
current_camera_source = None
current_video_file = None
suspicious_behavior_detector = None

# Video streaming configuration
streaming_config = {
    'is_streaming': False,
    'camera_source': 0,
    'frame_width': 640,
    'frame_height': 480,
    'fps': 30,
    'quality': 80,
    'mode': 'camera'  # 'camera' or 'video'
}

# Video analysis results
analysis_results = {
    'current_video': None,
    'total_frames': 0,
    'processed_frames': 0,
    'anomalies_detected': 0,
    'objects_detected': 0,
    'screenshots_taken': 0,
    'analysis_progress': 0.0,
    'suspicious_behaviors': [],
    'loitering_events': 0,
    'abandoned_objects': 0,
    'weird_movements': 0,
    'risk_level': 'low'
}

# Allowed video extensions
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'wmv', 'flv', 'webm'}

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def generate_frames():
    """Generate video frames for streaming"""
    global realtime_detector, current_video_file
    
    while streaming_config['is_streaming']:
        try:
            if streaming_config['mode'] == 'camera' and realtime_detector and realtime_detector.is_running:
                # Camera mode - get frames from detector
                frame = None
                
                if hasattr(realtime_detector, 'frame_buffer') and realtime_detector.frame_buffer:
                    latest_frame_data = realtime_detector.frame_buffer[-1]
                    frame = latest_frame_data['frame'].copy()
                else:
                    frame = np.zeros((streaming_config['frame_height'], 
                                    streaming_config['frame_width'], 3), dtype=np.uint8)
                    cv2.putText(frame, "Camera Initializing...", 
                              (streaming_config['frame_width']//2 - 100, streaming_config['frame_height']//2), 
                              cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                
                # Add camera overlays
                frame = add_detection_overlays(frame, realtime_detector.get_latest_results())
                
            elif streaming_config['mode'] == 'video' and current_video_file:
                # Video mode - read from uploaded video with live object detection
                frame = get_video_frame()
                if frame is None:
                    # Video ended, show completion message
                    frame = np.zeros((streaming_config['frame_height'], 
                                    streaming_config['frame_width'], 3), dtype=np.uint8)
                    cv2.putText(frame, "Video Analysis Complete!", 
                              (streaming_config['frame_width']//2 - 150, streaming_config['frame_height']//2), 
                              cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    cv2.putText(frame, f"Anomalies: {analysis_results['anomalies_detected']}", 
                              (streaming_config['frame_width']//2 - 100, streaming_config['frame_height']//2 + 40), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                # Add live object detection overlays for video mode
                if frame is not None:
                    frame = add_live_video_overlays(frame)
                
            else:
                # Waiting mode
                frame = np.zeros((streaming_config['frame_height'], 
                                streaming_config['frame_width'], 3), dtype=np.uint8)
                cv2.putText(frame, "Waiting for video source...", 
                          (streaming_config['frame_width']//2 - 150, streaming_config['frame_height']//2), 
                          cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            # Add status overlays
            frame = add_status_overlays(frame)
            
            # Encode and yield frame
            ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, streaming_config['quality']])
            if ret:
                frame_bytes = buffer.tobytes()
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        
        except Exception as e:
            print(f"Error in video feed generation: {e}")
            # Show error frame
            frame = np.zeros((streaming_config['frame_height'], 
                            streaming_config['frame_width'], 3), dtype=np.uint8)
            cv2.putText(frame, f"Error: {str(e)[:50]}", 
                      (10, streaming_config['frame_height']//2), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, streaming_config['quality']])
            if ret:
                frame_bytes = buffer.tobytes()
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        
        time.sleep(1.0 / streaming_config['fps'])

def add_detection_overlays(frame, results):
    """Add detection overlays to frame"""
    if results and results.get('anomalies'):
        for i, anomaly in enumerate(results['anomalies']):
            # Draw anomaly indicator
            cv2.putText(frame, f"ALERT: {anomaly['type']}", 
                      (10, 30 + i*30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(frame, anomaly['description'][:50], 
                      (10, 60 + i*30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    
    if results and results.get('objects'):
        for obj in results['objects']:
            # Draw bounding box
            bbox = obj.get('bbox', [0, 0, 100, 100])
            x1, y1, x2, y2 = bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label
            label = f"{obj.get('class_name', 'object')}: {obj.get('confidence', 0):.2f}"
            cv2.putText(frame, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    return frame

def add_live_video_overlays(frame):
    """Add live object detection overlays to video frame"""
    global analysis_results
    
    try:
        # Initialize object detector if not exists
        if not hasattr(add_live_video_overlays, 'object_detector'):
            from object_detector import ObjectDetector
            add_live_video_overlays.object_detector = ObjectDetector()
            print("🔍 Initialized object detector for live video analysis")
        
        # Detect objects in current frame
        detections = add_live_video_overlays.object_detector.detect_objects(frame)
        
        # Update analysis results
        if detections:
            analysis_results['objects_detected'] = len(detections)
            
            # Draw bounding boxes and labels for detected objects
            for obj in detections:
                bbox = obj.get('bbox', [])
                if len(bbox) == 4:
                    x1, y1, x2, y2 = bbox
                    
                    # Draw bounding box
                    color = (0, 255, 0)  # Green for normal objects
                    if obj.get('confidence', 0) > 0.8:
                        color = (0, 255, 255)  # Yellow for high confidence
                    if obj.get('class_name') == 'person':
                        color = (255, 0, 0)  # Red for people
                    
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    
                    # Draw label with class name and confidence
                    label = f"{obj.get('class_name', 'object')}: {obj.get('confidence', 0):.2f}"
                    label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                    
                    # Draw label background
                    cv2.rectangle(frame, (x1, y1 - label_size[1] - 10), 
                                (x1 + label_size[0], y1), color, -1)
                    
                    # Draw label text
                    cv2.putText(frame, label, (x1, y1 - 5), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Add frame info overlay
            cv2.putText(frame, f"Objects: {len(detections)}", 
                      (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Add detection status
            if hasattr(get_video_frame, 'frame_count'):
                progress = (get_video_frame.frame_count / get_video_frame.total_frames) * 100
                cv2.putText(frame, f"Progress: {progress:.1f}%", 
                          (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return frame
        
    except Exception as e:
        print(f"Error in live video overlays: {e}")
        return frame

def add_status_overlays(frame):
    """Add status overlays to frame"""
    # Mode indicator
    mode_text = f"Mode: {streaming_config['mode'].upper()}"
    cv2.putText(frame, mode_text, (10, streaming_config['frame_height'] - 60), 
              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Source indicator
    if streaming_config['mode'] == 'camera':
        source_text = f"Camera: {streaming_config['camera_source']}"
    else:
        source_text = f"Video: {os.path.basename(current_video_file) if current_video_file else 'None'}"
    
    # Performance stats
    if realtime_detector:
        stats = realtime_detector.get_performance_stats()
        fps_text = f"FPS: {stats.get('fps', 0)}"
        cv2.putText(frame, fps_text, (10, streaming_config['frame_height'] - 20), 
                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    return frame

def get_video_frame():
    """Get next frame from uploaded video with live object detection"""
    global current_video_file, analysis_results, suspicious_behavior_detector
    
    if not current_video_file or not os.path.exists(current_video_file):
        return None
    
    # Initialize video capture if not exists
    if not hasattr(get_video_frame, 'cap'):
        get_video_frame.cap = cv2.VideoCapture(current_video_file)
        get_video_frame.frame_count = 0
        get_video_frame.total_frames = int(get_video_frame.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        analysis_results['total_frames'] = get_video_frame.total_frames
        
        # Initialize object detector for this video
        if not hasattr(get_video_frame, 'object_detector'):
            try:
                from object_detector import ObjectDetector
                get_video_frame.object_detector = ObjectDetector()
                print("🔍 Initialized object detector for video analysis")
            except Exception as e:
                print(f"Error initializing object detector: {e}")
                get_video_frame.object_detector = None
        
        # Initialize suspicious behavior detector
        if not suspicious_behavior_detector:
            suspicious_behavior_detector = SuspiciousBehaviorDetector()
            print("🚨 Initialized suspicious behavior detector")
    
    cap = get_video_frame.cap
    if not cap.isOpened():
        return None
    
    ret, frame = cap.read()
    if not ret:
        # Video ended
        cap.release()
        delattr(get_video_frame, 'cap')
        return None
    
    # Resize frame
    frame = cv2.resize(frame, (streaming_config['frame_width'], streaming_config['frame_height']))
    
    # Update progress
    get_video_frame.frame_count += 1
    analysis_results['processed_frames'] = get_video_frame.frame_count
    analysis_results['analysis_progress'] = (get_video_frame.frame_count / get_video_frame.total_frames) * 100
    
    # Perform live object detection and suspicious behavior analysis on this frame
    if hasattr(get_video_frame, 'object_detector') and get_video_frame.object_detector:
        try:
            # Detect objects
            detections = get_video_frame.object_detector.detect_objects(frame)
            
            # Update analysis results
            if detections:
                analysis_results['objects_detected'] = len(detections)
                
                # Analyze for suspicious behaviors
                if suspicious_behavior_detector:
                    timestamp = get_video_frame.frame_count / 30.0  # Approximate timestamp
                    behavior_analysis = suspicious_behavior_detector.analyze_frame(
                        frame, detections, get_video_frame.frame_count, timestamp
                    )
                    
                    # Update analysis results with suspicious behaviors
                    if behavior_analysis['suspicious_behaviors']:
                        analysis_results['suspicious_behaviors'] = behavior_analysis['suspicious_behaviors']
                        analysis_results['risk_level'] = behavior_analysis['risk_level']
                        
                        # Count different types of suspicious behaviors
                        for behavior in behavior_analysis['suspicious_behaviors']:
                            if behavior['type'] == 'loitering':
                                analysis_results['loitering_events'] += 1
                            elif behavior['type'] == 'abandoned_object':
                                analysis_results['abandoned_objects'] += 1
                            elif 'movement' in behavior['type']:
                                analysis_results['weird_movements'] += 1
                
                # Draw bounding boxes and labels
                for obj in detections:
                    bbox = obj.get('bbox', [])
                    if len(bbox) == 4:
                        x1, y1, x2, y2 = bbox
                        
                        # Choose color based on object type and confidence
                        color = (0, 255, 0)  # Green for normal objects
                        if obj.get('confidence', 0) > 0.8:
                            color = (0, 255, 255)  # Yellow for high confidence
                        if obj.get('class_name') == 'person':
                            color = (255, 0, 0)  # Red for people
                        elif obj.get('class_name') in ['car', 'truck', 'bus']:
                            color = (255, 165, 0)  # Orange for vehicles
                        
                        # Draw bounding box
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        
                        # Draw label with class name and confidence
                        label = f"{obj.get('class_name', 'object')}: {obj.get('confidence', 0):.2f}"
                        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                        
                        # Draw label background
                        cv2.rectangle(frame, (x1, y1 - label_size[1] - 10), 
                                    (x1 + label_size[0], y1), color, -1)
                        
                        # Draw label text
                        cv2.putText(frame, label, (x1, y1 - 5), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                # Add detection info overlay
                cv2.putText(frame, f"Objects: {len(detections)}", 
                          (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                # Add suspicious behavior overlay
                if analysis_results['suspicious_behaviors']:
                    risk_color = (0, 255, 0)  # Green for low risk
                    if analysis_results['risk_level'] == 'medium':
                        risk_color = (0, 255, 255)  # Yellow
                    elif analysis_results['risk_level'] == 'high':
                        risk_color = (0, 165, 255)  # Orange
                    elif analysis_results['risk_level'] == 'critical':
                        risk_color = (0, 0, 255)  # Red
                    
                    cv2.putText(frame, f"Risk: {analysis_results['risk_level'].upper()}", 
                              (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, risk_color, 2)
                    
                    # Show suspicious behavior count
                    cv2.putText(frame, f"Suspicious: {len(analysis_results['suspicious_behaviors'])}", 
                              (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, risk_color, 2)
                
                # Add progress overlay
                progress = (get_video_frame.frame_count / get_video_frame.total_frames) * 100
                cv2.putText(frame, f"Progress: {progress:.1f}%", 
                          (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                # Add frame counter
                cv2.putText(frame, f"Frame: {get_video_frame.frame_count}/{get_video_frame.total_frames}", 
                          (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        except Exception as e:
            print(f"Error in live object detection: {e}")
    
    return frame

def process_video_frame(frame, frame_number):
    """Process video frame for anomaly detection"""
    global realtime_detector, analysis_results
    
    if not realtime_detector:
        return frame
    
    try:
        # Detect objects
        detections = realtime_detector.object_detector.detect_objects(frame)
        analysis_results['objects_detected'] += len(detections)
        
        # Check for anomalies
        anomalies = []
        
        # High activity detection
        if len(detections) > 5:
            anomalies.append({
                'type': 'high_activity',
                'confidence': min(0.8, len(detections) / 10),
                'description': f'High activity: {len(detections)} objects detected'
            })
        
        # Suspicious object detection
        for det in detections:
            if det.get('confidence', 0) > 0.8:
                anomalies.append({
                    'type': 'suspicious_object',
                    'confidence': det['confidence'],
                    'description': f'Suspicious {det.get("class_name", "object")} detected'
                })
        
        # Add anomalies to results
        if anomalies:
            analysis_results['anomalies_detected'] += len(anomalies)
            
            # Take screenshot of anomalous frame
            take_anomaly_screenshot(frame, frame_number, anomalies)
        
        # Add detection overlays
        frame = add_detection_overlays(frame, {
            'anomalies': anomalies,
            'objects': detections,
            'frame_number': frame_number
        })
        
    except Exception as e:
        print(f"Error processing video frame: {e}")
    
    return frame

def take_anomaly_screenshot(frame, frame_number, anomalies):
    """Take screenshot of frame with anomalies"""
    try:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"anomaly_frame_{frame_number}_{timestamp}.jpg"
        filepath = os.path.join(config.SCREENSHOTS_DIR, filename)
        
        # Save frame
        cv2.imwrite(filepath, frame)
        
        # Create alert
        alert_manager.add_alert(
            alert_type=anomalies[0]['type'],
            description=f"Anomaly detected at frame {frame_number}: {anomalies[0]['description']}",
            confidence=anomalies[0]['confidence'],
            timestamp=datetime.now(),
            frame_path=filepath,
            severity='high' if anomalies[0]['confidence'] > 0.8 else 'medium'
        )
        
        analysis_results['screenshots_taken'] += 1
        
    except Exception as e:
        print(f"Error taking anomaly screenshot: {e}")

@app.route('/')
def index():
    """Main real-time dashboard page"""
    return render_template('realtime_dashboard.html')

@app.route('/test')
def test_endpoint():
    """Test endpoint to verify server is running"""
    return jsonify({
        'status': 'success',
        'message': 'Real-time dashboard server is running!',
        'timestamp': datetime.now().isoformat(),
        'endpoints': [
            '/api/upload_video',
            '/api/process_video',
            '/api/start_video_analysis',
            '/api/video_analysis_status',
            '/api/suspicious_behavior_analysis',
            '/api/suspicious_behavior_alerts',
            '/api/export_suspicious_behavior_log',
            '/video_feed'
        ],
        'features': [
            'Real-time object detection',
            'Suspicious behavior detection',
            'Loitering detection',
            'Abandoned object detection',
            'Weird movement detection',
            'Risk level assessment',
            'Behavior pattern analysis'
        ]
    })

@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'version': '1.0.0'
    })

@app.route('/favicon.ico')
def favicon():
    """Serve favicon.ico"""
    try:
        return send_file('static/favicon.ico', mimetype='image/x-icon')
    except FileNotFoundError:
        # Fallback: create a simple favicon response
        from flask import Response
        import base64
        
        # Simple 1x1 transparent PNG as fallback
        png_data = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==')
        return Response(png_data, mimetype='image/png')

@app.route('/favicon-<size>.png')
def favicon_png(size):
    """Serve PNG favicon files"""
    if size in ['16x16', '32x32']:
        try:
            return send_file(f'static/favicon-{size}.png', mimetype='image/png')
        except FileNotFoundError:
            return "Not found", 404
    return "Not found", 404

@app.route('/apple-touch-icon.png')
def apple_touch_icon():
    """Serve Apple touch icon"""
    try:
        return send_file('static/apple-touch-icon.png', mimetype='image/png')
    except FileNotFoundError:
        return "Not found", 404

@app.route('/site.webmanifest')
def webmanifest():
    """Serve web app manifest"""
    try:
        return send_file('static/site.webmanifest', mimetype='application/manifest+json')
    except FileNotFoundError:
        return "Not found", 404

@app.route('/robots.txt')
def robots_txt():
    """Serve robots.txt"""
    return Response("User-agent: *\nDisallow: /", mimetype='text/plain')

@app.route('/test_upload')
def test_upload():
    """Test upload page for debugging"""
    return send_file('test_upload.html')

@app.route('/api/test')
def test_api():
    """Test API endpoint"""
    return jsonify({
        'status': 'success',
        'message': 'API is working correctly',
        'timestamp': datetime.now().isoformat()
    })

@app.route('/video_feed')
def video_feed():
    """Video streaming endpoint"""
    return Response(generate_frames(),
                   mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/upload_video', methods=['POST'])
def upload_video():
    """Handle video file uploads"""
    global current_video_file, streaming_config
    
    try:
        if 'video' not in request.files:
            return jsonify({'status': 'error', 'message': 'No video file provided'})
        
        video_file = request.files['video']
        if video_file.filename == '':
            return jsonify({'status': 'error', 'message': 'No file selected'})
        
        if not allowed_file(video_file.filename):
            return jsonify({'status': 'error', 'message': 'Invalid file type'})
        
        # Save uploaded video
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"uploaded_{timestamp}_{secure_filename(video_file.filename)}"
        video_path = os.path.join(config.OUTPUT_DIR, filename)
        
        video_file.save(video_path)
        
        # Set as current video
        current_video_file = video_path
        streaming_config['mode'] = 'video'
        
        # Reset analysis results
        analysis_results.update({
            'current_video': filename,
            'total_frames': 0,
            'processed_frames': 0,
            'anomalies_detected': 0,
            'objects_detected': 0,
            'screenshots_taken': 0,
            'analysis_progress': 0.0
        })
        
        return jsonify({
            'status': 'success',
            'message': 'Video uploaded successfully',
            'video_path': video_path,
            'filename': filename
        })
        
    except Exception as e:
        return jsonify({'status': 'error', 'message': f'Upload failed: {str(e)}'})

@app.route('/api/start_video_analysis', methods=['POST'])
def start_video_analysis():
    """Start analyzing uploaded video"""
    global current_video_file, streaming_config
    
    if not current_video_file or not os.path.exists(current_video_file):
        return jsonify({'status': 'error', 'message': 'No video file available'})
    
    try:
        # Start video streaming
        streaming_config['is_streaming'] = True
        streaming_config['mode'] = 'video'
        
        return jsonify({
            'status': 'success',
            'message': 'Video analysis started',
            'video_file': os.path.basename(current_video_file)
        })
        
    except Exception as e:
        return jsonify({'status': 'error', 'message': f'Failed to start analysis: {str(e)}'})

@app.route('/api/stop_video_analysis', methods=['POST'])
def stop_video_analysis():
    """Stop video analysis"""
    global streaming_config, suspicious_behavior_detector
    
    try:
        streaming_config['is_streaming'] = False
        
        # Reset suspicious behavior detector
        if suspicious_behavior_detector:
            suspicious_behavior_detector.clear_history()
            print("🔄 Reset suspicious behavior detector history")
        
        return jsonify({
            'status': 'success',
            'message': 'Video analysis stopped and detector reset'
        })
        
    except Exception as e:
        return jsonify({'status': 'error', 'message': f'Failed to stop analysis: {str(e)}'})

@app.route('/api/video_analysis_status')
def get_video_analysis_status():
    """Get current video analysis status"""
    return jsonify(analysis_results)

@app.route('/api/suspicious_behavior_analysis')
def get_suspicious_behavior_analysis():
    """Get detailed suspicious behavior analysis"""
    global suspicious_behavior_detector
    
    if not suspicious_behavior_detector:
        return jsonify({
            'status': 'error',
            'message': 'Suspicious behavior detector not initialized'
        })
    
    try:
        # Get detection summary
        summary = suspicious_behavior_detector.get_detection_summary()
        
        # Get current suspicious behaviors
        current_behaviors = analysis_results.get('suspicious_behaviors', [])
        
        return jsonify({
            'status': 'success',
            'summary': summary,
            'current_behaviors': current_behaviors,
            'risk_level': analysis_results.get('risk_level', 'low'),
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': f'Failed to get analysis: {str(e)}'
        })

@app.route('/api/start_streaming', methods=['POST'])
def start_streaming():
    """Start real-time camera streaming and anomaly detection"""
    global realtime_detector, streaming_config
    
    try:
        data = request.get_json()
        camera_source = data.get('camera_source', 0)
        
        # Initialize real-time detector
        model_path = config.CHECKPOINT_PATH if os.path.exists(config.CHECKPOINT_PATH) else None
        realtime_detector = RealTimeAnomalyDetector(
            model_path=model_path,
            camera_source=camera_source
        )
        
        # Set up alert callback
        def alert_handler(alert):
            alert_manager.add_alert(
                alert_type=alert['type'],
                description=alert['description'],
                confidence=alert['confidence'],
                timestamp=alert['timestamp'],
                severity=alert['severity']
            )
        
        realtime_detector.set_alert_callback(alert_handler)
        
        # Start detection
        realtime_detector.start_detection()
        
        # Update streaming config
        streaming_config['is_streaming'] = True
        streaming_config['camera_source'] = camera_source
        streaming_config['mode'] = 'camera'
        
        return jsonify({
            'status': 'success',
            'message': 'Real-time detection started',
            'camera_source': camera_source
        })
        
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': f'Failed to start streaming: {str(e)}'
        })

@app.route('/api/stop_streaming', methods=['POST'])
def stop_streaming():
    """Stop real-time video streaming and anomaly detection"""
    global realtime_detector, streaming_config
    
    try:
        if realtime_detector:
            realtime_detector.stop_detection()
            realtime_detector = None
        
        streaming_config['is_streaming'] = False
        
        return jsonify({
            'status': 'success',
            'message': 'Real-time detection stopped'
        })
        
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': f'Failed to stop streaming: {str(e)}'
        })

@app.route('/api/process_video', methods=['POST'])
def process_video():
    """Process uploaded video for object detection and analysis"""
    global current_video_file, analysis_results
    
    try:
        data = request.get_json()
        if not data:
            return jsonify({'status': 'error', 'message': 'No data provided'})
        
        video_path = data.get('video_path')
        print(f"🔍 Received video_path: '{video_path}'")
        print(f"🔍 Current working directory: {os.getcwd()}")
        print(f"🔍 Path exists: {os.path.exists(video_path) if video_path else 'None'}")
        
        if not video_path:
            return jsonify({'status': 'error', 'message': 'No video path provided'})
        
        if not os.path.exists(video_path):
            # Try to find the file in the output directory
            filename = os.path.basename(video_path)
            output_dir = config.OUTPUT_DIR
            alternative_path = os.path.join(output_dir, filename)
            print(f"🔍 Trying alternative path: {alternative_path}")
            
            if os.path.exists(alternative_path):
                video_path = alternative_path
                print(f"✅ Found video at alternative path: {video_path}")
            else:
                return jsonify({
                    'status': 'error', 
                    'message': f'Video file not found. Tried: {video_path} and {alternative_path}'
                })
        
        print(f"✅ Starting video processing for: {video_path}")
        
        # Initialize object detector
        try:
            from object_detector import ObjectDetector
            object_detector = ObjectDetector()
            print("🔍 Object detector initialized")
        except Exception as e:
            return jsonify({
                'status': 'error', 
                'message': f'Failed to initialize object detector: {str(e)}'
            })
        
        # Initialize suspicious behavior detector
        try:
            suspicious_behavior_detector = SuspiciousBehaviorDetector()
            print("🚨 Suspicious behavior detector initialized")
        except Exception as e:
            return jsonify({
                'status': 'error', 
                'message': f'Failed to initialize suspicious behavior detector: {str(e)}'
            })
        
        # Process video frames for object detection
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                return jsonify({'status': 'error', 'message': 'Cannot open video file'})
            
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            
            print(f"Processing video: {fps} FPS, {total_frames} frames")
            
            frame_count = 0
            all_detections = []
            suspicious_activities = []
            
            # Process every 5th frame for performance
            frame_interval = 5
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                if frame_count % frame_interval == 0:
                    # Detect objects in frame
                    detections = object_detector.detect_objects(frame)
                    
                    if detections:
                        all_detections.extend(detections)
                        
                        # Analyze for suspicious behaviors
                        timestamp = frame_count / fps if fps > 0 else frame_count / 30.0
                        behavior_analysis = suspicious_behavior_detector.analyze_frame(
                            frame, detections, frame_count, timestamp
                        )
                        
                        # Add suspicious behaviors to results
                        if behavior_analysis['suspicious_behaviors']:
                            for behavior in behavior_analysis['suspicious_behaviors']:
                                suspicious_activities.append({
                                    'type': behavior['type'],
                                    'confidence': behavior.get('confidence', 0.5),
                                    'description': behavior['description'],
                                    'frame': frame_count,
                                    'bbox': behavior.get('bbox', []),
                                    'details': behavior
                                })
                        
                        # Legacy suspicious activity detection
                        for det in detections:
                            if det.get('confidence', 0) > 0.8:
                                suspicious_activities.append({
                                    'type': 'high_confidence_object',
                                    'confidence': det['confidence'],
                                    'description': f'High confidence {det.get("class_name", "object")} detected',
                                    'frame': frame_count,
                                    'bbox': det.get('bbox', [])
                                })
                        
                        # High activity detection
                        if len(detections) > 5:
                            suspicious_activities.append({
                                'type': 'high_activity',
                                'confidence': min(0.9, len(detections) / 10),
                                'description': f'High activity: {len(detections)} objects detected',
                                'frame': frame_count
                            })
                
                frame_count += 1
                
                # Progress update
                if frame_count % 100 == 0:
                    print(f"Processed {frame_count}/{total_frames} frames")
            
            cap.release()
            
            # Update analysis results
            analysis_results.update({
                'total_frames': total_frames,
                'processed_frames': total_frames,
                'objects_detected': len(all_detections),
                'anomalies_detected': len(suspicious_activities),
                'analysis_progress': 100.0
            })
            
            print(f"Processing complete. Found {len(all_detections)} objects, {len(suspicious_activities)} suspicious activities")
            
            return jsonify({
                'status': 'success',
                'message': f'Video processed successfully. Found {len(all_detections)} objects and {len(suspicious_activities)} suspicious activities.',
                'video_path': video_path,
                'results': {
                    'total_frames': total_frames,
                    'total_objects': len(all_detections),
                    'suspicious_activities': len(suspicious_activities),
                    'activities': suspicious_activities
                }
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

@app.route('/api/streaming_status')
def get_streaming_status():
    """Get current streaming status"""
    global realtime_detector
    
    status = {
        'is_streaming': streaming_config['is_streaming'],
        'mode': streaming_config['mode'],
        'camera_source': streaming_config['camera_source'],
        'detector_running': realtime_detector.is_running if realtime_detector else False
    }
    
    if realtime_detector:
        stats = realtime_detector.get_performance_stats()
        status.update(stats)
    
    return jsonify(status)

@app.route('/api/alerts/realtime')
def get_realtime_alerts():
    """Get real-time alerts"""
    recent_alerts = alert_manager.get_recent_alerts(hours=1)
    return jsonify(recent_alerts)

@app.route('/api/suspicious_behavior_alerts')
def get_suspicious_behavior_alerts():
    """Get real-time suspicious behavior alerts"""
    global suspicious_behavior_detector
    
    if not suspicious_behavior_detector:
        return jsonify({
            'status': 'error',
            'message': 'Suspicious behavior detector not initialized'
        })
    
    try:
        # Get current suspicious behaviors
        current_behaviors = analysis_results.get('suspicious_behaviors', [])
        
        # Get detection summary
        summary = suspicious_behavior_detector.get_detection_summary()
        
        # Format alerts
        alerts = []
        for behavior in current_behaviors:
            alert = {
                'type': behavior['type'],
                'description': behavior['description'],
                'confidence': behavior.get('confidence', 0.5),
                'timestamp': behavior.get('timestamp', time.time()),
                'risk_level': analysis_results.get('risk_level', 'low'),
                'object_id': behavior.get('object_id', 'unknown'),
                'class_name': behavior.get('class_name', 'unknown')
            }
            alerts.append(alert)
        
        return jsonify({
            'status': 'success',
            'alerts': alerts,
            'summary': summary,
            'risk_level': analysis_results.get('risk_level', 'low'),
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': f'Failed to get alerts: {str(e)}'
        })

@app.route('/api/camera_sources')
def get_camera_sources():
    """Get available camera sources"""
    sources = []
    
    # Test common camera sources
    for i in range(5):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            sources.append({
                'index': i,
                'name': f'Camera {i}',
                'available': True
            })
            cap.release()
        else:
            sources.append({
                'index': i,
                'name': f'Camera {i}',
                'available': False
            })
    
    # Add IP camera option
    sources.append({
        'index': 'ip',
        'name': 'IP Camera',
        'available': True
    })
    
    return jsonify(sources)

@app.route('/api/screenshots')
def get_screenshots():
    """Get list of taken screenshots"""
    try:
        screenshots = []
        if os.path.exists(config.SCREENSHOTS_DIR):
            for filename in os.listdir(config.SCREENSHOTS_DIR):
                if filename.endswith(('.jpg', '.png')):
                    filepath = os.path.join(config.SCREENSHOTS_DIR, filename)
                    file_stats = os.stat(filepath)
                    screenshots.append({
                        'filename': filename,
                        'path': filepath,
                        'size': file_stats.st_size,
                        'created': datetime.fromtimestamp(file_stats.st_ctime).isoformat()
                    })
        
        return jsonify(screenshots)
        
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

@app.route('/screenshots/<filename>')
def get_screenshot(filename):
    """Serve screenshot files"""
    screenshot_path = os.path.join(config.SCREENSHOTS_DIR, filename)
    if os.path.exists(screenshot_path):
        return send_file(screenshot_path, mimetype='image/jpeg')
    else:
        return "Screenshot not found", 404

@app.route('/api/export_suspicious_behavior_log', methods=['POST'])
def export_suspicious_behavior_log():
    """Export suspicious behavior detection log"""
    global suspicious_behavior_detector
    
    if not suspicious_behavior_detector:
        return jsonify({
            'status': 'error',
            'message': 'Suspicious behavior detector not initialized'
        })
    
    try:
        # Generate filename with timestamp
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"suspicious_behavior_log_{timestamp}.txt"
        filepath = os.path.join(config.OUTPUT_DIR, filename)
        
        # Export log
        suspicious_behavior_detector.export_detection_log(filepath)
        
        return jsonify({
            'status': 'success',
            'message': 'Suspicious behavior log exported successfully',
            'filename': filename,
            'filepath': filepath
        })
        
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': f'Failed to export log: {str(e)}'
        })

if __name__ == '__main__':
    print("Starting Enhanced Real-Time Anomaly Detection Dashboard...")
    print(f"Dashboard will be available at http://{config.DASHBOARD_HOST}:{config.DASHBOARD_PORT + 1}")
    
    app.run(
        host=config.DASHBOARD_HOST,
        port=config.DASHBOARD_PORT + 1,
        debug=True,
        threaded=True
    ) 