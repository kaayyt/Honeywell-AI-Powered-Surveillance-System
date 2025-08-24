# 🚨 Real-Time Anomaly Detection System

This system provides **real-time video anomaly detection** using your trained AI models. It can process live video streams from webcams, IP cameras, or video files and detect anomalies in real-time.

## ✨ Features

- **Real-time video processing** with live anomaly detection
- **Multiple camera support** (webcam, IP camera, video files)
- **AI-powered detection** using your trained LSTM/Autoencoder models
- **Object detection** with YOLO for suspicious activity identification
- **Live web dashboard** with video streaming and alerts
- **Console mode** for headless operation
- **Performance monitoring** with FPS and processing time tracking
- **Alert system** with real-time notifications

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements_realtime.txt
```

### 2. Run Real-Time Detection

#### Console Mode (Recommended for testing)
```bash
python run_realtime.py
```

#### Web Dashboard Mode
```bash
python run_realtime.py --web
```

#### With Custom Camera
```bash
python run_realtime.py --camera 1  # Use camera index 1
```

#### With Custom Model
```bash
python run_realtime.py --model path/to/your/model.pth
```

## 📹 Camera Sources

The system supports multiple camera sources:

- **Default webcam**: `--camera 0` (most common)
- **Secondary camera**: `--camera 1`, `--camera 2`, etc.
- **IP camera**: Use URL like `rtsp://username:password@ip:port/stream`
- **Video file**: Process pre-recorded videos in real-time

## 🎯 Detection Types

### AI-Powered Anomalies (if model loaded)
- **Temporal anomalies**: Unusual motion patterns over time
- **Behavioral anomalies**: Suspicious activity sequences
- **Motion anomalies**: Sudden changes in motion intensity

### Object Detection Based
- **High activity**: Too many objects in frame
- **Crowding**: Multiple people in unusual proximity
- **Suspicious objects**: Weapons, dangerous items
- **Loitering**: Objects staying too long in view
- **Abandoned objects**: Stationary objects for extended periods

## 🖥️ Web Dashboard

The web dashboard provides:

- **Live video streaming** with anomaly overlays
- **Real-time alerts** and notifications
- **Performance metrics** (FPS, processing time)
- **Camera controls** and configuration
- **Alert history** and management

Access at: `http://localhost:5001`

## ⚙️ Configuration

### Performance Tuning

Edit `config.py` to adjust:

```python
# Detection parameters
ANOMALY_THRESHOLD = 0.7        # Lower = more sensitive
CONFIDENCE_THRESHOLD = 0.5     # Object detection confidence
FRAME_RATE = 10                # Processing FPS
RESIZE_DIM = (640, 480)        # Frame resolution

# Model parameters
SEQUENCE_LENGTH = 30           # Frames for temporal analysis
HIDDEN_SIZE = 128              # LSTM hidden layer size
```

### Real-Time Parameters

In `realtime_detector.py`:

```python
self.frame_skip = 2            # Process every Nth frame
self.sequence_length = 30      # Temporal analysis window
self.alert_cooldown = 5.0      # Seconds between similar alerts
```

## 🔧 Advanced Usage

### Custom Alert Handlers

```python
from realtime_detector import RealTimeAnomalyDetector

def custom_alert_handler(alert):
    # Send to external system
    # Log to database
    # Trigger notifications
    print(f"ALERT: {alert['type']} - {alert['description']}")

detector = RealTimeAnomalyDetector()
detector.set_alert_callback(custom_alert_handler)
```

### Integration with Existing Systems

```python
# Import your existing components
from dashboard import AlertManager
from anomaly_detector import AnomalyDetector

# Use them with real-time detection
alert_manager = AlertManager()
detector = RealTimeAnomalyDetector()
```

### Performance Optimization

1. **Reduce frame resolution** in `config.py`
2. **Increase frame skip** in `realtime_detector.py`
3. **Use GPU acceleration** with CUDA-enabled PyTorch
4. **Process fewer frames** by adjusting `FRAME_RATE`

## 📊 Monitoring & Metrics

### Performance Indicators

- **FPS**: Frames processed per second
- **Processing Time**: Time per frame analysis
- **Frame Buffer**: Queued frames for analysis
- **Detection Rate**: Anomalies detected per minute

### Alert Statistics

- **Alert Count**: Total anomalies detected
- **Severity Distribution**: High/Medium/Low priority alerts
- **Type Distribution**: Different anomaly categories
- **Response Time**: Time from detection to alert

## 🚨 Troubleshooting

### Common Issues

#### Camera Not Working
```bash
# Test camera access
python -c "import cv2; cap = cv2.VideoCapture(0); print(cap.isOpened())"
```

#### Model Loading Failed
```bash
# Check model path
ls -la models/
# Verify PyTorch installation
python -c "import torch; print(torch.__version__)"
```

#### Low Performance
- Reduce frame resolution
- Increase frame skip
- Use GPU acceleration
- Close other applications

#### Memory Issues
- Reduce sequence length
- Lower frame buffer size
- Process fewer frames per second

### Debug Mode

Enable detailed logging:

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## 🔒 Security Considerations

- **Camera access**: Ensure proper permissions
- **Network security**: Use HTTPS for web dashboard
- **Model security**: Protect trained models
- **Data privacy**: Handle video streams appropriately

## 📈 Scaling & Production

### Multi-Camera Setup

```python
# Run multiple detectors
detector1 = RealTimeAnomalyDetector(camera_source=0)
detector2 = RealTimeAnomalyDetector(camera_source=1)

detector1.start_detection()
detector2.start_detection()
```

### Load Balancing

- Use multiple GPU instances
- Distribute cameras across servers
- Implement queue-based processing

### Monitoring & Alerting

- Integrate with monitoring systems (Prometheus, Grafana)
- Set up alert thresholds
- Log to centralized systems

## 🤝 Contributing

To extend the system:

1. **Add new anomaly types** in `_detect_behavioral_anomalies()`
2. **Implement custom models** by extending `AnomalyDetector`
3. **Add new camera sources** in `_capture_frames()`
4. **Enhance web interface** in `templates/realtime_dashboard.html`

## 📚 API Reference

### RealTimeAnomalyDetector

```python
detector = RealTimeAnomalyDetector(
    model_path="path/to/model.pth",
    camera_source=0
)

# Methods
detector.start_detection()
detector.stop_detection()
detector.get_performance_stats()
detector.get_latest_results()
detector.set_alert_callback(func)
```

### Web API Endpoints

- `POST /api/start_streaming` - Start detection
- `POST /api/stop_streaming` - Stop detection
- `GET /api/streaming_status` - Get status
- `GET /api/alerts/realtime` - Get recent alerts
- `GET /video_feed` - Video stream

## 📄 License

This system extends your existing anomaly detection framework. Use according to your project's license terms.

## 🆘 Support

For issues and questions:

1. Check the troubleshooting section
2. Review error logs
3. Verify system requirements
4. Test with simple camera setup first

---

**Happy Real-Time Anomaly Detection! 🚀** 