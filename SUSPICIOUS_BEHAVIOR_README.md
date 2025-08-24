# 🚨 Suspicious Behavior Detection System

## Overview

The Enhanced Real-Time Anomaly Detection Dashboard now includes advanced suspicious behavior detection capabilities specifically designed for CCTV surveillance. The system can identify various types of suspicious activities in real-time, including loitering, abandoned objects, and unusual movement patterns.

## 🔍 Detection Capabilities

### 1. **Loitering Detection**
- **What it detects**: People or objects that remain in the same area for extended periods
- **Threshold**: Configurable (default: 30 seconds)
- **Analysis**: Tracks object movement patterns and area coverage
- **Use case**: Identifying potential surveillance, suspicious waiting, or unauthorized presence

### 2. **Abandoned Object Detection**
- **What it detects**: Objects that appear and remain stationary for extended periods
- **Threshold**: Configurable (default: 60 seconds)
- **Target objects**: Backpacks, suitcases, packages, bottles, etc.
- **Use case**: Security threats, lost items, suspicious packages

### 3. **Weird Movement Detection**
- **What it detects**: Unusual motion patterns and erratic behavior
- **Types**:
  - **Erratic Movement**: Sudden speed changes and irregular motion
  - **Frequent Direction Changes**: Objects changing direction rapidly
  - **Sudden Motion Changes**: Abrupt stops, starts, or direction reversals
- **Use case**: Identifying suspicious behavior, potential threats, or unusual activity

### 4. **Suspicious Pattern Detection**
- **What it detects**: Unusual combinations and spatial distributions of objects
- **Patterns**:
  - **Crowded Small Areas**: High activity in confined spaces
  - **Night Activity**: Multiple people detected during low-light conditions
  - **Unusual Object Ratios**: Suspicious combinations of people and vehicles
- **Use case**: Identifying potential gatherings, suspicious meetings, or unusual activity patterns

## 🏗️ System Architecture

### Core Components

1. **SuspiciousBehaviorDetector Class**
   - Main detection engine
   - Object tracking and history management
   - Behavioral pattern analysis
   - Risk assessment algorithms

2. **Object Tracking System**
   - Maintains object history across frames
   - Tracks position, movement, and behavior patterns
   - Generates unique object IDs for consistent tracking

3. **Real-time Analysis Engine**
   - Frame-by-frame behavior analysis
   - Continuous risk level assessment
   - Immediate alert generation

### Integration Points

- **Real-time Dashboard**: Live video analysis and display
- **Video Processing**: Batch analysis of uploaded videos
- **Alert System**: Integration with existing alert management
- **API Endpoints**: RESTful access to detection results

## 📊 Risk Assessment

### Risk Levels

- **Low (Green)**: Normal activity, no suspicious behaviors detected
- **Medium (Yellow)**: Some suspicious activity, moderate risk
- **High (Orange)**: Multiple suspicious behaviors, elevated risk
- **Critical (Red)**: High concentration of suspicious activities, immediate attention required

### Risk Calculation

The system calculates risk based on:
- Number and type of suspicious behaviors
- Confidence levels of detections
- Duration and frequency of suspicious activities
- Spatial distribution and patterns

## 🚀 API Endpoints

### New Endpoints

1. **`/api/suspicious_behavior_analysis`**
   - Get detailed suspicious behavior analysis
   - Returns detection summary and current behaviors
   - Includes risk level assessment

2. **`/api/suspicious_behavior_alerts`**
   - Get real-time suspicious behavior alerts
   - Returns formatted alerts with risk levels
   - Includes detection statistics

3. **`/api/export_suspicious_behavior_log`**
   - Export detection log to text file
   - Includes all detected behaviors and statistics
   - Useful for reporting and analysis

### Enhanced Endpoints

- **`/api/video_analysis_status`**: Now includes suspicious behavior metrics
- **`/api/process_video`**: Enhanced with suspicious behavior detection
- **`/api/stop_video_analysis`**: Resets detector history

## ⚙️ Configuration

### Detection Parameters

```python
config_params = {
    'loitering_threshold': 30.0,        # seconds
    'abandoned_object_threshold': 60.0, # seconds
    'motion_variance_threshold': 1000.0,
    'speed_change_threshold': 50.0,
    'direction_change_threshold': 45.0, # degrees
    'tracking_history_size': 300,       # frames
    'min_tracking_confidence': 0.6,
    'suspicious_area_threshold': 0.1,   # 10% of frame
    'night_mode_threshold': 50          # brightness
}
```

### Performance Tuning

- **Frame Processing**: Analyze every 5th frame for performance
- **Tracking History**: Configurable buffer size for object tracking
- **Confidence Thresholds**: Adjustable detection sensitivity
- **Memory Management**: Automatic cleanup of old tracking data

## 📈 Performance Metrics

### Detection Statistics

- Total frames processed
- Suspicious events detected
- Breakdown by behavior type
- Average processing time
- Active object tracks
- Recent alerts

### Real-time Monitoring

- Live risk level assessment
- Continuous behavior tracking
- Immediate alert generation
- Performance optimization

## 🔧 Usage Examples

### Basic Integration

```python
from suspicious_behavior_detector import SuspiciousBehaviorDetector

# Initialize detector
detector = SuspiciousBehaviorDetector()

# Analyze frame
results = detector.analyze_frame(frame, detections, frame_number, timestamp)

# Check for suspicious behaviors
if results['suspicious_behaviors']:
    print(f"Risk Level: {results['risk_level']}")
    for behavior in results['suspicious_behaviors']:
        print(f"- {behavior['type']}: {behavior['description']}")
```

### Video Processing

```python
# Process uploaded video
@app.route('/api/process_video', methods=['POST'])
def process_video():
    # Initialize detectors
    object_detector = ObjectDetector()
    behavior_detector = SuspiciousBehaviorDetector()
    
    # Process frames
    for frame in video_frames:
        detections = object_detector.detect_objects(frame)
        behavior_analysis = behavior_detector.analyze_frame(
            frame, detections, frame_num, timestamp
        )
        
        # Handle suspicious behaviors
        if behavior_analysis['suspicious_behaviors']:
            # Generate alerts, take screenshots, etc.
            pass
```

## 🧪 Testing

### Test Script

Run the test script to verify functionality:

```bash
python test_suspicious_behavior.py
```

This will:
- Create a test video with simulated suspicious behaviors
- Run detection analysis on the video
- Display detection results and statistics
- Export detection logs

### Test Scenarios

1. **Normal Behavior**: Regular movement patterns
2. **Loitering**: Person staying in same area
3. **Abandoned Object**: Stationary package/backpack
4. **Erratic Movement**: Unusual motion patterns

## 📝 Logging and Reporting

### Detection Logs

- Comprehensive behavior tracking
- Timestamp and frame information
- Confidence scores and risk levels
- Exportable for analysis and reporting

### Alert History

- Real-time alert generation
- Historical alert tracking
- Risk level progression
- Integration with existing alert system

## 🚀 Future Enhancements

### Planned Features

1. **Machine Learning Integration**
   - Behavioral pattern learning
   - Adaptive threshold adjustment
   - False positive reduction

2. **Advanced Analytics**
   - Temporal pattern analysis
   - Predictive behavior modeling
   - Anomaly correlation analysis

3. **Enhanced Object Tracking**
   - Multi-camera tracking
   - Re-identification capabilities
   - Behavior prediction

4. **Custom Rule Engine**
   - User-defined detection rules
   - Configurable thresholds
   - Industry-specific patterns

## 🔒 Security Considerations

### Privacy Protection

- No personal data storage
- Anonymous object tracking
- Configurable data retention
- Secure log export

### System Security

- Input validation
- Error handling
- Resource management
- Performance monitoring

## 📞 Support and Documentation

### Getting Help

- Check the main README for general system information
- Review API documentation for endpoint details
- Test with sample videos to verify functionality
- Monitor logs for debugging information

### Troubleshooting

1. **Detection not working**: Check object detector initialization
2. **High false positives**: Adjust confidence thresholds
3. **Performance issues**: Reduce frame processing frequency
4. **Memory problems**: Decrease tracking history size

---

**Note**: This system is designed for surveillance and security applications. Ensure compliance with local privacy laws and regulations when deploying in production environments. 