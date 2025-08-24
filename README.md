# CCTV Video Anomaly Detection System

A comprehensive video analysis system that implements the 5-step process for detecting suspicious activities in CCTV videos:

1. **Load Video** → 2. **Detect Objects/Persons** → 3. **Analyze Behavior using ML** → 4. **Flag Anomalies** → 5. **Show Alerts on Dashboard**

## Features

- **Object Detection**: Uses YOLOv8 to detect people, vehicles, and objects in video frames
- **Behavior Analysis**: Identifies suspicious activities like:
  - **Loitering**: Objects staying in view too long
  - **Weird Movement**: Erratic or unusual motion patterns
  - **Abandoned Objects**: Stationary objects that may be suspicious
  - **Crowding**: Multiple people in close proximity
  - **ML Anomalies**: Machine learning-based anomaly detection
- **Real-time Processing**: Processes video frames efficiently
- **Web Dashboard**: Interactive interface for monitoring and alerts
- **Dataset Integration**: Works with UCSD Anomaly Dataset for training

## System Architecture

```
Video Upload → Video Analyzer → Object Detection → Behavior Analysis → Anomaly Detection → Alert Generation → Dashboard Display
```

### Components

- **`video_analyzer.py`**: Main analysis engine implementing the 5-step process
- **`object_detector.py`**: YOLOv8-based object detection
- **`anomaly_detector.py`**: LSTM-based anomaly detection models
- **`dashboard.py`**: Flask web application for monitoring
- **`config.py`**: Configuration settings

## Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd Honeywell
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Verify installation**:
   ```bash
   python test_system.py
   ```

## Usage

### 1. Start the Dashboard

```bash
python dashboard.py
```

The dashboard will be available at `http://localhost:5000`

### 2. Upload and Analyze Video

1. Open the web dashboard
2. Click "Upload Video" button
3. Select a video file (MP4, AVI, MOV, etc.)
4. The system will automatically:
   - Process the video frame by frame
   - Detect objects and persons
   - Analyze behavior patterns
   - Identify anomalies
   - Generate alerts

### 3. Monitor Results

- View real-time alerts on the dashboard
- Check different alert categories (Behavioral, Objects, Activity)
- Monitor video processing status
- Export analysis results

## Dataset Integration

The system is designed to work with the **UCSD Anomaly Dataset**:

- **UCSDped1**: Pedestrian dataset with 34 training and 36 test sequences
- **UCSDped2**: Pedestrian dataset with 16 training and 12 test sequences

### Dataset Structure
```
UCSD_Anomaly_Dataset/
├── UCSD_Anomaly_Dataset.v1p2/
│   ├── UCSDped1/
│   │   ├── Train/ (Train001-Train034)
│   │   └── Test/ (Test001-Test036)
│   └── UCSDped2/
│       ├── Train/ (Train001-Train016)
│       └── Test/ (Test001-Test012)
```

## Configuration

Edit `config.py` to customize:

- **Model paths**: YOLO model and checkpoint locations
- **Detection parameters**: Confidence thresholds, NMS settings
- **Processing settings**: Frame rate, resize dimensions
- **Output paths**: Where to save results and alerts

## API Endpoints

- `POST /api/upload_video`: Upload video for analysis
- `POST /api/process_video`: Process uploaded video
- `GET /api/alerts`: Get all alerts
- `GET /api/analysis_results/<video_path>`: Get analysis results
- `GET /api/analyze_dataset`: Analyze UCSD dataset

## Anomaly Types

### 1. Loitering
- **Detection**: Objects staying in view > 30 seconds
- **Confidence**: Based on duration and movement patterns
- **Severity**: High (potential security threat)

### 2. Weird Movement
- **Detection**: Erratic motion patterns, sudden stops
- **Confidence**: Based on motion variance and consistency
- **Severity**: Medium (unusual behavior)

### 3. Abandoned Objects
- **Detection**: Objects stationary for extended periods
- **Confidence**: Based on stationary duration
- **Severity**: High (potential security risk)

### 4. Crowding
- **Detection**: Multiple people in close proximity
- **Confidence**: Based on proximity and person count
- **Severity**: Medium (safety concern)

### 5. ML Anomalies
- **Detection**: Machine learning model predictions
- **Confidence**: Based on reconstruction error scores
- **Severity**: Variable (depends on model confidence)

## Performance

- **Processing Speed**: ~10 FPS on CPU, faster on GPU
- **Memory Usage**: Optimized for 13-second video clips
- **Accuracy**: High detection rate for common anomalies
- **Scalability**: Can process longer videos with configurable settings

## Troubleshooting

### Common Issues

1. **Model Loading Errors**:
   - Check if YOLOv8 model is downloaded
   - Verify CUDA installation for GPU support

2. **Video Processing Failures**:
   - Ensure video format is supported
   - Check file size limits (500MB max)
   - Verify video file integrity

3. **Dashboard Not Loading**:
   - Check if port 5000 is available
   - Verify Flask installation
   - Check console for error messages

### Debug Mode

Run the test script to diagnose issues:
```bash
python test_system.py
```

## Development

### Adding New Anomaly Types

1. Extend `BehaviorAnalyzer` class in `video_analyzer.py`
2. Add detection logic in `_analyze_behavior_patterns()`
3. Update alert generation in dashboard
4. Test with sample videos

### Customizing Object Detection

1. Modify `ObjectDetector` class in `object_detector.py`
2. Adjust confidence thresholds in `config.py`
3. Add new object classes if needed

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Support

For issues and questions:
1. Check the troubleshooting section
2. Run the test script
3. Review console logs
4. Check system requirements

## System Requirements

- **Python**: 3.8+
- **RAM**: 8GB+ (16GB recommended)
- **Storage**: 10GB+ for models and datasets
- **GPU**: Optional but recommended for faster processing
- **OS**: Windows 10/11, Linux, macOS

---

**Note**: This system is designed for research and development purposes. For production use, ensure proper security measures and compliance with local regulations. 