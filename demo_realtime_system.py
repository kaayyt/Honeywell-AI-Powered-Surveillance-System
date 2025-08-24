#!/usr/bin/env python3
"""
Enhanced Real-Time Anomaly Detection System Demo
Shows video upload, playback, analysis, and object marking with screenshots
"""
import os
import sys
import time
import json
from datetime import datetime
import config

def print_banner():
    """Print system banner"""
    print("=" * 80)
    print("🚨 ENHANCED REAL-TIME ANOMALY DETECTION SYSTEM")
    print("=" * 80)
    print("Features:")
    print("✅ Live camera monitoring with AI anomaly detection")
    print("✅ Video upload and real-time analysis")
    print("✅ Suspicious activity detection (loitering, weird movements, abandoned objects)")
    print("✅ Automatic screenshot capture with object marking")
    print("✅ Comprehensive statistics and progress tracking")
    print("✅ Beautiful web dashboard with real-time updates")
    print("=" * 80)

def print_usage():
    """Print usage instructions"""
    print("\n📖 USAGE INSTRUCTIONS:")
    print("1. Start the enhanced dashboard:")
    print("   python run_realtime.py --web")
    print()
    print("2. Open your browser to: http://localhost:5001")
    print()
    print("3. Choose your mode:")
    print("   📹 Live Camera: Real-time monitoring with webcam")
    print("   🎥 Video Analysis: Upload and analyze video files")
    print()
    print("4. For video analysis:")
    print("   - Click 'Video Analysis' tab")
    print("   - Drag & drop your video file or click 'Choose Video File'")
    print("   - Click 'Start Analysis' to begin real-time processing")
    print("   - Watch live analysis with object detection and anomaly alerts")
    print("   - View progress, statistics, and captured screenshots")
    print()
    print("5. For live camera:")
    print("   - Click 'Live Camera' tab")
    print("   - Select camera source")
    print("   - Click 'Start Detection'")
    print("   - Monitor real-time anomalies and alerts")

def print_features():
    """Print detailed feature descriptions"""
    print("\n🔍 DETECTION FEATURES:")
    print()
    print("🚨 Suspicious Activity Detection:")
    print("   • Loitering: Objects staying too long in view")
    print("   • Weird Movements: Unusual motion patterns")
    print("   • Abandoned Objects: Stationary objects for extended periods")
    print("   • High Activity: Too many objects in frame")
    print("   • Crowding: Multiple people in unusual proximity")
    print("   • Suspicious Objects: High-confidence dangerous items")
    print()
    print("📊 Real-Time Statistics:")
    print("   • FPS and performance metrics")
    print("   • Frame processing progress")
    print("   • Anomaly detection count")
    print("   • Object detection count")
    print("   • Screenshots captured")
    print()
    print("📸 Automatic Screenshots:")
    print("   • Captured when anomalies detected")
    print("   • Objects marked with bounding boxes")
    print("   • Timestamp and frame information")
    print("   • Alert details and confidence scores")
    print()
    print("🎥 Video Analysis:")
    print("   • Support for MP4, AVI, MOV, MKV, WMV, FLV, WebM")
    print("   • Real-time frame-by-frame analysis")
    print("   • Progress tracking with percentage completion")
    print("   • Results download and export")

def print_api_endpoints():
    """Print available API endpoints"""
    print("\n🌐 API ENDPOINTS:")
    print()
    print("Video Management:")
    print("   POST /api/upload_video          - Upload video file")
    print("   POST /api/start_video_analysis  - Start video analysis")
    print("   POST /api/stop_video_analysis   - Stop video analysis")
    print("   GET  /api/video_analysis_status - Get analysis progress")
    print()
    print("Camera Management:")
    print("   POST /api/start_streaming       - Start camera detection")
    print("   POST /api/stop_streaming        - Stop camera detection")
    print("   GET  /api/streaming_status      - Get camera status")
    print("   GET  /api/camera_sources        - List available cameras")
    print()
    print("Monitoring:")
    print("   GET  /api/alerts/realtime       - Get recent alerts")
    print("   GET  /api/screenshots           - List captured screenshots")
    print("   GET  /video_feed                - Video stream endpoint")
    print("   GET  /screenshots/<filename>    - Download screenshot")

def print_example_workflow():
    """Print example workflow"""
    print("\n🔄 EXAMPLE WORKFLOW:")
    print()
    print("1. 🚀 Start System:")
    print("   python run_realtime.py --web")
    print()
    print("2. 🌐 Open Dashboard:")
    print("   Browser: http://localhost:5001")
    print()
    print("3. 🎥 Upload Video:")
    print("   - Click 'Video Analysis' tab")
    print("   - Drag & drop your CCTV video")
    print("   - Wait for upload confirmation")
    print()
    print("4. 🔍 Start Analysis:")
    print("   - Click 'Start Analysis' button")
    print("   - Watch real-time video playback")
    print("   - See live object detection boxes")
    print("   - Monitor anomaly alerts")
    print()
    print("5. 📊 View Results:")
    print("   - Check analysis progress bar")
    print("   - Review detected anomalies")
    print("   - Browse captured screenshots")
    print("   - Download analysis results")
    print()
    print("6. 📸 Analyze Screenshots:")
    print("   - Click on screenshot thumbnails")
    print("   - View full-size images")
    print("   - See object bounding boxes")
    print("   - Review anomaly details")

def print_troubleshooting():
    """Print troubleshooting tips"""
    print("\n🔧 TROUBLESHOOTING:")
    print()
    print("Camera Issues:")
    print("   • Test camera: python test_camera.py")
    print("   • Try different camera index: --camera 1")
    print("   • Check Windows camera permissions")
    print("   • Close other camera-using applications")
    print()
    print("Video Upload Issues:")
    print("   • Check file format (MP4, AVI, MOV, etc.)")
    print("   • Ensure file size < 500MB")
    print("   • Verify file isn't corrupted")
    print("   • Check browser console for errors")
    print()
    print("Performance Issues:")
    print("   • Reduce video resolution")
    print("   • Use shorter video clips")
    print("   • Close other applications")
    print("   • Check system resources")
    print()
    print("Model Loading Issues:")
    print("   • Verify model file exists: models/ultra_quick_model.pth")
    print("   • Check PyTorch installation")
    print("   • Ensure sufficient disk space")
    print("   • Check model file permissions")

def print_advanced_usage():
    """Print advanced usage options"""
    print("\n⚡ ADVANCED USAGE:")
    print()
    print("Console Mode (Headless):")
    print("   python run_realtime.py --camera 0")
    print("   python run_realtime.py --model models/custom_model.pth")
    print()
    print("Custom Configuration:")
    print("   • Edit config.py for detection parameters")
    print("   • Modify anomaly thresholds")
    print("   • Adjust frame processing rates")
    print("   • Customize alert sensitivity")
    print()
    print("Integration:")
    print("   • Import RealTimeAnomalyDetector class")
    print("   • Use custom alert callbacks")
    print("   • Integrate with existing systems")
    print("   • Extend detection algorithms")
    print()
    print("Multi-Camera Setup:")
    print("   • Run multiple detector instances")
    print("   • Distribute across servers")
    print("   • Load balance processing")
    print("   • Centralized alert management")

def main():
    """Main demo function"""
    print_banner()
    
    while True:
        print("\n" + "="*80)
        print("📋 DEMO MENU:")
        print("1. Usage Instructions")
        print("2. Feature Overview")
        print("3. API Endpoints")
        print("4. Example Workflow")
        print("5. Troubleshooting")
        print("6. Advanced Usage")
        print("7. Start Dashboard")
        print("8. Exit")
        print("="*80)
        
        choice = input("\nSelect option (1-8): ").strip()
        
        if choice == '1':
            print_usage()
        elif choice == '2':
            print_features()
        elif choice == '3':
            print_api_endpoints()
        elif choice == '4':
            print_example_workflow()
        elif choice == '5':
            print_troubleshooting()
        elif choice == '6':
            print_advanced_usage()
        elif choice == '7':
            print("\n🚀 Starting Enhanced Real-Time Dashboard...")
            print("Dashboard will be available at: http://localhost:5001")
            print("Press Ctrl+C to stop")
            print("\nStarting in 3 seconds...")
            time.sleep(3)
            
            try:
                os.system("python run_realtime.py --web")
            except KeyboardInterrupt:
                print("\n🛑 Dashboard stopped by user")
            except Exception as e:
                print(f"❌ Error starting dashboard: {e}")
        elif choice == '8':
            print("\n👋 Thanks for using the Enhanced Real-Time Anomaly Detection System!")
            print("Happy detecting! 🚀")
            break
        else:
            print("❌ Invalid choice. Please select 1-8.")
        
        input("\nPress Enter to continue...")

if __name__ == "__main__":
    main() 