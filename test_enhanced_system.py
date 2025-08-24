#!/usr/bin/env python3
"""
Test script for Enhanced Real-Time Video Analysis System
Tests all major components to ensure they work correctly
"""

import os
import sys
import time
import json
import numpy as np
import cv2
from pathlib import Path

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_imports():
    """Test if all required modules can be imported"""
    print("🔍 Testing module imports...")
    
    try:
import config
        print("✅ Config module imported successfully")
    except ImportError as e:
        print(f"❌ Config module import failed: {e}")
        return False
    
    try:
        from object_detector import ObjectDetector
        print("✅ Object detector imported successfully")
    except ImportError as e:
        print(f"❌ Object detector import failed: {e}")
        return False
    
    try:
        from anomaly_detector import AnomalyDetector
        print("✅ Anomaly detector imported successfully")
    except ImportError as e:
        print(f"❌ Anomaly detector import failed: {e}")
        return False
    
    try:
        from video_analyzer import VideoAnalyzer
        print("✅ Video analyzer imported successfully")
    except ImportError as e:
        print(f"❌ Video analyzer import failed: {e}")
        return False
    
    try:
        from enhanced_dashboard import RealTimeVideoProcessor
        print("✅ Enhanced dashboard imported successfully")
    except ImportError as e:
        print(f"❌ Enhanced dashboard import failed: {e}")
        return False
    
    return True

def test_config():
    """Test configuration settings"""
    print("\n🔧 Testing configuration...")
    
    try:
        import config
        
        # Check required directories
        required_dirs = [
            config.OUTPUT_DIR,
            config.ALERTS_DIR,
            config.SCREENSHOTS_DIR,
            config.LOGS_DIR
        ]
        
        for dir_path in required_dirs:
            if os.path.exists(dir_path):
                print(f"✅ Directory exists: {dir_path}")
            else:
                print(f"⚠️  Directory missing: {dir_path}")
                os.makedirs(dir_path, exist_ok=True)
                print(f"✅ Created directory: {dir_path}")
        
        # Check configuration values
        print(f"✅ Max file size: {config.DASHBOARD_PORT}")
        print(f"✅ Dashboard port: {config.DASHBOARD_PORT}")
        print(f"✅ Frame dimensions: {config.RESIZE_DIM}")
        
        return True
        
    except Exception as e:
        print(f"❌ Configuration test failed: {e}")
        return False

def test_object_detection():
    """Test object detection functionality"""
    print("\n🎯 Testing object detection...")
    
    try:
        from object_detector import ObjectDetector
        
        # Create detector
        detector = ObjectDetector()
        print("✅ Object detector created")
        
        # Create test image
        test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        print("✅ Test image created")
        
        # Test detection (will be empty on random image, but should not crash)
        detections = detector.detect_objects(test_image)
        print(f"✅ Object detection completed: {len(detections)} detections")
        
        return True
        
    except Exception as e:
        print(f"❌ Object detection test failed: {e}")
        return False

def test_video_analyzer():
    """Test video analyzer functionality"""
    print("\n🎬 Testing video analyzer...")
    
    try:
        from video_analyzer import VideoAnalyzer
        
        # Create analyzer
        analyzer = VideoAnalyzer()
        print("✅ Video analyzer created")
        
        # Test with dummy data
        dummy_frames = [np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8) for _ in range(10)]
        dummy_detections = {i: [] for i in range(10)}
        
        # Test behavior analysis
        from video_analyzer import BehaviorAnalyzer
        behavior_analyzer = BehaviorAnalyzer()
        print("✅ Behavior analyzer created")
        
        # Test simple functions
        bbox = [100, 100, 200, 200]
        center = behavior_analyzer._get_bbox_center(bbox)
        print(f"✅ Bbox center calculation: {center}")
        
        area = behavior_analyzer._calculate_bbox_area(bbox)
        print(f"✅ Bbox area calculation: {area}")
        
        return True
        
    except Exception as e:
        print(f"❌ Video analyzer test failed: {e}")
        return False

def test_enhanced_dashboard():
    """Test enhanced dashboard components"""
    print("\n🌐 Testing enhanced dashboard...")
    
    try:
        from enhanced_dashboard import RealTimeVideoProcessor
        
        # Create processor
        processor = RealTimeVideoProcessor()
        print("✅ Real-time video processor created")
        
        # Test status methods
        status = processor.get_processing_status()
        print(f"✅ Processing status: {status}")
        
        summary = processor.get_analysis_summary()
        print(f"✅ Analysis summary: {summary}")
        
        alerts = processor.get_live_alerts()
        print(f"✅ Live alerts: {len(alerts)} alerts")
        
        return True
        
    except Exception as e:
        print(f"❌ Enhanced dashboard test failed: {e}")
        return False

def test_file_operations():
    """Test file operations and permissions"""
    print("\n📁 Testing file operations...")
    
    try:
        import config
        
        # Test screenshot directory
        test_image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        test_path = os.path.join(config.SCREENSHOTS_DIR, "test_screenshot.jpg")
        
        # Save test image
        cv2.imwrite(test_path, test_image)
        if os.path.exists(test_path):
            print("✅ Screenshot directory writable")
            os.remove(test_path)  # Clean up
        else:
            print("❌ Screenshot directory not writable")
            return False
        
        # Test alerts directory
        test_alert = {"test": "alert", "timestamp": "2024-01-01"}
        test_alert_path = os.path.join(config.ALERTS_DIR, "test_alert.json")
        
        with open(test_alert_path, 'w') as f:
            json.dump(test_alert, f)
        
        if os.path.exists(test_alert_path):
            print("✅ Alerts directory writable")
            os.remove(test_alert_path)  # Clean up
        else:
            print("❌ Alerts directory not writable")
            return False
        
        return True
        
    except Exception as e:
        print(f"❌ File operations test failed: {e}")
        return False

def create_sample_video():
    """Create a sample video for testing"""
    print("\n🎥 Creating sample video for testing...")
    
    try:
        import config
        
        # Create a simple test video
        output_path = os.path.join(config.OUTPUT_DIR, "test_video.mp4")
        
        # Video parameters
        fps = 30
        duration = 5  # 5 seconds
        width, height = 640, 480
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        if not out.isOpened():
            print("❌ Could not create video writer")
            return None
        
        # Generate frames
        for i in range(fps * duration):
            # Create frame with moving rectangle
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            
            # Draw moving rectangle
            x = int((i / (fps * duration)) * (width - 100))
            cv2.rectangle(frame, (x, 200), (x + 100, 300), (0, 255, 0), -1)
            
            # Add text
            cv2.putText(frame, f"Frame {i}", (50, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            out.write(frame)
        
        out.release()
        
        if os.path.exists(output_path):
            file_size = os.path.getsize(output_path) / (1024 * 1024)  # MB
            print(f"✅ Sample video created: {output_path} ({file_size:.2f} MB)")
            return output_path
        else:
            print("❌ Sample video creation failed")
            return None
            
    except Exception as e:
        print(f"❌ Sample video creation failed: {e}")
        return None

def test_video_processing():
    """Test video processing with sample video"""
    print("\n🎬 Testing video processing...")
    
    try:
        # Create sample video
        video_path = create_sample_video()
        if not video_path:
            return False
        
        # Test video analyzer
        from video_analyzer import VideoAnalyzer
        analyzer = VideoAnalyzer()
        
        print("✅ Starting video analysis...")
        results = analyzer.analyze_video(video_path, save_output=True)
        
        if 'error' not in results:
            print("✅ Video analysis completed successfully")
            print(f"   - Frames processed: {results.get('statistics', {}).get('total_frames', 0)}")
            print(f"   - Anomalies detected: {len(results.get('anomalies', []))}")
            print(f"   - Processing time: {results.get('processing_time', 0):.2f}s")
    else:
            print(f"❌ Video analysis failed: {results['error']}")
            return False
        
        return True
        
    except Exception as e:
        print(f"❌ Video processing test failed: {e}")
        return False

def run_all_tests():
    """Run all tests"""
    print("🚀 Starting Enhanced Video Analysis System Tests")
    print("=" * 60)
    
    tests = [
        ("Module Imports", test_imports),
        ("Configuration", test_config),
        ("Object Detection", test_object_detection),
        ("Video Analyzer", test_video_analyzer),
        ("Enhanced Dashboard", test_enhanced_dashboard),
        ("File Operations", test_file_operations),
        ("Video Processing", test_video_processing)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        try:
            success = test_func()
            results.append((test_name, success))
        except Exception as e:
            print(f"❌ Test crashed: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 TEST RESULTS SUMMARY")
    print("=" * 60)
    
    passed = 0
    total = len(results)
    
    for test_name, success in results:
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{status} {test_name}")
        if success:
            passed += 1
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! System is ready to use.")
        return True
        else:
        print("⚠️  Some tests failed. Please check the errors above.")
        return False

if __name__ == "__main__":
    try:
        success = run_all_tests()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\n⏹️  Tests interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n💥 Unexpected error: {e}")
        sys.exit(1) 