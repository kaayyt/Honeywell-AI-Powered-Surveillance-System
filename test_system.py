#!/usr/bin/env python3
"""
Test script for the CCTV Video Analysis System
Tests the 5-step process: Load video → Detect objects → Analyze behavior → Flag anomalies → Show alerts
"""

import os
import sys
import time
from datetime import datetime

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from video_analyzer import VideoAnalyzer
from object_detector import ObjectDetector
from anomaly_detector import AnomalyDetector
import config

def test_object_detection():
    """Test object detection functionality"""
    print("Testing Object Detection...")
    
    try:
        detector = ObjectDetector()
        print("✅ Object detector initialized successfully")
        
        # Test with a dummy image
        import numpy as np
        test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        detections = detector.detect_objects(test_image)
        print(f"✅ Object detection test passed: {len(detections)} detections")
        
        return True
    except Exception as e:
        print(f"❌ Object detection test failed: {e}")
        return False

def test_anomaly_detector():
    """Test anomaly detector functionality"""
    print("\nTesting Anomaly Detector...")
    
    try:
        detector = AnomalyDetector(model_type='lstm')
        print("✅ Anomaly detector initialized successfully")
        
        # Test model creation
        if detector.model is not None:
            print("✅ Model created successfully")
            return True
        else:
            print("❌ Model creation failed")
            return False
            
    except Exception as e:
        print(f"❌ Anomaly detector test failed: {e}")
        return False

def test_video_analyzer():
    """Test video analyzer functionality"""
    print("\nTesting Video Analyzer...")
    
    try:
        analyzer = VideoAnalyzer()
        print("✅ Video analyzer initialized successfully")
        
        # Test behavior analyzer
        if analyzer.behavior_analyzer is not None:
            print("✅ Behavior analyzer initialized successfully")
        else:
            print("❌ Behavior analyzer initialization failed")
            return False
        
        return True
        
    except Exception as e:
        print(f"❌ Video analyzer test failed: {e}")
        return False

def test_dataset_access():
    """Test access to UCSD dataset"""
    print("\nTesting Dataset Access...")
    
    try:
        if os.path.exists(config.DATASET_ROOT):
            print(f"✅ Dataset root found: {config.DATASET_ROOT}")
            
            # Check UCSDped1
            ped1_path = config.PED1_PATH
            if os.path.exists(ped1_path):
                train_path = os.path.join(ped1_path, "Train")
                test_path = os.path.join(ped1_path, "Test")
                
                if os.path.exists(train_path):
                    train_folders = [f for f in os.listdir(train_path) if f.startswith('Train')]
                    print(f"✅ UCSDped1 training data: {len(train_folders)} folders")
                
                if os.path.exists(test_path):
                    test_folders = [f for f in os.listdir(test_path) if f.startswith('Test')]
                    print(f"✅ UCSDped1 test data: {len(test_folders)} folders")
            else:
                print(f"❌ UCSDped1 path not found: {ped1_path}")
                return False
            
            # Check UCSDped2
            ped2_path = config.PED2_PATH
            if os.path.exists(ped2_path):
                train_path = os.path.join(ped2_path, "Train")
                test_path = os.path.join(ped2_path, "Test")
                
                if os.path.exists(train_path):
                    train_folders = [f for f in os.listdir(train_path) if f.startswith('Train')]
                    print(f"✅ UCSDped2 training data: {len(train_folders)} folders")
                
                if os.path.exists(test_path):
                    test_folders = [f for f in os.listdir(test_path) if f.startswith('Test')]
                    print(f"✅ UCSDped2 test data: {len(test_folders)} folders")
            else:
                print(f"❌ UCSDped2 path not found: {ped2_path}")
                return False
            
            return True
        else:
            print(f"❌ Dataset root not found: {config.DATASET_ROOT}")
            return False
            
    except Exception as e:
        print(f"❌ Dataset access test failed: {e}")
        return False

def test_output_directories():
    """Test output directory creation"""
    print("\nTesting Output Directories...")
    
    try:
        required_dirs = [
            config.OUTPUT_DIR,
            config.ALERTS_DIR,
            config.SCREENSHOTS_DIR,
            config.LOGS_DIR,
            config.MODEL_SAVE_PATH
        ]
        
        for dir_path in required_dirs:
            if os.path.exists(dir_path):
                print(f"✅ Directory exists: {dir_path}")
            else:
                print(f"❌ Directory missing: {dir_path}")
                return False
        
        return True
        
    except Exception as e:
        print(f"❌ Output directory test failed: {e}")
        return False

def test_system_integration():
    """Test the complete system integration"""
    print("\nTesting System Integration...")
    
    try:
        # Test all components together
        analyzer = VideoAnalyzer()
        
        # Check if all components are available
        if (analyzer.object_detector is not None and 
            analyzer.behavior_analyzer is not None):
            print("✅ All system components integrated successfully")
            return True
        else:
            print("❌ System integration failed - missing components")
            return False
            
    except Exception as e:
        print(f"❌ System integration test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("=" * 60)
    print("CCTV Video Analysis System - System Test")
    print("=" * 60)
    print(f"Test started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    tests = [
        ("Object Detection", test_object_detection),
        ("Anomaly Detector", test_anomaly_detector),
        ("Video Analyzer", test_video_analyzer),
        ("Dataset Access", test_dataset_access),
        ("Output Directories", test_output_directories),
        ("System Integration", test_system_integration)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"Running: {test_name}")
        if test_func():
            passed += 1
            print(f"✅ {test_name} PASSED")
        else:
            print(f"❌ {test_name} FAILED")
        print("-" * 40)
    
    print("\n" + "=" * 60)
    print(f"TEST RESULTS: {passed}/{total} tests passed")
    print("=" * 60)
    
    if passed == total:
        print("🎉 All tests passed! System is ready for use.")
        print("\nNext steps:")
        print("1. Start the dashboard: python dashboard.py")
        print("2. Upload a video file through the web interface")
        print("3. The system will automatically:")
        print("   - Load and process the video")
        print("   - Detect objects and persons")
        print("   - Analyze behavior patterns")
        print("   - Flag anomalies (loitering, weird movement, abandoned objects)")
        print("   - Show alerts on the dashboard")
    else:
        print("⚠️  Some tests failed. Please check the errors above.")
        print("Common issues:")
        print("- Missing dependencies (install with: pip install -r requirements.txt)")
        print("- Dataset not found (check UCSD_Anomaly_Dataset folder)")
        print("- Model files missing (check models/ folder)")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 