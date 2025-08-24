#!/usr/bin/env python3
"""
Startup script for Enhanced Real-Time Video Analysis System
Launches the enhanced dashboard and performs system checks
"""

import os
import sys
import time
import subprocess
from pathlib import Path

def check_dependencies():
    """Check if required dependencies are installed"""
    print("🔍 Checking system dependencies...")
    
    required_packages = [
        'torch', 'torchvision', 'opencv-python', 'numpy', 'Pillow',
        'ultralytics', 'Flask', 'Flask-CORS', 'scikit-learn', 'matplotlib'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
            print(f"✅ {package}")
        except ImportError:
            print(f"❌ {package} - MISSING")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n⚠️  Missing packages: {', '.join(missing_packages)}")
        print("Please install missing packages:")
        print(f"pip install {' '.join(missing_packages)}")
        return False
    
    print("✅ All required packages are installed")
    return True

def check_directories():
    """Check and create required directories"""
    print("\n📁 Checking system directories...")
    
    required_dirs = [
        'output',
        'output/screenshots',
        'output/alerts', 
        'output/logs',
        'models',
        'templates'
    ]
    
    for dir_path in required_dirs:
        if not os.path.exists(dir_path):
            os.makedirs(dir_path, exist_ok=True)
            print(f"✅ Created: {dir_path}")
        else:
            print(f"✅ Exists: {dir_path}")
    
    return True

def check_models():
    """Check if required models are available"""
    print("\n🤖 Checking AI models...")
    
    # Check YOLO model
    try:
        from ultralytics import YOLO
        # This will download YOLOv8n if not present
        model = YOLO('yolov8n.pt')
        print("✅ YOLOv8 model ready")
    except Exception as e:
        print(f"⚠️  YOLO model issue: {e}")
        print("The system will attempt to download the model automatically")
    
    # Check anomaly detection model
    if os.path.exists('models/anomaly_detector.pth'):
        print("✅ Pre-trained anomaly detector found")
    else:
        print("ℹ️  No pre-trained anomaly detector found")
        print("The system will use rule-based detection as fallback")
    
    return True

def start_dashboard():
    """Start the enhanced dashboard"""
    print("\n🚀 Starting Enhanced Video Analysis Dashboard...")
    
    try:
        # Import and start the dashboard
        from enhanced_dashboard import app
        
        print("✅ Dashboard imported successfully")
        print("🌐 Starting web server...")
        print(f"📍 Dashboard will be available at: http://localhost:5000")
        print("📱 Open your web browser and navigate to the URL above")
        print("\n🎯 Features available:")
        print("   • Upload videos (up to 500MB)")
        print("   • Real-time object detection")
        print("   • Anomaly detection and alerts")
        print("   • Live monitoring dashboard")
        print("   • Automatic screenshot capture")
        print("\n⏹️  Press Ctrl+C to stop the server")
        print("=" * 60)
        
        # Start the Flask app
        app.run(
            host='0.0.0.0',
            port=5000,
            debug=False,
            threaded=True
        )
        
    except ImportError as e:
        print(f"❌ Failed to import dashboard: {e}")
        print("Please ensure all dependencies are installed:")
        print("pip install -r requirements_enhanced.txt")
        return False
    except Exception as e:
        print(f"❌ Failed to start dashboard: {e}")
        return False

def main():
    """Main startup function"""
    print("🎥 Enhanced Real-Time Video Analysis System")
    print("=" * 60)
    
    # Check if we're in the right directory
    if not os.path.exists('enhanced_dashboard.py'):
        print("❌ Error: enhanced_dashboard.py not found")
        print("Please run this script from the project root directory")
        return False
    
    # Perform system checks
    if not check_dependencies():
        return False
    
    if not check_directories():
        return False
    
    if not check_models():
        print("⚠️  Some model checks failed, but continuing...")
    
    print("\n✅ System checks completed successfully!")
    
    # Start the dashboard
    return start_dashboard()

if __name__ == "__main__":
    try:
        success = main()
        if not success:
            sys.exit(1)
    except KeyboardInterrupt:
        print("\n\n⏹️  System startup interrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n\n💥 Unexpected error during startup: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1) 