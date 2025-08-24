#!/usr/bin/env python3
"""
Startup script for Real-Time Anomaly Detection Dashboard
"""

import os
import sys
import subprocess
import time
import requests

def check_dependencies():
    """Check if required packages are installed"""
    required_packages = [
        'flask', 'opencv-python', 'numpy', 'torch', 'ultralytics'
    ]
    
    missing_packages = []
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print("❌ Missing required packages:")
        for package in missing_packages:
            print(f"   - {package}")
        print("\nInstall with: pip install " + " ".join(missing_packages))
        return False
    
    print("✅ All required packages are installed")
    return True

def start_server():
    """Start the Flask server"""
    print("🚀 Starting Real-Time Anomaly Detection Dashboard...")
    
    try:
        # Start the server
        process = subprocess.Popen([
            sys.executable, 'realtime_dashboard.py'
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        
        # Wait a bit for server to start
        print("⏳ Waiting for server to start...")
        time.sleep(3)
        
        # Check if server is running
        try:
            response = requests.get('http://localhost:5000/health', timeout=5)
            if response.status_code == 200:
                print("✅ Server started successfully!")
                print("🌐 Dashboard available at: http://localhost:5000")
                print("🔍 Test endpoint: http://localhost:5000/test")
                print("📱 Video analysis with live object detection is ready!")
                print("\n📋 Available features:")
                print("   • Live camera monitoring")
                print("   • Video upload and analysis")
                print("   • Real-time object detection (YOLOv8)")
                print("   • Live bounding box overlays")
                print("   • Anomaly detection and alerts")
                print("\n⏹️  Press Ctrl+C to stop the server")
                
                # Keep the script running
                try:
                    process.wait()
                except KeyboardInterrupt:
                    print("\n🛑 Stopping server...")
                    process.terminate()
                    process.wait()
                    print("✅ Server stopped")
                
            else:
                print(f"❌ Server responded with status: {response.status_code}")
                process.terminate()
                
        except requests.exceptions.RequestException:
            print("❌ Server is not responding")
            process.terminate()
            
    except Exception as e:
        print(f"❌ Failed to start server: {e}")

def main():
    """Main function"""
    print("🎯 Real-Time Anomaly Detection Dashboard")
    print("=" * 50)
    
    # Check dependencies
    if not check_dependencies():
        sys.exit(1)
    
    # Start server
    start_server()

if __name__ == "__main__":
    main() 