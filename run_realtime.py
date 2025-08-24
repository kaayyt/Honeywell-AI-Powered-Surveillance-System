#!/usr/bin/env python3
"""
Real-Time Anomaly Detection Runner
Simple script to start real-time anomaly detection
"""
import os
import sys
import argparse
import time
from realtime_detector import RealTimeAnomalyDetector
import config

def main():
    parser = argparse.ArgumentParser(description='Real-Time Anomaly Detection System')
    parser.add_argument('--camera', '-c', type=int, default=0, 
                       help='Camera source index (default: 0)')
    parser.add_argument('--model', '-m', type=str, default=None,
                       help='Path to trained model checkpoint')
    parser.add_argument('--web', action='store_true',
                       help='Start web dashboard instead of console mode')
    parser.add_argument('--port', type=int, default=5001,
                       help='Web dashboard port (default: 5001)')
    
    args = parser.parse_args()
    
    # Check if model exists
    if args.model is None:
        args.model = config.CHECKPOINT_PATH
    
    if not os.path.exists(args.model):
        print(f"⚠️  Warning: Model not found at {args.model}")
        print("   Running with object detection only (no AI anomaly detection)")
        args.model = None
    
    if args.web:
        # Start web dashboard
        print("🌐 Starting Real-Time Web Dashboard...")
        print(f"   Dashboard will be available at http://localhost:{args.port}")
        print("   Press Ctrl+C to stop")
        
        try:
            from realtime_dashboard import app
            app.run(host='0.0.0.0', port=args.port, debug=False)
        except KeyboardInterrupt:
            print("\n🛑 Dashboard stopped by user")
        except Exception as e:
            print(f"❌ Error starting dashboard: {e}")
            sys.exit(1)
    
    else:
        # Console mode
        print("🚀 Starting Real-Time Anomaly Detection (Console Mode)")
        print(f"   Camera source: {args.camera}")
        print(f"   Model: {args.model if args.model else 'None (Object detection only)'}")
        print("   Press Ctrl+C to stop")
        print("-" * 50)
        
        try:
            # Initialize detector
            detector = RealTimeAnomalyDetector(
                model_path=args.model,
                camera_source=args.camera
            )
            
            # Set up alert handler
            def alert_handler(alert):
                timestamp = alert['timestamp'].strftime('%H:%M:%S')
                severity = alert['severity'].upper()
                print(f"[{timestamp}] 🚨 {severity} ALERT: {alert['type']}")
                print(f"   {alert['description']}")
                print(f"   Confidence: {alert['confidence']:.3f}")
                print("-" * 30)
            
            detector.set_alert_callback(alert_handler)
            
            # Start detection
            detector.start_detection()
            
            # Monitor and display stats
            start_time = time.time()
            while True:
                time.sleep(2)
                
                # Get performance stats
                stats = detector.get_performance_stats()
                
                # Clear console (works on most terminals)
                os.system('cls' if os.name == 'nt' else 'clear')
                
                # Display header
                runtime = time.time() - start_time
                print(f"🚀 Real-Time Anomaly Detection - Running for {runtime:.0f}s")
                print(f"📹 Camera: {args.camera} | Model: {'Loaded' if args.model else 'None'}")
                print("-" * 50)
                
                # Performance stats
                print(f"📊 Performance:")
                print(f"   FPS: {stats['fps']}")
                print(f"   Frame Buffer: {stats['frame_buffer_size']}")
                print(f"   Frame Queue: {stats['frame_queue_size']}")
                print(f"   Result Queue: {stats['result_queue_size']}")
                print(f"   Status: {'🟢 Running' if stats['is_running'] else '🔴 Stopped'}")
                
                # Recent results
                results = detector.get_latest_results()
                if results:
                    print(f"\n🔍 Latest Detection:")
                    print(f"   Frame: {results['frame_number']}")
                    print(f"   Objects: {len(results['objects'])}")
                    print(f"   Anomalies: {len(results['anomalies'])}")
                    print(f"   Processing Time: {results['processing_time']*1000:.1f}ms")
                    
                    if results['anomalies']:
                        print(f"\n🚨 Recent Anomalies:")
                        for anomaly in results['anomalies'][-3:]:  # Show last 3
                            print(f"   • {anomaly['type']}: {anomaly['description'][:50]}...")
                
                print(f"\n⏰ Runtime: {runtime:.0f}s | Press Ctrl+C to stop")
        
        except KeyboardInterrupt:
            print("\n🛑 Stopping detection...")
            if 'detector' in locals():
                detector.stop_detection()
            print("✅ Detection stopped")
        
        except Exception as e:
            print(f"❌ Error: {e}")
            if 'detector' in locals():
                detector.stop_detection()
            sys.exit(1)

if __name__ == "__main__":
    main() 