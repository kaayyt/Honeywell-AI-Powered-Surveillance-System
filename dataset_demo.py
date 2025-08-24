"""
UCSD Dataset Demo for AI Surveillance System
Converts TIF sequences to video and demonstrates anomaly detection
"""
import cv2
import numpy as np
import os
import glob
from pathlib import Path
import config
from video_analyzer import VideoAnalyzer
from datetime import datetime

def convert_tif_sequence_to_video(tif_folder: str, output_video: str, fps: int = 30):
    """Convert a sequence of TIF files to MP4 video"""
    print(f"Converting TIF sequence from {tif_folder} to {output_video}")
    
    # Get all TIF files and sort them
    tif_files = sorted(glob.glob(os.path.join(tif_folder, "*.tif")))
    
    if not tif_files:
        print(f"No TIF files found in {tif_folder}")
        return False
    
    # Read first image to get dimensions
    first_image = cv2.imread(tif_files[0])
    if first_image is None:
        print(f"Could not read first image: {tif_files[0]}")
        return False
    
    height, width, layers = first_image.shape
    
    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))
    
    print(f"Processing {len(tif_files)} frames...")
    
    for i, tif_file in enumerate(tif_files):
        # Read TIF image
        img = cv2.imread(tif_file)
        if img is not None:
            # Convert to RGB if needed
            if len(img.shape) == 3 and img.shape[2] == 3:
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            else:
                img_rgb = img
            
            # Write frame
            out.write(img_rgb)
            
            if i % 50 == 0:
                print(f"Processed {i}/{len(tif_files)} frames")
    
    out.release()
    print(f"Video saved to: {output_video}")
    return True

def demo_ucsd_dataset():
    """Demonstrate anomaly detection on UCSD dataset"""
    print("=" * 60)
    print("UCSD Dataset Anomaly Detection Demo")
    print("=" * 60)
    
    # Initialize video analyzer
    print("Initializing Video Analyzer...")
    analyzer = VideoAnalyzer()
    
    # Define dataset paths
    dataset_root = "UCSD_Anomaly_Dataset/UCSD_Anomaly_Dataset.v1p2"
    test_folders = [
        "UCSDped1/Test/Test001",
        "UCSDped1/Test/Test002", 
        "UCSDped2/Test/Test001",
        "UCSDped2/Test/Test002"
    ]
    
    # Process each test sequence
    for test_folder in test_folders:
        full_path = os.path.join(dataset_root, test_folder)
        if not os.path.exists(full_path):
            print(f"Test folder not found: {full_path}")
            continue
            
        print(f"\nProcessing: {test_folder}")
        
        # Convert TIF sequence to video
        output_video = f"output/ucsd_demo_{test_folder.replace('/', '_')}.mp4"
        os.makedirs(os.path.dirname(output_video), exist_ok=True)
        
        if convert_tif_sequence_to_video(full_path, output_video):
            # Analyze the video for anomalies
            print(f"Analyzing video for anomalies: {output_video}")
            
            try:
                # Process video and detect anomalies
                results = analyzer.analyze_video(output_video)
                
                if results and 'anomalies' in results:
                    anomalies = results['anomalies']
                    print(f"Detected {len(anomalies)} anomalies:")
                    
                    for i, anomaly in enumerate(anomalies[:5]):  # Show first 5
                        print(f"  {i+1}. {anomaly['type']} - Confidence: {anomaly['confidence']:.2f}")
                        
                        if 'description' in anomaly:
                            print(f"     Description: {anomaly['description']}")
                        
                        if 'bbox' in anomaly:
                            print(f"     Location: {anomaly['bbox']}")
                
                print(f"Analysis complete for {test_folder}")
                
            except Exception as e:
                print(f"Error analyzing video: {e}")
        
        print("-" * 40)
    
    print("\nDemo completed! Check the output directory for results.")
    print("Dashboard available at: http://localhost:5000")

def create_sample_video():
    """Create a sample video for demonstration"""
    print("Creating sample demonstration video...")
    
    # Create a simple video with moving objects
    width, height = 640, 480
    fps = 30
    duration = 10  # 10 seconds
    
    output_file = "output/sample_demo_video.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_file, fourcc, fps, (width, height))
    
    for frame_num in range(fps * duration):
        # Create frame
        frame = np.ones((height, width, 3), dtype=np.uint8) * 255
        
        # Add moving rectangle (simulating person)
        x = int(50 + frame_num * 2) % (width - 100)
        y = int(200 + np.sin(frame_num * 0.1) * 50)
        cv2.rectangle(frame, (x, y), (x + 50, y + 100), (0, 0, 255), -1)
        
        # Add stationary object (simulating abandoned item)
        cv2.rectangle(frame, (400, 300), (450, 350), (255, 0, 0), -1)
        
        # Add text
        cv2.putText(frame, f"Frame: {frame_num}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        
        out.write(frame)
    
    out.release()
    print(f"Sample video created: {output_file}")
    return output_file

if __name__ == "__main__":
    print("AI Surveillance System - UCSD Dataset Demo")
    print("=" * 50)
    
    # Create sample video first
    sample_video = create_sample_video()
    
    # Process UCSD dataset
    demo_ucsd_dataset()
    
    print("\n" + "=" * 50)
    print("Demo completed successfully!")
    print("Check the dashboard at: http://localhost:5000")
    print("Sample video available at:", sample_video) 