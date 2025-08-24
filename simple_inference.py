"""
Simple Inference Script for Ultra-Quick Trained Model
Works with the lightweight model from quick training
"""
import cv2
import numpy as np
import torch
import torch.nn as nn
import os
import argparse
from datetime import datetime
import config

class LightweightLSTM(nn.Module):
    """Lightweight LSTM model matching the training architecture"""
    
    def __init__(self, input_size=3, hidden_size=32, sequence_length=15):
        super(LightweightLSTM, self).__init__()
        
        self.hidden_size = hidden_size
        self.sequence_length = sequence_length
        
        # Single LSTM layer
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True
        )
        
        # Simple projection
        self.projection = nn.Linear(hidden_size, input_size)
        
    def forward(self, x):
        # Encode
        encoded, (h_n, c_n) = self.lstm(x)
        
        # Simple reconstruction
        reconstructed = self.projection(encoded)
        
        return reconstructed, encoded

class SimpleAnomalyDetector:
    """Simple anomaly detector for the lightweight model"""
    
    def __init__(self, model_path: str):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load the lightweight model
        self.model = LightweightLSTM(input_size=3, hidden_size=32, sequence_length=15)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()
        
        print(f"✅ Model loaded successfully from {model_path}")
        print(f"Device: {self.device}")
        
        # Frame buffer for temporal analysis
        self.frame_buffer = []
        self.buffer_size = 15
        
        # Anomaly threshold
        self.anomaly_threshold = 0.001  # Adjusted for the lightweight model
        
    def extract_motion_features(self, frames: list) -> torch.Tensor:
        """Extract motion features from frame list"""
        if len(frames) < 2:
            return torch.zeros(1, 15, 3)
        
        # Convert frames to grayscale and resize
        processed_frames = []
        for frame in frames:
            if isinstance(frame, str):
                # Load from file path
                img = cv2.imread(frame, cv2.IMREAD_GRAYSCALE)
            else:
                # Use frame directly
                img = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Resize to smaller size for speed
            img = cv2.resize(img, (160, 120))  # Smaller size for faster processing
            img = img.astype(np.float32) / 255.0
            processed_frames.append(img)
        
        # Calculate motion features
        motion_features = []
        for i in range(1, len(processed_frames)):
            # Frame difference
            frame_diff = processed_frames[i] - processed_frames[i-1]
            
            # Extract features
            mean_diff = np.mean(frame_diff)
            std_diff = np.std(frame_diff)
            abs_diff = np.mean(np.abs(frame_diff))
            
            motion_features.append([mean_diff, std_diff, abs_diff])
        
        # Pad to sequence length
        while len(motion_features) < 15:
            motion_features.append([0, 0, 0])
        
        # Convert to tensor
        motion_tensor = torch.FloatTensor(motion_features).unsqueeze(0)  # Add batch dimension
        return motion_tensor
    
    def detect_anomaly(self, motion_features: torch.Tensor) -> tuple:
        """Detect anomaly using the trained model"""
        with torch.no_grad():
            # Get reconstruction
            reconstructed, _ = self.model(motion_features.to(self.device))
            
            # Calculate reconstruction error
            error = torch.mean((reconstructed - motion_features.to(self.device)) ** 2)
            
            # Determine if anomaly
            is_anomaly = error.item() > self.anomaly_threshold
            
            return is_anomaly, error.item(), reconstructed
    
    def process_video_file(self, video_path: str, output_path: str = None) -> list:
        """Process a video file for anomaly detection"""
        if not os.path.exists(video_path):
            print(f"❌ Video file not found: {video_path}")
            return []
        
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"❌ Error opening video: {video_path}")
            return []
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"🎬 Processing video: {fps} FPS, {width}x{height}, {total_frames} frames")
        
        # Setup video writer
        video_writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        results = []
        
        # Process frames
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Add frame to buffer
            self.frame_buffer.append(frame)
            if len(self.frame_buffer) > self.buffer_size:
                self.frame_buffer.pop(0)
            
            # Process when we have enough frames
            if len(self.frame_buffer) >= 15:
                # Extract motion features
                motion_features = self.extract_motion_features(self.frame_buffer)
                
                # Detect anomaly
                is_anomaly, error_score, reconstructed = self.detect_anomaly(motion_features)
                
                # Store result
                result = {
                    'frame_number': frame_count,
                    'timestamp': frame_count / fps,
                    'is_anomaly': is_anomaly,
                    'error_score': error_score,
                    'anomaly_confidence': min(1.0, error_score / 0.01)  # Normalize confidence
                }
                results.append(result)
                
                # Draw anomaly indicator on frame
                if is_anomaly:
                    # Red border for anomaly
                    cv2.rectangle(frame, (0, 0), (width-1, height-1), (0, 0, 255), 3)
                    
                    # Anomaly text
                    cv2.putText(frame, f"ANOMALY: {error_score:.6f}", (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    
                    # Save anomalous frame
                    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
                    frame_filename = f"anomaly_{timestamp}.jpg"
                    frame_path = os.path.join(config.SCREENSHOTS_DIR, frame_filename)
                    cv2.imwrite(frame_path, frame)
                    result['screenshot_path'] = frame_path
                
                # Add frame info
                cv2.putText(frame, f"Frame: {frame_count}", (10, height-20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(frame, f"Error: {error_score:.6f}", (10, height-40),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Write to output video
            if video_writer:
                video_writer.write(frame)
            
            frame_count += 1
            
            # Progress update
            if frame_count % 50 == 0:
                print(f"📊 Processed {frame_count}/{total_frames} frames")
        
        cap.release()
        if video_writer:
            video_writer.release()
        
        # Print summary
        anomaly_count = sum(1 for r in results if r['is_anomaly'])
        print(f"\n🎉 Video processing complete!")
        print(f"📊 Total frames: {len(results)}")
        print(f"🚨 Anomalies detected: {anomaly_count}")
        print(f"📈 Anomaly rate: {anomaly_count/len(results)*100:.1f}%")
        
        return results

def main():
    parser = argparse.ArgumentParser(description='Simple Inference with Ultra-Quick Model')
    parser.add_argument('--input', type=str, required=True, help='Input video file path')
    parser.add_argument('--output', type=str, help='Output video file path')
    parser.add_argument('--model', type=str, default='models/ultra_quick_model.pth', help='Model path')
    
    args = parser.parse_args()
    
    # Check if model exists
    if not os.path.exists(args.model):
        print(f"❌ Model not found: {args.model}")
        print("💡 Make sure you've run the ultra-quick training first!")
        return
    
    # Create detector
    print("🚀 Starting Simple Anomaly Detection...")
    detector = SimpleAnomalyDetector(args.model)
    
    # Process video
    results = detector.process_video_file(args.input, args.output)
    
    # Save results
    if results:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        results_file = os.path.join(config.OUTPUT_DIR, f"simple_inference_results_{timestamp}.json")
        
        # Convert numpy types to Python types for JSON serialization
        for result in results:
            result['error_score'] = float(result['error_score'])
            result['anomaly_confidence'] = float(result['anomaly_confidence'])
        
        import json
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"💾 Results saved to: {results_file}")
        
        # Show top anomalies
        anomalies = [r for r in results if r['is_anomaly']]
        if anomalies:
            print(f"\n🚨 Top Anomalies:")
            for i, anomaly in enumerate(anomalies[:5]):  # Show top 5
                print(f"   {i+1}. Frame {anomaly['frame_number']}: Score {anomaly['error_score']:.6f}")

if __name__ == "__main__":
    main() 