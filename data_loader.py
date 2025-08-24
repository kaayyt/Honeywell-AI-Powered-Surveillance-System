"""
Data loader for UCSD Anomaly Dataset
Handles frame extraction, ground truth parsing, and data preprocessing
"""
import os
import numpy as np
import cv2
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from tqdm import tqdm
import re
from typing import List, Tuple, Dict, Optional
import config

class UCSDDataset(Dataset):
    """Dataset class for UCSD Anomaly Detection"""
    
    def __init__(self, data_path: str, split: str = 'train', sequence_length: int = 30):
        """
        Args:
            data_path: Path to UCSD dataset (UCSDped1 or UCSDped2)
            split: 'train' or 'test'
            sequence_length: Number of consecutive frames to analyze
        """
        self.data_path = data_path
        self.split = split
        self.sequence_length = sequence_length
        
        # Get video directories
        if split == 'train':
            self.video_dirs = [d for d in os.listdir(os.path.join(data_path, 'Train')) 
                             if d.startswith('Train')]
            self.base_path = os.path.join(data_path, 'Train')
        else:
            self.video_dirs = [d for d in os.listdir(os.path.join(data_path, 'Test')) 
                             if d.startswith('Test') and not d.endswith('_gt')]
            self.base_path = os.path.join(data_path, 'Test')
        
        # Load ground truth for test set
        self.ground_truth = {}
        if split == 'test':
            self._load_ground_truth()
        
        # Prepare frame sequences
        self.sequences = self._prepare_sequences()
        
    def _load_ground_truth(self):
        """Load ground truth annotations from MATLAB files"""
        if 'UCSDped1' in self.data_path:
            gt_file = os.path.join(self.data_path, 'Test', 'UCSDped1.m')
        else:
            gt_file = os.path.join(self.data_path, 'Test', 'UCSDped2.m')
            
        if os.path.exists(gt_file):
            with open(gt_file, 'r') as f:
                content = f.read()
                
            # Parse MATLAB format: gt_frame = [60:152]
            pattern = r'gt_frame\s*=\s*\[([^\]]+)\]'
            matches = re.findall(pattern, content)
            
            for i, match in enumerate(matches):
                frames = []
                ranges = match.split(',')
                for r in ranges:
                    if ':' in r:
                        start, end = map(int, r.split(':'))
                        frames.extend(range(start, end + 1))
                    else:
                        frames.append(int(r))
                self.ground_truth[i] = frames
    
    def _prepare_sequences(self) -> List[Dict]:
        """Prepare frame sequences for training/testing"""
        sequences = []
        
        for video_idx, video_dir in enumerate(self.video_dirs):
            video_path = os.path.join(self.base_path, video_dir)
            if not os.path.isdir(video_path):
                continue
                
            # Get all frames in the video
            frames = sorted([f for f in os.listdir(video_path) if f.endswith('.tif')])
            
            # Create sequences
            for i in range(0, len(frames) - self.sequence_length + 1):
                sequence_info = {
                    'video_idx': video_idx,
                    'video_dir': video_dir,
                    'start_frame': i,
                    'frame_paths': [os.path.join(video_path, frames[j]) for j in range(i, i + self.sequence_length)],
                    'is_anomaly': False
                }
                
                # Check if sequence contains anomalous frames (for test set)
                if self.split == 'test' and video_idx in self.ground_truth:
                    gt_frames = self.ground_truth[video_idx]
                    sequence_frames = list(range(i + 1, i + self.sequence_length + 1))  # 1-indexed
                    if any(frame in gt_frames for frame in sequence_frames):
                        sequence_info['is_anomaly'] = True
                
                sequences.append(sequence_info)
        
        return sequences
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        sequence_info = self.sequences[idx]
        
        # Load frames
        frames = []
        for frame_path in sequence_info['frame_paths']:
            # Load TIFF image
            img = cv2.imread(frame_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                # Fallback to PIL if OpenCV fails
                img = np.array(Image.open(frame_path).convert('L'))
            
            # Resize and normalize
            img = cv2.resize(img, config.RESIZE_DIM)
            img = img.astype(np.float32) / 255.0
            
            frames.append(img)
        
        # Convert to tensor
        frames_tensor = torch.FloatTensor(frames).unsqueeze(1)  # Add channel dimension
        
        # Extract motion features for LSTM training
        motion_features = self._extract_motion_features(frames_tensor)
        
        # Prepare label
        label = 1 if sequence_info['is_anomaly'] else 0
        
        return {
            'frames': frames_tensor,
            'motion_features': motion_features,
            'label': torch.LongTensor([label]),
            'sequence_info': sequence_info
        }
    
    def _extract_motion_features(self, frames: torch.Tensor) -> torch.Tensor:
        """Extract motion features from frame sequences"""
        # frames shape: (seq_len, 1, height, width)
        seq_len, channels, height, width = frames.size()
        
        # Calculate frame differences
        frame_diffs = frames[1:] - frames[:-1]  # (seq_len-1, 1, height, width)
        
        # Global motion features (mean, std of differences)
        motion_features = torch.cat([
            frame_diffs.mean(dim=(1, 2, 3)).unsqueeze(1),  # Mean motion (seq_len-1, 1)
            frame_diffs.std(dim=(1, 2, 3)).unsqueeze(1),   # Motion variance (seq_len-1, 1)
            frame_diffs.abs().mean(dim=(1, 2, 3)).unsqueeze(1)  # Absolute motion (seq_len-1, 1)
        ], dim=1)  # Result: (seq_len-1, 3)
        
        # Pad to maintain sequence length
        if motion_features.size(0) < seq_len:
            padding = torch.zeros(seq_len - motion_features.size(0), 3)
            motion_features = torch.cat([motion_features, padding], dim=0)
        
        return motion_features

class DataPreprocessor:
    """Handles data preprocessing and augmentation"""
    
    @staticmethod
    def extract_frames_from_video(video_path: str, output_dir: str, fps: int = 10) -> List[str]:
        """Extract frames from video file"""
        cap = cv2.VideoCapture(video_path)
        frame_paths = []
        
        if not cap.isOpened():
            print(f"Error opening video: {video_path}")
            return frame_paths
        
        frame_count = 0
        frame_interval = int(cap.get(cv2.CAP_PROP_FPS) / fps)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            if frame_count % frame_interval == 0:
                frame_path = os.path.join(output_dir, f"frame_{frame_count:06d}.jpg")
                cv2.imwrite(frame_path, frame)
                frame_paths.append(frame_path)
            
            frame_count += 1
        
        cap.release()
        return frame_paths
    
    @staticmethod
    def visualize_sequence(frames: torch.Tensor, title: str = "Frame Sequence", save_path: Optional[str] = None):
        """Visualize a sequence of frames"""
        frames_np = frames.squeeze(1).numpy()  # Remove channel dimension
        
        fig, axes = plt.subplots(1, min(8, len(frames_np)), figsize=(20, 4))
        if len(frames_np) == 1:
            axes = [axes]
        
        for i, frame in enumerate(frames_np[:8]):  # Show max 8 frames
            axes[i].imshow(frame, cmap='gray')
            axes[i].set_title(f'Frame {i+1}')
            axes[i].axis('off')
        
        plt.suptitle(title)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        else:
            plt.show()
        plt.close()

def create_data_loaders(data_path: str, batch_size: int = 32, sequence_length: int = 30):
    """Create train and test data loaders"""
    
    # Create datasets
    train_dataset = UCSDDataset(data_path, 'train', sequence_length)
    test_dataset = UCSDDataset(data_path, 'test', sequence_length)
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Testing samples: {len(test_dataset)}")
    
    # Count anomalies in test set
    anomaly_count = sum(1 for seq in test_dataset.sequences if seq['is_anomaly'])
    print(f"Anomalous sequences in test set: {anomaly_count}")
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    return train_loader, test_loader

if __name__ == "__main__":
    # Test data loading
    print("Testing UCSD Dataset loading...")
    
    # Test with UCSDped1
    train_loader, test_loader = create_data_loaders(config.PED1_PATH)
    
    # Get a sample batch
    sample_batch = next(iter(train_loader))
    print(f"Sample batch shape: {sample_batch['frames'].shape}")
    print(f"Sample labels: {sample_batch['label']}")
    
    # Visualize a sample sequence
    if sample_batch['frames'].shape[0] > 0:
        DataPreprocessor.visualize_sequence(
            sample_batch['frames'][0], 
            "Sample Training Sequence",
            "sample_sequence.png"
        ) 