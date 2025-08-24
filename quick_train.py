"""
Quick Training Script - Fast Training with Subset of Data
Trains on smaller dataset for quick results
"""
import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import config
from data_loader import UCSDDataset
from anomaly_detector import AnomalyDetector
import argparse
from tqdm import tqdm
import json
from datetime import datetime

def quick_train_anomaly_detector(data_path: str, model_type: str = 'lstm', 
                                epochs: int = 20, batch_size: int = 32,
                                sequence_length: int = 20, hidden_size: int = 64,
                                num_layers: int = 2, learning_rate: float = 0.001,
                                data_subset_ratio: float = 0.1):
    """
    Quick training with subset of data
    
    Args:
        data_path: Path to UCSD dataset
        model_type: 'lstm' or 'conv_lstm'
        epochs: Number of training epochs
        batch_size: Batch size for training
        sequence_length: Length of frame sequences
        hidden_size: Hidden layer size (reduced for speed)
        num_layers: Number of LSTM layers
        learning_rate: Learning rate
        data_subset_ratio: Fraction of data to use (0.1 = 10%)
    """
    
    print(f"🚀 QUICK TRAINING - {model_type.upper()} Anomaly Detector")
    print(f"Dataset: {data_path}")
    print(f"Epochs: {epochs}")
    print(f"Batch Size: {batch_size}")
    print(f"Sequence Length: {sequence_length}")
    print(f"Hidden Size: {hidden_size} (reduced for speed)")
    print(f"Data Subset: {data_subset_ratio * 100}% of full dataset")
    print("-" * 60)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create dataset with subset
    print("Creating reduced dataset...")
    full_dataset = UCSDDataset(data_path, 'train', sequence_length)
    
    # Take subset of data
    total_samples = len(full_dataset)
    subset_size = int(total_samples * data_subset_ratio)
    
    # Randomly sample indices
    indices = torch.randperm(total_samples)[:subset_size].tolist()
    subset_dataset = torch.utils.data.Subset(full_dataset, indices)
    
    print(f"Full dataset: {total_samples} samples")
    print(f"Subset dataset: {len(subset_dataset)} samples")
    print(f"Speed improvement: ~{1/data_subset_ratio:.1f}x faster")
    
    # Create data loaders
    train_loader = torch.utils.data.DataLoader(
        subset_dataset, batch_size=batch_size, shuffle=True, num_workers=0  # No multiprocessing for stability
    )
    
    # Create model with smaller architecture
    print("Initializing compact model...")
    detector = AnomalyDetector(
        model_type=model_type,
        input_size=3,  # Motion features
        hidden_size=hidden_size,  # Reduced from 128 to 64
        num_layers=num_layers,
        sequence_length=sequence_length
    )
    
    # Move model to device
    detector.model = detector.model.to(device)
    
    # Training with progress bar
    print("Starting quick training...")
    training_history = detector.train(
        train_loader, 
        val_loader=None,  # Skip validation for speed
        epochs=epochs
    )
    
    # Save quick model
    quick_model_path = os.path.join(config.MODEL_SAVE_PATH, f"quick_{model_type}_model.pth")
    detector.save_checkpoint(quick_model_path)
    
    print(f"\n🎉 Quick training completed!")
    print(f"Model saved to: {quick_model_path}")
    print(f"Training time: ~{epochs * len(subset_dataset) / batch_size / 100:.1f} minutes")
    
    return detector, training_history

def create_lightweight_model():
    """Create a very lightweight model for ultra-fast training"""
    
    class LightweightLSTM(nn.Module):
        def __init__(self, input_size=3, hidden_size=32, sequence_length=20):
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
    
    return LightweightLSTM

def ultra_quick_training(data_path: str, epochs: int = 10):
    """Ultra-fast training with minimal model"""
    
    print("⚡ ULTRA-QUICK TRAINING - Minimal Model")
    print(f"Epochs: {epochs}")
    print("-" * 40)
    
    # Create very small dataset
    dataset = UCSDDataset(data_path, 'train', sequence_length=15)
    subset_size = min(100, len(dataset))  # Only 100 samples
    indices = torch.randperm(len(dataset))[:subset_size].tolist()
    subset_dataset = torch.utils.data.Subset(dataset, indices)
    
    # Create lightweight model
    model = create_lightweight_model()(input_size=3, hidden_size=32, sequence_length=15)
    
    # Simple training loop
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.MSELoss()
    
    print("Training...")
    for epoch in range(epochs):
        total_loss = 0
        for batch in torch.utils.data.DataLoader(subset_dataset, batch_size=16, shuffle=True):
            motion_features = batch['motion_features']
            
            # Forward pass
            reconstructed, _ = model(motion_features)
            loss = criterion(reconstructed, motion_features)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(subset_dataset)
        print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.6f}")
    
    # Save model
    torch.save(model.state_dict(), os.path.join(config.MODEL_SAVE_PATH, "ultra_quick_model.pth"))
    print("✅ Ultra-quick training completed!")
    
    return model

def main():
    parser = argparse.ArgumentParser(description='Quick Training for Video Anomaly Detection')
    parser.add_argument('--data_path', type=str, default=config.PED1_PATH,
                       help='Path to UCSD dataset')
    parser.add_argument('--model_type', type=str, default='lstm', choices=['lstm', 'conv_lstm'],
                       help='Type of model to train')
    parser.add_argument('--epochs', type=int, default=20,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for training')
    parser.add_argument('--sequence_length', type=int, default=20,
                       help='Length of frame sequences')
    parser.add_argument('--hidden_size', type=int, default=64,
                       help='Hidden layer size (reduced for speed)')
    parser.add_argument('--data_subset', type=float, default=0.1,
                       help='Fraction of data to use (0.1 = 10%)')
    parser.add_argument('--ultra_quick', action='store_true',
                       help='Use ultra-quick training with minimal model')
    
    args = parser.parse_args()
    
    if args.ultra_quick:
        # Ultra-fast training
        model = ultra_quick_training(args.data_path, args.epochs)
    else:
        # Quick training with subset
        detector, history = quick_train_anomaly_detector(
            args.data_path, args.model_type, args.epochs, args.batch_size,
            args.sequence_length, args.hidden_size, 2, 0.001, args.data_subset
        )
        
        # Plot training curve
        plt.figure(figsize=(10, 6))
        plt.plot(history['train_losses'])
        plt.title(f'Quick Training - {args.model_type.upper()}')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.grid(True)
        plt.savefig(f'quick_training_{args.model_type}.png', dpi=150, bbox_inches='tight')
        plt.show()

if __name__ == "__main__":
    main() 