"""
Anomaly Detection Model
Uses LSTM and Autoencoder approaches to detect behavioral anomalies
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from typing import List, Dict, Tuple, Optional
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, precision_recall_curve, average_precision_score
import config
import os

class LSTMAutoencoder(nn.Module):
    """LSTM-based Autoencoder for anomaly detection"""
    
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, sequence_length: int):
        super(LSTMAutoencoder, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.sequence_length = sequence_length
        
        # Encoder LSTM
        self.encoder_lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0
        )
        
        # Decoder LSTM
        self.decoder_lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0
        )
        
        # Projection layers
        self.encoder_proj = nn.Linear(hidden_size, hidden_size)
        self.decoder_proj = nn.Linear(hidden_size, hidden_size)
        
        # Output projection
        self.output_proj = nn.Linear(hidden_size, input_size)
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass
        
        Args:
            x: Input tensor of shape (batch_size, sequence_length, input_size)
            
        Returns:
            Tuple of (reconstructed_sequence, encoded_features)
        """
        batch_size = x.size(0)
        
        # Initialize hidden states
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(x.device)
        
        # Encode
        encoded, (h_n, c_n) = self.encoder_lstm(x, (h0, c0))
        encoded = self.encoder_proj(encoded)
        
        # Decode
        decoded, _ = self.decoder_lstm(encoded, (h_n, c_n))
        decoded = self.decoder_proj(decoded)
        reconstructed = self.output_proj(decoded)
        
        return reconstructed, encoded
    
    def get_reconstruction_error(self, x: torch.Tensor) -> torch.Tensor:
        """Calculate reconstruction error for anomaly detection"""
        reconstructed, _ = self.forward(x)
        return F.mse_loss(reconstructed, x, reduction='none').mean(dim=(1, 2))

class ConvLSTMAutoencoder(nn.Module):
    """Convolutional LSTM Autoencoder for spatial-temporal anomaly detection"""
    
    def __init__(self, input_channels: int, hidden_size: int, num_layers: int):
        super(ConvLSTMAutoencoder, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # Convolutional encoder
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=128 * 8 * 6,  # Adjusted for 640x480 input
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0
        )
        
        # Decoder
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),
            nn.ReLU(),
            nn.ConvTranspose2d(32, input_channels, kernel_size=2, stride=2),
            nn.Sigmoid()
        )
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass
        
        Args:
            x: Input tensor of shape (batch_size, sequence_length, channels, height, width)
            
        Returns:
            Tuple of (reconstructed_sequence, encoded_features)
        """
        batch_size, seq_len, channels, height, width = x.size()
        
        # Reshape for processing
        x_reshaped = x.view(batch_size * seq_len, channels, height, width)
        
        # Encode
        encoded = self.encoder_conv(x_reshaped)
        encoded_flat = encoded.view(batch_size, seq_len, -1)
        
        # LSTM processing
        lstm_out, (h_n, c_n) = self.lstm(encoded_flat)
        
        # Decode
        decoded_flat = lstm_out.view(batch_size * seq_len, 128, 8, 6)
        reconstructed = self.decoder_conv(decoded_flat)
        reconstructed = reconstructed.view(batch_size, seq_len, channels, height, width)
        
        return reconstructed, lstm_out

class AnomalyDetector:
    """Main anomaly detection class"""
    
    def __init__(self, model_type: str = 'lstm', input_size: int = 128, 
                 hidden_size: int = 128, num_layers: int = 2, sequence_length: int = 30):
        """
        Args:
            model_type: 'lstm' or 'conv_lstm'
            input_size: Input feature dimension
            hidden_size: Hidden layer size
            num_layers: Number of LSTM layers
            sequence_length: Length of input sequences
        """
        self.model_type = model_type
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.sequence_length = sequence_length
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize model
        if model_type == 'lstm':
            # For LSTM: input_size should be 3 (mean, std, abs motion features)
            self.model = LSTMAutoencoder(3, hidden_size, num_layers, sequence_length)
        elif model_type == 'conv_lstm':
            self.model = ConvLSTMAutoencoder(1, hidden_size, num_layers)  # 1 channel for grayscale
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        self.model = self.model.to(self.device)
        
        # Training parameters
        self.criterion = nn.MSELoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.LEARNING_RATE)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=10, verbose=True
        )
        
        # Anomaly threshold
        self.anomaly_threshold = config.ANOMALY_THRESHOLD
        
    def train(self, train_loader: DataLoader, val_loader: DataLoader = None, 
              epochs: int = 100) -> Dict[str, List[float]]:
        """Train the anomaly detection model"""
        
        print(f"Training {self.model_type} anomaly detector...")
        print(f"Device: {self.device}")
        
        train_losses = []
        val_losses = []
        
        for epoch in range(epochs):
            # Training phase
            self.model.train()
            epoch_loss = 0.0
            
            for batch_idx, batch in enumerate(train_loader):
                if self.model_type == 'lstm':
                    # Use pre-extracted motion features from data loader
                    x = batch['motion_features'].to(self.device)
                else:
                    # For ConvLSTM: use raw frames
                    x = batch['frames'].to(self.device)
                
                # Forward pass
                reconstructed, _ = self.model(x)
                
                # Calculate loss
                loss = self.criterion(reconstructed, x)
                
                # Backward pass
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
                
                epoch_loss += loss.item()
                
                if batch_idx % 10 == 0:
                    print(f"Epoch {epoch+1}/{epochs}, Batch {batch_idx}, Loss: {loss.item():.6f}")
            
            avg_train_loss = epoch_loss / len(train_loader)
            train_losses.append(avg_train_loss)
            
            # Validation phase
            if val_loader:
                val_loss = self._validate(val_loader)
                val_losses.append(val_loss)
                
                # Learning rate scheduling
                self.scheduler.step(val_loss)
                
                print(f"Epoch {epoch+1}/{epochs}, Train Loss: {avg_train_loss:.6f}, Val Loss: {val_loss:.6f}")
            else:
                print(f"Epoch {epoch+1}/{epochs}, Train Loss: {avg_train_loss:.6f}")
            
            # Save checkpoint
            if (epoch + 1) % 10 == 0:
                self.save_checkpoint(f"checkpoint_epoch_{epoch+1}.pth")
        
        # Save final model
        self.save_checkpoint(config.CHECKPOINT_PATH)
        
        return {
            'train_losses': train_losses,
            'val_losses': val_losses
        }
    
    def _validate(self, val_loader: DataLoader) -> float:
        """Validate the model"""
        self.model.eval()
        total_loss = 0.0
        
        with torch.no_grad():
            for batch in val_loader:
                if self.model_type == 'lstm':
                    # Use pre-extracted motion features from data loader
                    x = batch['motion_features'].to(self.device)
                else:
                    x = batch['frames'].to(self.device)
                
                reconstructed, _ = self.model(x)
                loss = self.criterion(reconstructed, x)
                total_loss += loss.item()
        
        return total_loss / len(val_loader)
    
    def _extract_motion_features(self, frames: torch.Tensor) -> torch.Tensor:
        """Extract motion features from frame sequences"""
        # Handle both 4D (batch, seq, channels, height, width) and 3D (batch, seq, features) tensors
        if frames.dim() == 4:
            # For LSTM: frames are already motion features
            return frames
        elif frames.dim() == 5:
            # For ConvLSTM: extract motion features from raw frames
            batch_size, seq_len, channels, height, width = frames.size()
            
            # Calculate frame differences
            frame_diffs = frames[:, 1:] - frames[:, :-1]
            
            # Global motion features (mean, std of differences)
            motion_features = torch.cat([
                frame_diffs.mean(dim=(2, 3, 4)),  # Mean motion
                frame_diffs.std(dim=(2, 3, 4)),   # Motion variance
                frame_diffs.abs().mean(dim=(2, 3, 4))  # Absolute motion
            ], dim=2)
            
            # Pad to maintain sequence length
            if motion_features.size(1) < self.sequence_length:
                padding = torch.zeros(batch_size, self.sequence_length - motion_features.size(1), 
                                    motion_features.size(2)).to(frames.device)
                motion_features = torch.cat([motion_features, padding], dim=1)
            
            return motion_features
        else:
            raise ValueError(f"Expected 4D or 5D tensor, got {frames.dim()}D")
    
    def detect_anomalies(self, data_loader: DataLoader) -> Tuple[List[float], List[int]]:
        """Detect anomalies in the given data"""
        self.model.eval()
        reconstruction_errors = []
        true_labels = []
        
        with torch.no_grad():
            for batch in data_loader:
                if self.model_type == 'lstm':
                    # Use pre-extracted motion features from data loader
                    x = batch['motion_features'].to(self.device)
                else:
                    x = batch['frames'].to(self.device)
                
                # Get reconstruction error
                if self.model_type == 'lstm':
                    reconstructed, _ = self.model(x)
                    error = F.mse_loss(reconstructed, x, reduction='none').mean(dim=(1, 2))
                else:
                    reconstructed, _ = self.model(x)
                    error = F.mse_loss(reconstructed, x, reduction='none').mean(dim=(1, 2, 3, 4))
                
                reconstruction_errors.extend(error.cpu().numpy())
                true_labels.extend(batch['label'].squeeze().numpy())
        
        return reconstruction_errors, true_labels
    
    def evaluate_performance(self, reconstruction_errors: List[float], 
                           true_labels: List[int]) -> Dict[str, float]:
        """Evaluate model performance using various metrics"""
        
        # Convert to numpy arrays
        errors = np.array(reconstruction_errors)
        labels = np.array(true_labels)
        
        # Calculate anomaly scores (normalized reconstruction error)
        anomaly_scores = (errors - errors.min()) / (errors.max() - errors.min())
        
        # ROC AUC
        roc_auc = roc_auc_score(labels, anomaly_scores)
        
        # Precision-Recall AUC
        pr_auc = average_precision_score(labels, anomaly_scores)
        
        # Calculate optimal threshold
        precision, recall, thresholds = precision_recall_curve(labels, anomaly_scores)
        f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
        optimal_threshold = thresholds[np.argmax(f1_scores[:-1])]
        
        # Predictions using optimal threshold
        predictions = (anomaly_scores > optimal_threshold).astype(int)
        
        # Calculate metrics
        tp = np.sum((predictions == 1) & (labels == 1))
        tn = np.sum((predictions == 0) & (labels == 0))
        fp = np.sum((predictions == 1) & (labels == 0))
        fn = np.sum((predictions == 0) & (labels == 1))
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            'roc_auc': roc_auc,
            'pr_auc': pr_auc,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'optimal_threshold': optimal_threshold
        }
    
    def save_checkpoint(self, filepath: str):
        """Save model checkpoint"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'model_type': self.model_type,
            'input_size': self.input_size,
            'hidden_size': self.hidden_size,
            'num_layers': self.num_layers,
            'sequence_length': self.sequence_length
        }
        torch.save(checkpoint, filepath)
        print(f"Checkpoint saved to {filepath}")
    
    def load_checkpoint(self, filepath: str):
        """Load model checkpoint"""
        if not os.path.exists(filepath):
            print(f"Checkpoint not found: {filepath}")
            return False
        
        checkpoint = torch.load(filepath, map_location=self.device)
        
        # Verify model compatibility
        if (checkpoint['model_type'] != self.model_type or
            checkpoint['input_size'] != self.input_size or
            checkpoint['hidden_size'] != self.hidden_size or
            checkpoint['num_layers'] != self.num_layers or
            checkpoint['sequence_length'] != self.sequence_length):
            print("Checkpoint incompatible with current model configuration")
            return False
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        print(f"Checkpoint loaded from {filepath}")
        return True
    
    def plot_training_curves(self, train_losses: List[float], val_losses: List[float] = None):
        """Plot training curves"""
        plt.figure(figsize=(10, 6))
        plt.plot(train_losses, label='Training Loss', color='blue')
        
        if val_losses:
            plt.plot(val_losses, label='Validation Loss', color='red')
        
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title(f'{self.model_type.upper()} Training Curves')
        plt.legend()
        plt.grid(True)
        plt.savefig(f'{self.model_type}_training_curves.png', dpi=150, bbox_inches='tight')
        plt.show()

    def detect_suspicious_activity(self, video_features: np.ndarray, object_tracks: Dict, 
                                 behavior_analysis: Dict) -> Dict:
        """
        Enhanced suspicious activity detection combining multiple anomaly indicators
        
        Args:
            video_features: Extracted video features
            object_tracks: Object tracking data
            behavior_analysis: Behavioral analysis results
            
        Returns:
            Dictionary containing suspicious activity detection results
        """
        suspicious_activities = []
        
        # Combine multiple anomaly indicators
        for track_id, track_data in object_tracks.items():
            suspicious_score = 0.0
            anomaly_indicators = []
            
            # Check for loitering
            if 'loitering' in behavior_analysis:
                for loiter_event in behavior_analysis['loitering']:
                    if loiter_event['object_id'] == track_id:
                        suspicious_score += 0.4
                        anomaly_indicators.append(f"Loitering: {loiter_event['duration']:.1f}s")
            
            # Check for erratic movement
            if 'erratic_movement' in behavior_analysis:
                for movement_event in behavior_analysis['erratic_movement']:
                    if movement_event['object_id'] == track_id:
                        suspicious_score += 0.3
                        anomaly_indicators.append(f"Erratic movement: {movement_event['movement_variance']:.0f}")
            
            # Check for abandoned objects
            if 'abandoned_object' in behavior_analysis:
                for abandoned_event in behavior_analysis['abandoned_object']:
                    if abandoned_event['object_id'] == track_id:
                        suspicious_score += 0.5
                        anomaly_indicators.append(f"Abandoned object: {abandoned_event['duration']:.1f}s")
            
            # Check for crowding
            if 'crowding' in behavior_analysis:
                for crowd_event in behavior_analysis['crowding']:
                    if track_id in crowd_event['involved_objects']:
                        suspicious_score += 0.2
                        anomaly_indicators.append(f"Crowding: {crowd_event['object_count']} objects")
            
            # Add temporal consistency check
            if len(track_data) > 10:
                # Check if object appears in multiple suspicious contexts
                temporal_score = self._calculate_temporal_suspicion(track_data)
                suspicious_score += temporal_score * 0.2
            
            # Normalize score
            suspicious_score = min(1.0, suspicious_score)
            
            if suspicious_score > config.SUSPICIOUS_ACTIVITY_THRESHOLD:
                suspicious_activities.append({
                    'object_id': track_id,
                    'suspicious_score': suspicious_score,
                    'anomaly_indicators': anomaly_indicators,
                    'class_name': track_data[0]['class_name'] if track_data else 'unknown',
                    'bbox': track_data[-1]['bbox'] if track_data else None,
                    'track_duration': len(track_data) / 30.0,  # Assuming 30 FPS
                    'severity': 'high' if suspicious_score > 0.9 else 'medium'
                })
        
        return {
            'suspicious_activities': suspicious_activities,
            'total_suspicious': len(suspicious_activities),
            'max_suspicious_score': max([act['suspicious_score'] for act in suspicious_activities]) if suspicious_activities else 0.0
        }
    
    def _calculate_temporal_suspicion(self, track_data: List[Dict]) -> float:
        """Calculate temporal consistency of suspicious behavior"""
        if len(track_data) < 5:
            return 0.0
        
        # Check for consistent suspicious behavior over time
        suspicious_frames = 0
        total_frames = len(track_data)
        
        for i, frame_data in enumerate(track_data):
            # Simple heuristic: check if object stays in similar area for too long
            if i > 0:
                prev_center = self._get_bbox_center(track_data[i-1]['bbox'])
                curr_center = self._get_bbox_center(frame_data['bbox'])
                distance = np.linalg.norm(np.array(curr_center) - np.array(prev_center))
                
                if distance < 20:  # Very small movement
                    suspicious_frames += 1
        
        return suspicious_frames / total_frames
    
    def _get_bbox_center(self, bbox: List[int]) -> Tuple[int, int]:
        """Get center point of bounding box"""
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)

if __name__ == "__main__":
    # Test anomaly detector
    print("Testing Anomaly Detector...")
    
    # Create model
    detector = AnomalyDetector(model_type='lstm', input_size=128, hidden_size=64, num_layers=2)
    
    print("Anomaly detector created successfully!")
    print(f"Model type: {detector.model_type}")
    print(f"Device: {detector.device}") 