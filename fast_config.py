"""
Fast Training Configuration
Optimized parameters for quick training
"""
import os

# Fast training parameters
FAST_EPOCHS = 20
FAST_BATCH_SIZE = 32
FAST_SEQUENCE_LENGTH = 20
FAST_HIDDEN_SIZE = 64
FAST_LEARNING_RATE = 0.001
FAST_DATA_SUBSET = 0.1  # Use only 10% of data

# Ultra-fast training parameters
ULTRA_FAST_EPOCHS = 10
ULTRA_FAST_BATCH_SIZE = 16
ULTRA_FAST_SEQUENCE_LENGTH = 15
ULTRA_FAST_HIDDEN_SIZE = 32
ULTRA_FAST_LEARNING_RATE = 0.01
ULTRA_FAST_DATA_SUBSET = 0.05  # Use only 5% of data

# Performance optimization
USE_MIXED_PRECISION = False  # Set to True if you have GPU
NUM_WORKERS = 0  # Set to 0 for Windows stability
PIN_MEMORY = False  # Set to True if you have GPU

# Model complexity levels
MODEL_COMPLEXITY = {
    'ultra_fast': {
        'hidden_size': 32,
        'num_layers': 1,
        'dropout': 0.0
    },
    'fast': {
        'hidden_size': 64,
        'num_layers': 2,
        'dropout': 0.1
    },
    'standard': {
        'hidden_size': 128,
        'num_layers': 2,
        'dropout': 0.2
    }
}

# Training strategies
TRAINING_STRATEGIES = {
    'ultra_quick': {
        'description': '5-10 minutes training',
        'epochs': 10,
        'batch_size': 16,
        'sequence_length': 15,
        'data_subset': 0.05,
        'hidden_size': 32,
        'num_layers': 1
    },
    'quick': {
        'description': '15-30 minutes training',
        'epochs': 20,
        'batch_size': 32,
        'sequence_length': 20,
        'data_subset': 0.1,
        'hidden_size': 64,
        'num_layers': 2
    },
    'standard': {
        'description': '1-2 hours training',
        'epochs': 50,
        'batch_size': 32,
        'sequence_length': 30,
        'data_subset': 0.3,
        'hidden_size': 128,
        'num_layers': 2
    },
    'full': {
        'description': '4-8 hours training',
        'epochs': 100,
        'batch_size': 32,
        'sequence_length': 30,
        'data_subset': 1.0,
        'hidden_size': 128,
        'num_layers': 2
    }
}

def get_training_config(strategy='quick'):
    """Get training configuration for specified strategy"""
    if strategy not in TRAINING_STRATEGIES:
        raise ValueError(f"Unknown strategy: {strategy}. Available: {list(TRAINING_STRATEGIES.keys())}")
    
    return TRAINING_STRATEGIES[strategy]

def print_training_options():
    """Print available training options"""
    print("🎯 Available Training Strategies:")
    print("=" * 60)
    
    for strategy, config in TRAINING_STRATEGIES.items():
        print(f"\n📊 {strategy.upper()}: {config['description']}")
        print(f"   Epochs: {config['epochs']}")
        print(f"   Batch Size: {config['batch_size']}")
        print(f"   Sequence Length: {config['sequence_length']}")
        print(f"   Data Subset: {config['data_subset'] * 100}%")
        print(f"   Hidden Size: {config['hidden_size']}")
        print(f"   Layers: {config['num_layers']}")
        
        # Estimate training time
        if strategy == 'ultra_quick':
            time_estimate = "5-10 minutes"
        elif strategy == 'quick':
            time_estimate = "15-30 minutes"
        elif strategy == 'standard':
            time_estimate = "1-2 hours"
        else:
            time_estimate = "4-8 hours"
        
        print(f"   ⏱️  Estimated Time: {time_estimate}")

if __name__ == "__main__":
    print_training_options() 