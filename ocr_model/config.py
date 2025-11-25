"""
Configuration file for the OCR project
"""
import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "Doctor's Handwritten Prescription BD dataset"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
LOG_DIR = BASE_DIR / "logs"
RESULTS_DIR = BASE_DIR / "results"

# Model configuration
MODEL_CONFIG = {
    'input_channels': 3,
    'hidden_size': 256,
    'image_height': 64,
    'image_width': 256,
    'max_text_length': 25,
    'vocab_size': None,  # Will be determined from dataset
}

# Training configuration
TRAINING_CONFIG = {
    'batch_size': 32,
    'num_epochs': 100,
    'learning_rate': 1e-3,
    'weight_decay': 1e-4,
    'grad_clip': 5.0,
    'patience': 15,
    'num_workers': 4,
    'log_interval': 100,
    'save_interval': 5,
    'validation_interval': 1,
}

# Data augmentation configuration
AUGMENTATION_CONFIG = {
    'random_brightness_contrast_p': 0.3,
    'gauss_noise_p': 0.2,
    'random_gamma_p': 0.2,
    'clahe_p': 0.3,
    'normalize_mean': [0.485, 0.456, 0.406],
    'normalize_std': [0.229, 0.224, 0.225],
}

# Inference configuration
INFERENCE_CONFIG = {
    'batch_size': 32,
    'confidence_threshold': 0.5,
    'beam_width': 5,  # For beam search decoding (if implemented)
}

# Create directories
def create_directories():
    """Create necessary directories"""
    for dir_path in [CHECKPOINT_DIR, LOG_DIR, RESULTS_DIR]:
        dir_path.mkdir(parents=True, exist_ok=True)

if __name__ == "__main__":
    create_directories()
    print("Directories created successfully!")
    print(f"Base directory: {BASE_DIR}")
    print(f"Data directory: {DATA_DIR}")
    print(f"Checkpoint directory: {CHECKPOINT_DIR}")
    print(f"Log directory: {LOG_DIR}")
    print(f"Results directory: {RESULTS_DIR}")