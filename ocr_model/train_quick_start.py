#!/usr/bin/env python3
"""
Quick start script for training the OCR model
"""
import os
import sys
import argparse
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description='Quick start OCR model training')
    parser.add_argument('--dataset_path', type=str, 
                       default="./Doctor's Handwritten Prescription BD dataset",
                       help='Path to the dataset')
    parser.add_argument('--quick', action='store_true',
                       help='Use quick training settings for testing')
    
    args = parser.parse_args()
    
    # Check if dataset exists
    if not os.path.exists(args.dataset_path):
        print(f"❌ Dataset not found at {args.dataset_path}")
        print("Please ensure the dataset is in the correct location:")
        print("  - Training/training_labels.csv")
        print("  - Training/training_words/")
        print("  - Validation/validation_labels.csv") 
        print("  - Validation/validation_words/")
        print("  - Testing/testing_labels.csv")
        print("  - Testing/testing_words/")
        return 1
    
    print("🚀 Starting OCR Model Training")
    print("=" * 50)
    
    # Create directories
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    
    # Training command
    if args.quick:
        # Quick training for testing
        cmd = f"""python src/train.py \\
            --data_root "{args.dataset_path}" \\
            --batch_size 16 \\
            --num_epochs 5 \\
            --learning_rate 1e-3 \\
            --hidden_size 128 \\
            --log_interval 10"""
        print("⚡ Using quick training settings (5 epochs)")
    else:
        # Full training
        cmd = f"""python src/train.py \\
            --data_root "{args.dataset_path}" \\
            --batch_size 32 \\
            --num_epochs 100 \\
            --learning_rate 1e-3 \\
            --hidden_size 256 \\
            --patience 15"""
        print("🎯 Using full training settings (100 epochs)")
    
    print(f"📁 Dataset: {args.dataset_path}")
    print(f"💾 Checkpoints: ./checkpoints/")
    print(f"📊 Logs: ./logs/")
    print("=" * 50)
    
    # Execute training
    print("▶️  Starting training...")
    os.system(cmd)
    
    print("✅ Training completed!")
    print("\nNext steps:")
    print("1. Check training logs: tensorboard --logdir logs/")
    print("2. Evaluate model: python evaluate.py --model_path checkpoints/best_model.pth")
    print("3. Make predictions: python src/inference.py --model_path checkpoints/best_model.pth --input path/to/image.png")

if __name__ == "__main__":
    sys.exit(main())