#!/bin/bash
# Quick setup script for Google Colab

echo "🚀 Setting up OCR Model for Google Colab..."

# Create project structure
mkdir -p /content/ocr_model/{src,utils,checkpoints,logs}
mkdir -p /content/drive/MyDrive/OCR_Checkpoints

# Install packages
echo "📦 Installing required packages..."
pip install -q torch torchvision torchaudio
pip install -q opencv-python-headless
pip install -q albumentations>=1.3.0
pip install -q editdistance
pip install -q matplotlib seaborn
pip install -q tqdm

echo "✅ Setup complete!"
echo "📁 Project directory: /content/ocr_model"
echo "☁️  Drive backup: /content/drive/MyDrive/OCR_Checkpoints"

# Show next steps
echo ""
echo "📋 Next steps:"
echo "1. Upload your dataset to /content/"
echo "2. Upload the Python source files to /content/ocr_model/src/"
echo "3. Run the training script"
echo ""
echo "🎯 Quick training command:"
echo "   python /content/ocr_model/src/train.py --mixed_precision --save_to_drive"