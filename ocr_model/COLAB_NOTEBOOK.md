# Google Colab OCR Training Notebook

This notebook provides a complete setup for training the handwritten prescription OCR model on Google Colab.

## 📋 Table of Contents

1. [Environment Setup](#environment-setup)
2. [Dataset Preparation](#dataset-preparation)
3. [Model Training](#model-training)
4. [Monitoring & Evaluation](#monitoring--evaluation)
5. [Saving & Downloading Results](#saving--downloading-results)

---

## 1. Environment Setup

### Install Required Packages

```python
# Check if running in Colab
try:
    import google.colab
    IN_COLAB = True
    print("🚀 Running in Google Colab")
except ImportError:
    IN_COLAB = False
    print("💻 Running locally")

# Mount Google Drive for persistent storage
if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')

# Install required packages
!pip install -q torch torchvision torchaudio
!pip install -q opencv-python-headless
!pip install -q albumentations
!pip install -q editdistance
!pip install -q matplotlib seaborn
!pip install -q tqdm

print("✅ Installation complete!")
```

### System Information

```python
import torch
import psutil
import platform

print("🖥️  SYSTEM INFORMATION")
print("=" * 40)
print(f"Platform: {platform.platform()}")
print(f"CPU cores: {psutil.cpu_count()}")
print(f"RAM: {psutil.virtual_memory().total / (1024**3):.1f} GB")

if torch.cuda.is_available():
    print(f"🎮 GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.1f} GB")
else:
    print("⚠️  No GPU available")
    
print("=" * 40)
```

---

## 2. Dataset Preparation

### Option A: Upload Dataset Manually

```python
from google.colab import files
import zipfile
import os

# Upload dataset zip file
print("📂 Please upload your dataset ZIP file:")
uploaded = files.upload()

# Extract the dataset
for filename in uploaded.keys():
    print(f"Extracting {filename}...")
    with zipfile.ZipFile(filename, 'r') as zip_ref:
        zip_ref.extractall('/content/')
    print(f"✅ Extracted {filename}")
    
# Verify dataset structure
dataset_path = "/content/Doctor's Handwritten Prescription BD dataset"
if os.path.exists(dataset_path):
    print(f"✅ Dataset found at {dataset_path}")
    for split in ['Training', 'Validation', 'Testing']:
        split_path = os.path.join(dataset_path, split)
        if os.path.exists(split_path):
            csv_file = f"{split.lower()}_labels.csv"
            img_dir = f"{split.lower()}_words"
            print(f"  - {split}: {csv_file}, {img_dir}/")
        else:
            print(f"  ❌ Missing: {split}")
else:
    print("❌ Dataset not found - please check the upload")
```

### Option B: Download from Google Drive

```python
# If you have the dataset in your Google Drive, provide the file ID
DRIVE_FILE_ID = "YOUR_GOOGLE_DRIVE_FILE_ID_HERE"  # Replace with actual ID

if DRIVE_FILE_ID != "YOUR_GOOGLE_DRIVE_FILE_ID_HERE":
    !gdown https://drive.google.com/uc?id={DRIVE_FILE_ID}
    !unzip -q dataset.zip
    print("✅ Dataset downloaded and extracted from Google Drive")
else:
    print("⚠️  Please set your Google Drive file ID")
```

### Verify Dataset

```python
import os

# Check dataset structure
def verify_dataset(dataset_path):
    required_files = [
        'Training/training_labels.csv',
        'Training/training_words/',
        'Validation/validation_labels.csv', 
        'Validation/validation_words/',
        'Testing/testing_labels.csv',
        'Testing/testing_words/'
    ]
    
    missing_files = []
    for file_path in required_files:
        full_path = os.path.join(dataset_path, file_path)
        if not os.path.exists(full_path):
            missing_files.append(file_path)
    
    if not missing_files:
        print("✅ Dataset structure verified!")
        return True
    else:
        print("❌ Missing files:")
        for missing in missing_files:
            print(f"   - {missing}")
        return False

dataset_path = "/content/Doctor's Handwritten Prescription BD dataset"
dataset_valid = verify_dataset(dataset_path)
```

---

## 3. Model Training

### Create Project Structure

```python
import os

# Create project directories
project_dirs = [
    '/content/ocr_model/src',
    '/content/ocr_model/utils', 
    '/content/ocr_model/checkpoints',
    '/content/ocr_model/logs',
    '/content/drive/MyDrive/OCR_Checkpoints'  # Google Drive backup
]

for dir_path in project_dirs:
    os.makedirs(dir_path, exist_ok=True)

print("📁 Project structure created")
```

### Copy Source Files

```python
# You'll need to upload the source files to Colab
# Option 1: Upload via file dialog
from google.colab import files

print("📤 Please upload the following files one by one:")
print("   - data_loader.py")
print("   - model.py") 
print("   - train.py")
print("   - utils.py")
print("   - train_colab.py")

# Upload files
uploaded_files = files.upload()

# Move files to appropriate directories
import shutil

file_destinations = {
    'data_loader.py': '/content/ocr_model/src/',
    'model.py': '/content/ocr_model/src/',
    'train.py': '/content/ocr_model/src/',
    'train_colab.py': '/content/ocr_model/src/',
    'utils.py': '/content/ocr_model/utils/'
}

for filename, dest_dir in file_destinations.items():
    if filename in uploaded_files:
        src = f'/content/{filename}'
        dst = f'{dest_dir}{filename}'
        if os.path.exists(src):
            shutil.move(src, dst)
            print(f"✅ Moved {filename} to {dest_dir}")
        else:
            print(f"❌ {filename} not found")
```

### Configure Training

```python
# Training configuration optimized for Colab
TRAINING_CONFIG = {
    'data_root': "/content/Doctor's Handwritten Prescription BD dataset",
    'batch_size': 64,  # Adjust based on GPU memory
    'num_epochs': 50,  # Conservative for Colab session limits
    'learning_rate': 1e-3,
    'weight_decay': 1e-4,
    'hidden_size': 256,
    'input_channels': 3,
    'grad_clip': 5.0,
    'patience': 10,
    'num_workers': 2,  # Limited CPU cores in Colab
    'log_interval': 25,  # More frequent logging
    'checkpoint_dir': '/content/ocr_model/checkpoints',
    'log_dir': '/content/ocr_model/logs',
    'mixed_precision': torch.cuda.is_available(),
    'save_to_drive': True,
    'drive_path': '/content/drive/MyDrive/OCR_Checkpoints',
    'auto_save_interval': 5,  # Save every 5 epochs
    'memory_cleanup_interval': 10
}

print("⚙️  Training configuration:")
for key, value in TRAINING_CONFIG.items():
    print(f"   {key}: {value}")
```

### Start Training

```python
# Change to project directory
import os
import sys
os.chdir('/content/ocr_model')
sys.path.append('/content/ocr_model')

# Import training modules
from src.train_colab import create_colab_trainer

# Create and start trainer
print("🚀 Creating Colab trainer...")
trainer = create_colab_trainer(TRAINING_CONFIG)

print("🎯 Starting training...")
print("⏰ Remember: Colab sessions have a ~12 hour limit")
print("💾 Checkpoints will be auto-saved to Google Drive")

# Start training
trainer.train()

# Display summary
trainer.display_progress_summary()
```

---

## 4. Monitoring & Evaluation

### TensorBoard Monitoring

```python
# Start TensorBoard
%load_ext tensorboard
%tensorboard --logdir /content/ocr_model/logs --host 0.0.0.0
```

### Quick Evaluation

```python
# Evaluate the best model
import sys
sys.path.append('/content/ocr_model')

from src.inference import PrescriptionOCR
import os

# Load the best model
best_model_path = '/content/ocr_model/checkpoints/best_model.pth'
if os.path.exists(best_model_path):
    print("🔮 Loading best model for evaluation...")
    ocr = PrescriptionOCR(best_model_path)
    
    # Test on a few images
    test_dir = "/content/Doctor's Handwritten Prescription BD dataset/Testing/testing_words"
    if os.path.exists(test_dir):
        test_images = [f for f in os.listdir(test_dir) if f.endswith('.png')][:5]
        
        print("🧪 Testing on sample images:")
        for img_name in test_images:
            img_path = os.path.join(test_dir, img_name)
            try:
                text, confidence = ocr.predict(img_path, return_confidence=True)
                print(f"   {img_name}: '{text}' (confidence: {confidence:.3f})")
            except Exception as e:
                print(f"   {img_name}: Error - {e}")
    else:
        print("❌ Test directory not found")
else:
    print("❌ Best model not found")
```

---

## 5. Saving & Downloading Results

### Download Checkpoints

```python
# Create a zip file of all results
!zip -r /content/ocr_training_results.zip /content/ocr_model/checkpoints /content/ocr_model/logs

# Download the results
from google.colab import files
files.download('/content/ocr_training_results.zip')

print("📥 Training results downloaded!")
```

### Copy to Google Drive

```python
# Ensure important files are backed up to Google Drive
import shutil
import os

drive_backup = '/content/drive/MyDrive/OCR_Backup'
os.makedirs(drive_backup, exist_ok=True)

# Copy checkpoints
checkpoint_dir = '/content/ocr_model/checkpoints'
if os.path.exists(checkpoint_dir):
    for filename in os.listdir(checkpoint_dir):
        src = os.path.join(checkpoint_dir, filename)
        dst = os.path.join(drive_backup, filename)
        shutil.copy2(src, dst)
        print(f"💾 Copied {filename} to Google Drive")

# Copy logs
log_backup = os.path.join(drive_backup, 'logs')
shutil.copytree('/content/ocr_model/logs', log_backup, dirs_exist_ok=True)

print("☁️  All files backed up to Google Drive!")
print(f"📂 Location: {drive_backup}")
```

### Create Inference-Ready Package

```python
# Create a minimal package for inference
inference_dir = '/content/ocr_inference_package'
os.makedirs(inference_dir, exist_ok=True)

# Copy necessary files
files_to_copy = [
    ('/content/ocr_model/checkpoints/best_model.pth', 'best_model.pth'),
    ('/content/ocr_model/src/model.py', 'model.py'),
    ('/content/ocr_model/src/inference.py', 'inference.py'),
    ('/content/ocr_model/utils/utils.py', 'utils.py')
]

for src, dst in files_to_copy:
    if os.path.exists(src):
        shutil.copy2(src, os.path.join(inference_dir, dst))
        print(f"📋 Added {dst} to inference package")

# Create requirements file
with open(os.path.join(inference_dir, 'requirements.txt'), 'w') as f:
    f.write("""torch>=1.12.0
torchvision>=0.13.0
opencv-python>=4.5.0
Pillow>=8.3.0
albumentations>=1.3.0
numpy>=1.21.0
""")

# Create usage example
with open(os.path.join(inference_dir, 'example_usage.py'), 'w') as f:
    f.write("""# Example usage of the OCR model
from inference import PrescriptionOCR

# Initialize OCR
ocr = PrescriptionOCR('best_model.pth')

# Predict on image
text, confidence = ocr.predict('prescription_image.png', return_confidence=True)
print(f"Predicted text: {text}")
print(f"Confidence: {confidence:.3f}")
""")

# Zip the inference package
!zip -r /content/ocr_inference_package.zip /content/ocr_inference_package

# Download
files.download('/content/ocr_inference_package.zip')

print("📦 Inference package created and downloaded!")
```

---

## 🎯 Usage Tips for Colab

1. **Session Limits**: Colab sessions timeout after ~12 hours. The trainer automatically handles this.

2. **GPU Memory**: If you get OOM errors, reduce `batch_size` in the config.

3. **Auto-Save**: Checkpoints are automatically saved every 5 epochs to Google Drive.

4. **Resume Training**: If session disconnects, you can resume from the last checkpoint.

5. **Monitoring**: Use TensorBoard to monitor training progress in real-time.

6. **Data Persistence**: Always save important files to Google Drive as `/content` is temporary.

---

## 🚀 Quick Start Commands

```python
# Complete setup and training in one go
exec(open('/content/ocr_model/colab_setup.py').read())

# Start training with default settings
trainer = create_colab_trainer()
trainer.train()
```