"""
Google Colab setup and training script for OCR model
Run this notebook in Google Colab for GPU-accelerated training
"""

# ============================================================================
# GOOGLE COLAB SETUP SECTION
# ============================================================================

# Check if running in Colab
try:
    import google.colab
    IN_COLAB = True
    print("🚀 Running in Google Colab")
except ImportError:
    IN_COLAB = False
    print("💻 Running locally")

# Mount Google Drive (optional - for saving checkpoints)
if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    
    # Change to appropriate directory
    import os
    os.chdir('/content')

# ============================================================================
# INSTALLATION SECTION
# ============================================================================

# Install required packages
if IN_COLAB:
    print("📦 Installing required packages...")
    !pip install -q torch torchvision torchaudio
    !pip install -q opencv-python-headless  # headless version for Colab
    !pip install -q albumentations
    !pip install -q editdistance
    !pip install -q matplotlib seaborn
    !pip install -q tqdm
    
    print("✅ Packages installed successfully!")

# ============================================================================
# DATASET SETUP SECTION
# ============================================================================

if IN_COLAB:
    print("📂 Setting up dataset...")
    
    # Option 1: Upload dataset as ZIP file
    # Uncomment the following lines if you want to upload via file dialog
    """
    from google.colab import files
    print("Please upload your dataset ZIP file:")
    uploaded = files.upload()
    
    # Extract the ZIP file
    import zipfile
    for filename in uploaded.keys():
        with zipfile.ZipFile(filename, 'r') as zip_ref:
            zip_ref.extractall('/content/')
        print(f"Extracted {filename}")
    """
    
    # Option 2: Download from Google Drive (recommended)
    # Replace 'YOUR_FILE_ID' with your actual Google Drive file ID
    """
    !gdown https://drive.google.com/uc?id=YOUR_FILE_ID
    !unzip -q dataset.zip
    """
    
    # Option 3: Clone from GitHub or other source
    # !git clone https://your-dataset-repo.git
    
    print("📁 Please ensure your dataset is available at:")
    print("   /content/Doctor's Handwritten Prescription BD dataset/")

# ============================================================================
# PROJECT SETUP
# ============================================================================

# Create project structure
import os
os.makedirs('/content/ocr_model/src', exist_ok=True)
os.makedirs('/content/ocr_model/utils', exist_ok=True)
os.makedirs('/content/ocr_model/checkpoints', exist_ok=True)
os.makedirs('/content/ocr_model/logs', exist_ok=True)

# Change to project directory
os.chdir('/content/ocr_model')

print("📁 Project structure created")
print(f"💼 Current directory: {os.getcwd()}")

# ============================================================================
# CHECK GPU AVAILABILITY
# ============================================================================

import torch
print(f"🔧 PyTorch version: {torch.__version__}")
print(f"🎮 CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"🎯 GPU: {torch.cuda.get_device_name(0)}")
    print(f"💾 GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
else:
    print("⚠️  No GPU available - training will be slower")

# ============================================================================
# COLAB-OPTIMIZED TRAINING CONFIGURATION
# ============================================================================

# Training configuration optimized for Colab
COLAB_CONFIG = {
    'data_root': "/content/Doctor's Handwritten Prescription BD dataset",
    'batch_size': 64 if torch.cuda.is_available() else 16,  # Larger batch for GPU
    'num_epochs': 50,  # Reasonable for Colab session
    'learning_rate': 1e-3,
    'weight_decay': 1e-4,
    'hidden_size': 256,
    'input_channels': 3,
    'grad_clip': 5.0,
    'patience': 10,  # Earlier stopping for Colab
    'num_workers': 2,  # Colab has limited CPU cores
    'log_interval': 50,  # More frequent logging
    'checkpoint_dir': '/content/ocr_model/checkpoints',
    'log_dir': '/content/ocr_model/logs',
    'resume_checkpoint': None,
    
    # Colab-specific settings
    'save_to_drive': True,  # Save checkpoints to Google Drive
    'drive_path': '/content/drive/MyDrive/OCR_Checkpoints',  # Drive backup path
    'mixed_precision': True,  # Use mixed precision for faster training
}

# Create Google Drive backup directory
if IN_COLAB and COLAB_CONFIG['save_to_drive']:
    os.makedirs(COLAB_CONFIG['drive_path'], exist_ok=True)
    print(f"📂 Google Drive backup: {COLAB_CONFIG['drive_path']}")

print("⚙️  Colab configuration ready!")
print(f"🔋 Batch size: {COLAB_CONFIG['batch_size']}")
print(f"⏱️  Epochs: {COLAB_CONFIG['num_epochs']}")
print(f"🧠 Hidden size: {COLAB_CONFIG['hidden_size']}")

# ============================================================================
# HELPER FUNCTIONS FOR COLAB
# ============================================================================

def check_session_time():
    """Check how long the Colab session has been running"""
    if IN_COLAB:
        import time
        import datetime
        # This is an approximation - Colab doesn't provide exact session time
        print("⏰ Remember: Colab sessions have a 12-hour limit")
        print("💡 Tip: Save checkpoints frequently to Google Drive")

def save_checkpoint_to_drive(checkpoint_path):
    """Save checkpoint to Google Drive"""
    if IN_COLAB and COLAB_CONFIG['save_to_drive']:
        import shutil
        try:
            drive_backup = os.path.join(COLAB_CONFIG['drive_path'], os.path.basename(checkpoint_path))
            shutil.copy2(checkpoint_path, drive_backup)
            print(f"💾 Checkpoint saved to Drive: {drive_backup}")
        except Exception as e:
            print(f"❌ Failed to save to Drive: {e}")

def download_results():
    """Download training results"""
    if IN_COLAB:
        from google.colab import files
        
        # Zip results
        !zip -r training_results.zip checkpoints logs
        
        # Download
        files.download('training_results.zip')
        print("📥 Results downloaded!")

# ============================================================================
# DISPLAY SYSTEM INFO
# ============================================================================

def show_system_info():
    """Display system information"""
    import psutil
    import platform
    
    print("🖥️  SYSTEM INFORMATION")
    print("=" * 40)
    print(f"Platform: {platform.platform()}")
    print(f"CPU cores: {psutil.cpu_count()}")
    print(f"RAM: {psutil.virtual_memory().total / (1024**3):.1f} GB")
    print(f"Available RAM: {psutil.virtual_memory().available / (1024**3):.1f} GB")
    
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.1f} GB")
    
    print("=" * 40)

show_system_info()

# ============================================================================
# QUICK START FUNCTION
# ============================================================================

def start_training(config=None):
    """Start training with Colab-optimized settings"""
    if config is None:
        config = COLAB_CONFIG
    
    print("🚀 Starting OCR training on Google Colab...")
    check_session_time()
    
    # Import training modules (these will be created in the next cells)
    try:
        from src.train_colab import ColabTrainer
        trainer = ColabTrainer(config)
        trainer.train()
    except ImportError as e:
        print(f"❌ Error importing training modules: {e}")
        print("📝 Please run the subsequent code cells to create the training modules")

print("🎉 Google Colab setup complete!")
print("📋 Next steps:")
print("1. Upload your dataset or ensure it's accessible")
print("2. Run the training cells below")
print("3. Monitor training progress")
print("4. Save results to Google Drive")

# ============================================================================
# USAGE INSTRUCTIONS
# ============================================================================

"""
📝 USAGE INSTRUCTIONS FOR GOOGLE COLAB:

1. **Setup Dataset**:
   - Upload dataset ZIP to Colab or download from Google Drive
   - Ensure the dataset structure matches the expected format

2. **Start Training**:
   ```python
   # Quick start with default settings
   start_training()
   
   # Or with custom configuration
   custom_config = COLAB_CONFIG.copy()
   custom_config['batch_size'] = 32
   custom_config['num_epochs'] = 100
   start_training(custom_config)
   ```

3. **Monitor Progress**:
   - Check logs in /content/ocr_model/logs
   - Use TensorBoard: %load_ext tensorboard; %tensorboard --logdir logs

4. **Save Results**:
   - Checkpoints auto-saved to Google Drive
   - Download results: download_results()

5. **Resume Training**:
   - Set resume_checkpoint path in config
   - Colab sessions timeout after 12 hours, so resume as needed

⚠️  IMPORTANT COLAB NOTES:
- Sessions have 12-hour runtime limit
- GPU allocation is not guaranteed
- Files in /content are temporary (use Google Drive for persistence)
- Colab may disconnect due to inactivity
"""