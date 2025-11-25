# Handwritten Prescription OCR Model

A deep learning-based OCR (Optical Character Recognition) system specifically designed for recognizing handwritten text in doctor's prescriptions. This project uses a CRNN (Convolutional Recurrent Neural Network) architecture with CTC (Connectionist Temporal Classification) decoding.

## 🏗️ Project Structure

```
ocr_model/
├── src/
│   ├── data_loader.py      # Data loading and preprocessing
│   ├── model.py            # CRNN model architecture
│   ├── train.py            # Training script
│   └── inference.py        # Inference and prediction
├── utils/
│   └── utils.py            # Utility functions and evaluation
├── models/                 # Saved model architectures
├── checkpoints/           # Model checkpoints
├── evaluate.py            # Model evaluation script
├── requirements.txt       # Project dependencies
└── README.md             # This file
```

## 🚀 Features

- **CRNN Architecture**: Combines CNN feature extraction with LSTM sequence modeling
- **CTC Decoding**: Handles variable-length sequences without explicit alignment
- **Data Augmentation**: Robust preprocessing with brightness, contrast, and noise augmentation
- **Comprehensive Evaluation**: Character-level accuracy, word-level accuracy, and BLEU scores
- **Visualization Tools**: Training curves, prediction samples, and character distribution analysis
- **Flexible Inference**: Single image, batch, or directory processing
- **GPU Support**: CUDA acceleration for faster training and inference

## 📋 Requirements

### System Requirements
- Python 3.8 or higher
- CUDA-capable GPU (recommended)
- 8GB+ RAM
- 5GB+ free disk space

### Python Dependencies
Install all dependencies using:
```bash
pip install -r requirements.txt
```

Key dependencies include:
- PyTorch (>=1.12.0)
- OpenCV (>=4.5.0)
- Albumentations (>=1.3.0)
- NumPy, Pandas, Matplotlib
- TensorBoard for monitoring

## 🏃‍♂️ Quick Start

### 1. Setup Environment
```bash
# Clone or download the project
cd ocr_model

# Install dependencies
pip install -r requirements.txt
```

### 2. Prepare Dataset
Ensure your dataset follows this structure:
```
Doctor's Handwritten Prescription BD dataset/
├── Training/
│   ├── training_labels.csv
│   └── training_words/
├── Validation/
│   ├── validation_labels.csv
│   └── validation_words/
└── Testing/
    ├── testing_labels.csv
    └── testing_words/
```

The CSV files should have columns: `IMAGE`, `MEDICINE_NAME`, `GENERIC_NAME`

### 3. Train the Model
```bash
cd src
python train.py --data_root "../Doctor's Handwritten Prescription BD dataset" --batch_size 32 --num_epochs 100
```

### 4. Make Predictions
```bash
# Single image
python inference.py --model_path ../checkpoints/best_model.pth --input path/to/image.png

# Directory of images
python inference.py --model_path ../checkpoints/best_model.pth --input path/to/images/ --output results.json
```

### 5. Evaluate Model
```bash
python evaluate.py --model_path checkpoints/best_model.pth --split test --visualize --save_predictions
```

## 📊 Model Architecture

### CRNN (Convolutional Recurrent Neural Network)

1. **CNN Feature Extractor**:
   - ResNet-inspired blocks for robust feature extraction
   - Progressive downsampling: 64×256 → 4×256 feature maps
   - 512-dimensional feature vectors per time step

2. **RNN Sequence Processor**:
   - Bidirectional LSTM layers
   - Hidden size: 256 (configurable)
   - Handles sequential dependencies in text

3. **CTC Decoder**:
   - Connectionist Temporal Classification
   - No explicit character alignment needed
   - Handles variable-length outputs

### Training Configuration

```python
# Default hyperparameters
batch_size = 32
learning_rate = 1e-3
num_epochs = 100
hidden_size = 256
input_size = (64, 256, 3)  # Height, Width, Channels
```

## 📈 Performance Metrics

The model is evaluated using multiple metrics:

- **Character Accuracy**: Edit distance-based similarity
- **Word Accuracy**: Exact match accuracy
- **BLEU Score**: N-gram similarity score
- **CTC Loss**: Training objective function

## 🛠️ Advanced Usage

### Custom Training Configuration
```bash
python src/train.py \
    --data_root "path/to/dataset" \
    --batch_size 64 \
    --learning_rate 5e-4 \
    --hidden_size 512 \
    --num_epochs 150 \
    --patience 20
```

### Batch Inference
```python
from src.inference import PrescriptionOCR

# Initialize OCR
ocr = PrescriptionOCR('checkpoints/best_model.pth')

# Predict on multiple images
image_paths = ['img1.png', 'img2.png', 'img3.png']
predictions = ocr.predict_batch(image_paths, batch_size=16)
```

### Custom Data Loading
```python
from src.data_loader import PrescriptionDataset, get_transforms

# Create custom dataset
dataset = PrescriptionDataset(
    csv_file='labels.csv',
    img_dir='images/',
    transform=get_transforms(is_training=True),
    max_len=30
)
```

## 📝 Data Format

### CSV Label Format
```csv
IMAGE,MEDICINE_NAME,GENERIC_NAME
0.png,Aceta,Paracetamol
1.png,Napa,Paracetamol
2.png,Sergel,Sertraline
```

### Image Requirements
- Format: PNG, JPG, JPEG
- Recommended size: Variable (will be resized to 64×256)
- Color: RGB (3 channels)
- Quality: Clear, well-lit handwritten text

## 🔧 Troubleshooting

### Common Issues

1. **CUDA Out of Memory**:
   - Reduce batch_size
   - Use mixed precision training
   - Enable gradient checkpointing

2. **Low Accuracy**:
   - Increase training epochs
   - Adjust learning rate
   - Add more data augmentation
   - Check data quality

3. **Slow Training**:
   - Reduce num_workers if CPU-bound
   - Use smaller image sizes
   - Enable GPU acceleration

### Performance Optimization
```python
# Enable mixed precision training
from torch.cuda.amp import GradScaler, autocast

scaler = GradScaler()
with autocast():
    predictions = model(images)
    loss = criterion(predictions, targets, pred_lengths, target_lengths)
```

## 📊 Monitoring Training

### TensorBoard Integration
```bash
# Start TensorBoard
tensorboard --logdir logs/

# View training curves, sample predictions, and metrics
# Navigate to http://localhost:6006
```

### Key Metrics to Monitor
- Training/Validation Loss convergence
- Character and Word Accuracy trends
- Learning Rate scheduling
- Gradient norms

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License. See LICENSE file for details.

## 🔗 References

- [CRNN Paper](https://arxiv.org/abs/1507.05717)
- [CTC Loss](https://distill.pub/2017/ctc/)
- [Albumentations Documentation](https://albumentations.ai/)
- [PyTorch Documentation](https://pytorch.org/docs/)

## 💡 Tips for Best Results

1. **Data Quality**: Ensure clear, well-lit images
2. **Data Diversity**: Include various handwriting styles
3. **Preprocessing**: Consistent image sizing and normalization
4. **Regularization**: Use dropout and data augmentation
5. **Validation**: Monitor overfitting with validation metrics
6. **Hyperparameter Tuning**: Experiment with learning rates and architectures

## 📞 Support

For questions and support:
- Create an issue on GitHub
- Check the documentation
- Review the troubleshooting section

---

**Happy OCR Training! 🚀**