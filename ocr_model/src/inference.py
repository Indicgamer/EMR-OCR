"""
Inference script for making predictions on new prescription images
"""
import torch
import torch.nn.functional as F
import cv2
import numpy as np
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
import argparse
import os
import json
from pathlib import Path

from model import create_model
from utils import load_checkpoint


class PrescriptionOCR:
    """OCR inference class for prescription images"""
    
    def __init__(self, model_path, device=None):
        """
        Initialize the OCR model
        
        Args:
            model_path: Path to the trained model checkpoint
            device: Device to run inference on
        """
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_path = model_path
        
        # Load checkpoint
        checkpoint = load_checkpoint(model_path, self.device)
        self.config = checkpoint['config']
        self.char_to_idx = checkpoint['char_to_idx']
        self.idx_to_char = checkpoint['idx_to_char']
        self.vocab_size = checkpoint['vocab_size']
        
        # Create and load model
        self.model = create_model(
            vocab_size=self.vocab_size,
            input_channels=self.config['input_channels'],
            hidden_size=self.config['hidden_size']
        ).to(self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        # Setup image transforms
        self.transform = A.Compose([
            A.Resize(64, 256),  # Height, Width
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
        
        print(f"Model loaded successfully from {model_path}")
        print(f"Vocabulary size: {self.vocab_size}")
        print(f"Using device: {self.device}")
    
    def preprocess_image(self, image_path):
        """
        Preprocess image for inference
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Preprocessed tensor ready for model inference
        """
        # Load image
        if isinstance(image_path, str):
            image = Image.open(image_path).convert('RGB')
        else:
            image = image_path.convert('RGB') if hasattr(image_path, 'convert') else image_path
        
        image = np.array(image)
        
        # Apply transforms
        augmented = self.transform(image=image)
        image_tensor = augmented['image'].unsqueeze(0)  # Add batch dimension
        
        return image_tensor.to(self.device)
    
    def decode_prediction(self, prediction):
        """
        Decode CTC prediction to text
        
        Args:
            prediction: Model output tensor [seq_length, batch_size, vocab_size]
            
        Returns:
            Decoded text string
        """
        # Get the most likely character for each time step
        prediction = prediction.squeeze(1)  # Remove batch dimension [seq_length, vocab_size]
        pred_indices = torch.argmax(prediction, dim=1).cpu().numpy()
        
        # CTC decoding - remove consecutive duplicates and blank tokens
        decoded_chars = []
        prev_char = None
        
        for idx in pred_indices:
            char = self.idx_to_char.get(idx, '')
            
            # Skip blank tokens (index 0)
            if idx == 0:
                prev_char = None
                continue
                
            # Skip consecutive duplicates
            if char != prev_char:
                decoded_chars.append(char)
            
            prev_char = char
        
        return ''.join(decoded_chars)
    
    def predict(self, image_path, return_confidence=False):
        """
        Make prediction on a single image
        
        Args:
            image_path: Path to the image file
            return_confidence: Whether to return confidence scores
            
        Returns:
            Predicted text string, optionally with confidence scores
        """
        # Preprocess image
        image_tensor = self.preprocess_image(image_path)
        
        with torch.no_grad():
            # Forward pass
            prediction = self.model(image_tensor)  # [seq_length, batch_size, vocab_size]
            
            # Apply softmax to get probabilities
            prediction_probs = F.softmax(prediction, dim=2)
            
            # Decode prediction
            predicted_text = self.decode_prediction(prediction)
            
            if return_confidence:
                # Calculate average confidence
                max_probs = torch.max(prediction_probs, dim=2)[0]  # [seq_length, batch_size]
                avg_confidence = torch.mean(max_probs).item()
                return predicted_text, avg_confidence
            
            return predicted_text
    
    def predict_batch(self, image_paths, batch_size=32):
        """
        Make predictions on a batch of images
        
        Args:
            image_paths: List of image paths
            batch_size: Batch size for processing
            
        Returns:
            List of predicted text strings
        """
        predictions = []
        
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i:i + batch_size]
            batch_tensors = []
            
            # Preprocess batch
            for path in batch_paths:
                tensor = self.preprocess_image(path)
                batch_tensors.append(tensor.squeeze(0))  # Remove batch dimension
            
            # Stack tensors
            batch_tensor = torch.stack(batch_tensors).to(self.device)
            
            with torch.no_grad():
                # Forward pass
                batch_predictions = self.model(batch_tensor)  # [seq_length, batch_size, vocab_size]
                
                # Decode each prediction in the batch
                for j in range(batch_predictions.size(1)):
                    pred = batch_predictions[:, j:j+1, :]  # [seq_length, 1, vocab_size]
                    decoded_text = self.decode_prediction(pred)
                    predictions.append(decoded_text)
        
        return predictions
    
    def predict_from_directory(self, input_dir, output_file=None, image_extensions=('.png', '.jpg', '.jpeg')):
        """
        Make predictions on all images in a directory
        
        Args:
            input_dir: Directory containing images
            output_file: Optional output file to save results
            image_extensions: Tuple of valid image extensions
            
        Returns:
            Dictionary mapping image paths to predictions
        """
        input_dir = Path(input_dir)
        image_paths = []
        
        # Find all image files
        for ext in image_extensions:
            image_paths.extend(list(input_dir.glob(f'*{ext}')))
            image_paths.extend(list(input_dir.glob(f'*{ext.upper()}')))
        
        print(f"Found {len(image_paths)} images in {input_dir}")
        
        # Make predictions
        predictions = {}
        for image_path in image_paths:
            try:
                predicted_text, confidence = self.predict(str(image_path), return_confidence=True)
                predictions[str(image_path)] = {
                    'text': predicted_text,
                    'confidence': confidence
                }
                print(f"{image_path.name}: {predicted_text} (confidence: {confidence:.3f})")
            except Exception as e:
                print(f"Error processing {image_path.name}: {e}")
                predictions[str(image_path)] = {
                    'text': '',
                    'confidence': 0.0,
                    'error': str(e)
                }
        
        # Save results if output file specified
        if output_file:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(predictions, f, indent=2, ensure_ascii=False)
            print(f"Results saved to {output_file}")
        
        return predictions


def main():
    """Main function for command line inference"""
    parser = argparse.ArgumentParser(description='OCR Inference for Prescription Images')
    parser.add_argument('--model_path', type=str, required=True, help='Path to trained model checkpoint')
    parser.add_argument('--input', type=str, required=True, help='Input image path or directory')
    parser.add_argument('--output', type=str, default=None, help='Output file for results (JSON format)')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for processing multiple images')
    parser.add_argument('--device', type=str, default=None, help='Device to use (cuda/cpu)')
    
    args = parser.parse_args()
    
    # Initialize OCR model
    device = torch.device(args.device) if args.device else None
    ocr = PrescriptionOCR(args.model_path, device=device)
    
    # Check if input is file or directory
    if os.path.isfile(args.input):
        # Single file prediction
        predicted_text, confidence = ocr.predict(args.input, return_confidence=True)
        print(f"Predicted text: {predicted_text}")
        print(f"Confidence: {confidence:.3f}")
        
        if args.output:
            result = {
                'image_path': args.input,
                'predicted_text': predicted_text,
                'confidence': confidence
            }
            with open(args.output, 'w', encoding='utf-8') as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            print(f"Result saved to {args.output}")
            
    elif os.path.isdir(args.input):
        # Directory prediction
        predictions = ocr.predict_from_directory(args.input, args.output)
        print(f"\nProcessed {len(predictions)} images")
        
    else:
        print(f"Error: {args.input} is not a valid file or directory")


if __name__ == '__main__':
    main()


# Example usage:
"""
# Single image prediction
python inference.py --model_path checkpoints/best_model.pth --input path/to/image.png

# Directory prediction
python inference.py --model_path checkpoints/best_model.pth --input path/to/images/ --output results.json

# Batch prediction with specific device
python inference.py --model_path checkpoints/best_model.pth --input path/to/images/ --batch_size 16 --device cuda
"""