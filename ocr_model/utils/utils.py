"""
Utility functions for the OCR project
"""
import torch
import torch.nn.functional as F
import os
import logging
import shutil
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import editdistance


def setup_logging(log_dir):
    """Setup logging configuration"""
    os.makedirs(log_dir, exist_ok=True)
    
    log_file = os.path.join(log_dir, f'training_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    
    return logging.getLogger(__name__)


def save_checkpoint(state, is_best, checkpoint_dir):
    """Save model checkpoint"""
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Save regular checkpoint
    checkpoint_path = os.path.join(checkpoint_dir, 'checkpoint.pth')
    torch.save(state, checkpoint_path)
    
    # Save best model
    if is_best:
        best_path = os.path.join(checkpoint_dir, 'best_model.pth')
        shutil.copyfile(checkpoint_path, best_path)


def load_checkpoint(checkpoint_path, device):
    """Load model checkpoint"""
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"No checkpoint found at {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    return checkpoint


def calculate_accuracy(predictions, target_texts, dataset):
    """
    Calculate character-level and word-level accuracy
    
    Args:
        predictions: Model output [seq_length, batch_size, vocab_size]
        target_texts: List of target text strings
        dataset: Dataset object containing decoding functions
        
    Returns:
        Average accuracy score
    """
    predictions = predictions.permute(1, 0, 2)  # [batch_size, seq_length, vocab_size]
    batch_size = predictions.size(0)
    
    total_char_accuracy = 0.0
    total_word_accuracy = 0.0
    
    for i in range(batch_size):
        # Get prediction for this sample
        pred = predictions[i]  # [seq_length, vocab_size]
        pred_indices = torch.argmax(pred, dim=1).cpu().numpy()
        
        # Decode prediction using CTC decoding
        predicted_text = decode_ctc_prediction(pred_indices, dataset.idx_to_char)
        target_text = target_texts[i]
        
        # Character-level accuracy (edit distance)
        char_accuracy = 1.0 - (editdistance.eval(predicted_text, target_text) / max(len(target_text), 1))
        total_char_accuracy += max(0.0, char_accuracy)
        
        # Word-level accuracy (exact match)
        word_accuracy = 1.0 if predicted_text.strip() == target_text.strip() else 0.0
        total_word_accuracy += word_accuracy
    
    avg_char_accuracy = total_char_accuracy / batch_size
    return avg_char_accuracy


def decode_ctc_prediction(pred_indices, idx_to_char):
    """
    Decode CTC prediction to text
    
    Args:
        pred_indices: Numpy array of predicted indices
        idx_to_char: Dictionary mapping indices to characters
        
    Returns:
        Decoded text string
    """
    decoded_chars = []
    prev_char = None
    
    for idx in pred_indices:
        char = idx_to_char.get(idx, '')
        
        # Skip blank tokens (index 0)
        if idx == 0:
            prev_char = None
            continue
            
        # Skip consecutive duplicates
        if char != prev_char:
            decoded_chars.append(char)
        
        prev_char = char
    
    return ''.join(decoded_chars)


class ModelEvaluator:
    """Class for comprehensive model evaluation"""
    
    def __init__(self, model, dataset, device):
        self.model = model
        self.dataset = dataset
        self.device = device
        self.model.eval()
    
    def evaluate_on_dataloader(self, dataloader):
        """Evaluate model on a dataloader"""
        all_predictions = []
        all_targets = []
        total_loss = 0.0
        
        criterion = torch.nn.CTCLoss(blank=0, reduction='mean', zero_infinity=True)
        
        with torch.no_grad():
            for batch in dataloader:
                images = batch['images'].to(self.device)
                targets = batch['targets'].to(self.device)
                target_lengths = batch['target_lengths'].to(self.device)
                target_texts = batch['target_texts']
                
                # Forward pass
                predictions = self.model(images)
                
                # Calculate loss
                pred_lengths = torch.full(size=(images.size(0),), fill_value=predictions.size(0), dtype=torch.long)
                
                # Flatten targets for CTC loss
                targets_flat = []
                for i, length in enumerate(target_lengths):
                    targets_flat.extend(targets[i][:length].tolist())
                targets_flat = torch.tensor(targets_flat, device=self.device)
                
                loss = criterion(predictions, targets_flat, pred_lengths, target_lengths)
                total_loss += loss.item()
                
                # Decode predictions
                predictions_cpu = predictions.permute(1, 0, 2).cpu()  # [batch_size, seq_length, vocab_size]
                
                for i in range(predictions_cpu.size(0)):
                    pred = predictions_cpu[i]
                    pred_indices = torch.argmax(pred, dim=1).numpy()
                    predicted_text = decode_ctc_prediction(pred_indices, self.dataset.idx_to_char)
                    
                    all_predictions.append(predicted_text)
                    all_targets.append(target_texts[i])
        
        avg_loss = total_loss / len(dataloader)
        
        # Calculate metrics
        metrics = self.calculate_metrics(all_predictions, all_targets)
        metrics['avg_loss'] = avg_loss
        
        return metrics, all_predictions, all_targets
    
    def calculate_metrics(self, predictions, targets):
        """Calculate various evaluation metrics"""
        metrics = {}
        
        # Character-level accuracy
        char_accuracies = []
        for pred, target in zip(predictions, targets):
            char_acc = 1.0 - (editdistance.eval(pred, target) / max(len(target), 1))
            char_accuracies.append(max(0.0, char_acc))
        
        metrics['char_accuracy'] = np.mean(char_accuracies)
        
        # Word-level accuracy (exact match)
        word_accuracies = [1.0 if pred.strip() == target.strip() else 0.0 
                          for pred, target in zip(predictions, targets)]
        metrics['word_accuracy'] = np.mean(word_accuracies)
        
        # BLEU-like score (n-gram similarity)
        bleu_scores = []
        for pred, target in zip(predictions, targets):
            pred_chars = set(pred)
            target_chars = set(target)
            if len(target_chars) > 0:
                bleu = len(pred_chars.intersection(target_chars)) / len(target_chars)
            else:
                bleu = 1.0 if len(pred_chars) == 0 else 0.0
            bleu_scores.append(bleu)
        
        metrics['bleu_score'] = np.mean(bleu_scores)
        
        return metrics
    
    def plot_predictions(self, predictions, targets, num_samples=10, save_path=None):
        """Plot sample predictions vs targets"""
        fig, axes = plt.subplots(num_samples, 1, figsize=(12, 2*num_samples))
        if num_samples == 1:
            axes = [axes]
        
        for i in range(min(num_samples, len(predictions))):
            ax = axes[i]
            ax.text(0.1, 0.7, f"Target: {targets[i]}", fontsize=12, color='green')
            ax.text(0.1, 0.3, f"Predicted: {predictions[i]}", fontsize=12, color='blue')
            
            # Calculate similarity
            similarity = 1.0 - (editdistance.eval(predictions[i], targets[i]) / max(len(targets[i]), 1))
            ax.text(0.1, 0.1, f"Similarity: {similarity:.3f}", fontsize=10, color='red')
            
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis('off')
            ax.set_title(f"Sample {i+1}")
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def character_distribution_analysis(self, predictions, targets, save_path=None):
        """Analyze character distribution in predictions vs targets"""
        # Count characters
        pred_chars = {}
        target_chars = {}
        
        for pred in predictions:
            for char in pred:
                pred_chars[char] = pred_chars.get(char, 0) + 1
        
        for target in targets:
            for char in target:
                target_chars[char] = target_chars.get(char, 0) + 1
        
        # Create comparison plot
        all_chars = set(list(pred_chars.keys()) + list(target_chars.keys()))
        chars = sorted(list(all_chars))
        
        pred_counts = [pred_chars.get(char, 0) for char in chars]
        target_counts = [target_chars.get(char, 0) for char in chars]
        
        fig, ax = plt.subplots(1, 1, figsize=(15, 6))
        
        x = np.arange(len(chars))
        width = 0.35
        
        ax.bar(x - width/2, target_counts, width, label='Target', alpha=0.7)
        ax.bar(x + width/2, pred_counts, width, label='Predicted', alpha=0.7)
        
        ax.set_xlabel('Characters')
        ax.set_ylabel('Frequency')
        ax.set_title('Character Distribution: Target vs Predicted')
        ax.set_xticks(x)
        ax.set_xticklabels(chars, rotation=45)
        ax.legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()


def visualize_training_history(log_dir, save_path=None):
    """Visualize training history from tensorboard logs"""
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        
        # Load tensorboard data
        event_acc = EventAccumulator(log_dir)
        event_acc.Reload()
        
        # Get scalar data
        train_loss = event_acc.Scalars('Train/Epoch_Loss')
        val_loss = event_acc.Scalars('Val/Epoch_Loss')
        train_acc = event_acc.Scalars('Train/Epoch_Accuracy')
        val_acc = event_acc.Scalars('Val/Epoch_Accuracy')
        
        # Extract values
        train_loss_values = [s.value for s in train_loss]
        val_loss_values = [s.value for s in val_loss]
        train_acc_values = [s.value for s in train_acc]
        val_acc_values = [s.value for s in val_acc]
        
        epochs = range(1, len(train_loss_values) + 1)
        
        # Create plots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Loss plot
        ax1.plot(epochs, train_loss_values, label='Train Loss', color='blue')
        ax1.plot(epochs, val_loss_values, label='Val Loss', color='red')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Accuracy plot
        ax2.plot(epochs, train_acc_values, label='Train Accuracy', color='blue')
        ax2.plot(epochs, val_acc_values, label='Val Accuracy', color='red')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.set_title('Training and Validation Accuracy')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
        
    except ImportError:
        print("tensorboard not available for visualization")
    except Exception as e:
        print(f"Error visualizing training history: {e}")