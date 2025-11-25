"""
Training script for the CRNN OCR model
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import GradScaler, autocast
import os
import argparse
import numpy as np
from tqdm.auto import tqdm  # Better for Jupyter/Colab
import logging
from datetime import datetime
import json
import shutil
import gc

from data_loader import create_data_loaders
from model import create_model, CTCLoss, count_parameters
from utils import setup_logging, save_checkpoint, load_checkpoint, calculate_accuracy


class Trainer:
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.use_amp = config.get('mixed_precision', False) and torch.cuda.is_available()
        
        # Setup logging
        self.logger = setup_logging(config['log_dir'])
        self.writer = SummaryWriter(config['log_dir'])
        
        # Mixed precision scaler
        if self.use_amp:
            self.scaler = GradScaler()
            self.logger.info("Using mixed precision training")
        
        self.logger.info(f"Using device: {self.device}")
        self.logger.info(f"Configuration: {json.dumps(config, indent=2)}")
        
        # Create data loaders
        self.train_loader, self.val_loader, self.test_loader, vocab_size, self.dataset = create_data_loaders(
            data_root=config['data_root'],
            batch_size=config['batch_size'],
            num_workers=config['num_workers']
        )
        
        self.logger.info(f"Vocabulary size: {vocab_size}")
        self.logger.info(f"Training samples: {len(self.train_loader.dataset)}")
        self.logger.info(f"Validation samples: {len(self.val_loader.dataset)}")
        
        # Create model
        self.model = create_model(
            vocab_size=vocab_size,
            input_channels=config['input_channels'],
            hidden_size=config['hidden_size']
        ).to(self.device)
        
        self.logger.info(f"Model parameters: {count_parameters(self.model):,}")
        
        # Loss function
        self.criterion = CTCLoss(blank=0)
        
        # Optimizer
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config['weight_decay']
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            verbose=True
        )
        
        # Training state
        self.start_epoch = 0
        self.best_val_loss = float('inf')
        self.best_val_accuracy = 0.0
        self.save_to_drive = config.get('save_to_drive', False)
        self.drive_path = config.get('drive_path', None)
        
        # Load checkpoint if exists
        if config.get('resume_checkpoint'):
            self.load_checkpoint(config['resume_checkpoint'])
    
    def train_epoch(self, epoch):
        """Train for one epoch"""
        self.model.train()
        running_loss = 0.0
        correct_predictions = 0
        total_predictions = 0
        
        progress_bar = tqdm(self.train_loader, desc=f'Epoch {epoch}')
        
        for batch_idx, batch in enumerate(progress_bar):
            images = batch['images'].to(self.device)
            targets = batch['targets'].to(self.device)
            target_lengths = batch['target_lengths'].to(self.device)
            
            # Forward pass with mixed precision
            self.optimizer.zero_grad()
            
            if self.use_amp:
                with autocast():
                    predictions = self.model(images)  # [seq_length, batch_size, vocab_size]
                    pred_lengths = torch.full(size=(images.size(0),), fill_value=predictions.size(0), dtype=torch.long)
                    loss = self.criterion(predictions, targets, pred_lengths, target_lengths)
                
                # Backward pass with gradient scaling
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config['grad_clip'])
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                predictions = self.model(images)  # [seq_length, batch_size, vocab_size]
                pred_lengths = torch.full(size=(images.size(0),), fill_value=predictions.size(0), dtype=torch.long)
                loss = self.criterion(predictions, targets, pred_lengths, target_lengths)
                
                # Backward pass
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config['grad_clip'])
                self.optimizer.step()
            
            # Update metrics
            running_loss += loss.item()
            
            # Calculate accuracy
            with torch.no_grad():
                accuracy = calculate_accuracy(predictions, batch['target_texts'], self.dataset)
                correct_predictions += accuracy * images.size(0)
                total_predictions += images.size(0)
            
            # Update progress bar
            avg_loss = running_loss / (batch_idx + 1)
            avg_accuracy = correct_predictions / total_predictions
            progress_bar.set_postfix({
                'Loss': f'{avg_loss:.4f}',
                'Acc': f'{avg_accuracy:.4f}'
            })
            
            # Log to tensorboard
            if batch_idx % self.config['log_interval'] == 0:
                step = epoch * len(self.train_loader) + batch_idx
                self.writer.add_scalar('Train/BatchLoss', loss.item(), step)
                self.writer.add_scalar('Train/BatchAccuracy', accuracy, step)
        
        avg_loss = running_loss / len(self.train_loader)
        avg_accuracy = correct_predictions / total_predictions
        
        return avg_loss, avg_accuracy
    
    def validate(self, epoch):
        """Validate the model"""
        self.model.eval()
        running_loss = 0.0
        correct_predictions = 0
        total_predictions = 0
        
        with torch.no_grad():
            progress_bar = tqdm(self.val_loader, desc=f'Validation {epoch}')
            
            for batch in progress_bar:
                images = batch['images'].to(self.device)
                targets = batch['targets'].to(self.device)
                target_lengths = batch['target_lengths'].to(self.device)
                
                # Forward pass
                predictions = self.model(images)
                
                # Calculate sequence lengths for predictions
                pred_lengths = torch.full(size=(images.size(0),), fill_value=predictions.size(0), dtype=torch.long)
                
                # Calculate loss
                loss = self.criterion(predictions, targets, pred_lengths, target_lengths)
                running_loss += loss.item()
                
                # Calculate accuracy
                accuracy = calculate_accuracy(predictions, batch['target_texts'], self.dataset)
                correct_predictions += accuracy * images.size(0)
                total_predictions += images.size(0)
                
                # Update progress bar
                avg_loss = running_loss / (progress_bar.n + 1)
                avg_accuracy = correct_predictions / total_predictions
                progress_bar.set_postfix({
                    'Loss': f'{avg_loss:.4f}',
                    'Acc': f'{avg_accuracy:.4f}'
                })
        
        avg_loss = running_loss / len(self.val_loader)
        avg_accuracy = correct_predictions / total_predictions
        
        return avg_loss, avg_accuracy
    
    def train(self):
        """Main training loop"""
        self.logger.info("Starting training...")
        
        for epoch in range(self.start_epoch, self.config['num_epochs']):
            # Train
            train_loss, train_accuracy = self.train_epoch(epoch)
            
            # Validate
            val_loss, val_accuracy = self.validate(epoch)
            
            # Learning rate scheduling
            self.scheduler.step(val_loss)
            
            # Log metrics
            self.writer.add_scalar('Train/Epoch_Loss', train_loss, epoch)
            self.writer.add_scalar('Train/Epoch_Accuracy', train_accuracy, epoch)
            self.writer.add_scalar('Val/Epoch_Loss', val_loss, epoch)
            self.writer.add_scalar('Val/Epoch_Accuracy', val_accuracy, epoch)
            self.writer.add_scalar('Learning_Rate', self.optimizer.param_groups[0]['lr'], epoch)
            
            # Log to console
            self.logger.info(
                f'Epoch {epoch:3d} | '
                f'Train Loss: {train_loss:.4f} | Train Acc: {train_accuracy:.4f} | '
                f'Val Loss: {val_loss:.4f} | Val Acc: {val_accuracy:.4f} | '
                f'LR: {self.optimizer.param_groups[0]["lr"]:.2e}'
            )
            
            # Save checkpoint
            is_best = val_accuracy > self.best_val_accuracy
            if is_best:
                self.best_val_loss = val_loss
                self.best_val_accuracy = val_accuracy
            
            checkpoint_data = {
                'epoch': epoch + 1,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'scheduler_state_dict': self.scheduler.state_dict(),
                'best_val_loss': self.best_val_loss,
                'best_val_accuracy': self.best_val_accuracy,
                'vocab_size': self.dataset.vocab_size,
                'char_to_idx': self.dataset.char_to_idx,
                'idx_to_char': self.dataset.idx_to_char,
                'config': self.config
            }
            
            if self.use_amp:
                checkpoint_data['scaler_state_dict'] = self.scaler.state_dict()
            
            save_checkpoint(checkpoint_data, is_best, self.config['checkpoint_dir'])
            
            # Save to Google Drive if configured
            if self.save_to_drive and self.drive_path and is_best:
                self.save_checkpoint_to_drive()
            
            # Early stopping
            if hasattr(self, 'patience_counter'):
                if val_loss < self.best_val_loss:
                    self.patience_counter = 0
                else:
                    self.patience_counter += 1
                    if self.patience_counter >= self.config['patience']:
                        self.logger.info(f"Early stopping at epoch {epoch}")
                        break
            else:
                self.patience_counter = 0
        
        self.logger.info("Training completed!")
        self.logger.info(f"Best validation accuracy: {self.best_val_accuracy:.4f}")
        self.writer.close()
        
        # Clean up GPU memory
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()
    
    def load_checkpoint(self, checkpoint_path):
        """Load model checkpoint"""
        checkpoint = load_checkpoint(checkpoint_path, self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        if self.use_amp and 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        
        self.start_epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['best_val_loss']
        self.best_val_accuracy = checkpoint['best_val_accuracy']
        self.logger.info(f"Loaded checkpoint from epoch {self.start_epoch}")
    
    def save_checkpoint_to_drive(self):
        """Save best checkpoint to Google Drive"""
        try:
            if not self.drive_path:
                return
            
            os.makedirs(self.drive_path, exist_ok=True)
            
            # Copy best model
            best_model_path = os.path.join(self.config['checkpoint_dir'], 'best_model.pth')
            if os.path.exists(best_model_path):
                drive_best = os.path.join(self.drive_path, 'best_model.pth')
                shutil.copy2(best_model_path, drive_best)
                self.logger.info(f"Best model saved to Google Drive: {drive_best}")
            
            # Copy latest checkpoint
            checkpoint_path = os.path.join(self.config['checkpoint_dir'], 'checkpoint.pth')
            if os.path.exists(checkpoint_path):
                drive_checkpoint = os.path.join(self.drive_path, f'checkpoint_epoch_{self.start_epoch}.pth')
                shutil.copy2(checkpoint_path, drive_checkpoint)
                
        except Exception as e:
            self.logger.error(f"Failed to save to Google Drive: {e}")


def get_config():
    """Get training configuration"""
    parser = argparse.ArgumentParser(description='Train CRNN OCR model')
    parser.add_argument('--data_root', type=str, 
                       default="./Doctor's Handwritten Prescription BD dataset",
                       help='Path to dataset root directory')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--num_epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--learning_rate', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='Weight decay')
    parser.add_argument('--hidden_size', type=int, default=256, help='RNN hidden size')
    parser.add_argument('--input_channels', type=int, default=3, help='Input image channels')
    parser.add_argument('--grad_clip', type=float, default=5.0, help='Gradient clipping')
    parser.add_argument('--patience', type=int, default=15, help='Early stopping patience')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of data loader workers')
    parser.add_argument('--log_interval', type=int, default=100, help='Log interval')
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints', help='Checkpoint directory')
    parser.add_argument('--log_dir', type=str, default='./logs', help='Log directory')
    parser.add_argument('--resume_checkpoint', type=str, default=None, help='Resume from checkpoint')
    parser.add_argument('--mixed_precision', action='store_true', help='Use mixed precision training')
    parser.add_argument('--save_to_drive', action='store_true', help='Save checkpoints to Google Drive')
    parser.add_argument('--drive_path', type=str, default=None, help='Google Drive path for checkpoints')
    
    args = parser.parse_args()
    
    # Auto-detect Colab environment
    try:
        import google.colab
        if args.data_root == "./Doctor's Handwritten Prescription BD dataset":
            args.data_root = "/content/Doctor's Handwritten Prescription BD dataset"
        if args.checkpoint_dir == './checkpoints':
            args.checkpoint_dir = '/content/ocr_model/checkpoints'
        if args.log_dir == './logs':
            args.log_dir = '/content/ocr_model/logs'
        if args.drive_path is None:
            args.drive_path = '/content/drive/MyDrive/OCR_Checkpoints'
        if not args.mixed_precision and torch.cuda.is_available():
            args.mixed_precision = True
        print("🚀 Detected Google Colab - using optimized paths and settings")
    except ImportError:
        pass
    
    # Create directories
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    if args.drive_path:
        os.makedirs(args.drive_path, exist_ok=True)
    
    return vars(args)


if __name__ == '__main__':
    config = get_config()
    trainer = Trainer(config)
    trainer.train()