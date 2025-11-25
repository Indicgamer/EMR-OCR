"""
Colab-specific training class with additional features
"""
import torch
import os
import json
from datetime import datetime
import time

from train import Trainer


class ColabTrainer(Trainer):
    """Enhanced trainer for Google Colab with additional features"""
    
    def __init__(self, config):
        super().__init__(config)
        self.session_start_time = time.time()
        self.colab_timeout_hours = 11.5  # Conservative estimate
        
        # Colab-specific settings
        self.auto_save_interval = config.get('auto_save_interval', 10)  # epochs
        self.memory_cleanup_interval = config.get('memory_cleanup_interval', 20)  # epochs
        
        self.logger.info("🚀 ColabTrainer initialized")
        self.logger.info(f"⏰ Session timeout set to {self.colab_timeout_hours} hours")
    
    def check_session_time(self):
        """Check if approaching Colab timeout"""
        elapsed_hours = (time.time() - self.session_start_time) / 3600
        remaining_hours = self.colab_timeout_hours - elapsed_hours
        
        if remaining_hours < 1.0:
            self.logger.warning(f"⚠️  Session approaching timeout! {remaining_hours:.1f} hours remaining")
            return True
        elif remaining_hours < 2.0:
            self.logger.info(f"⏰ {remaining_hours:.1f} hours remaining in session")
        
        return False
    
    def cleanup_memory(self, epoch):
        """Clean up GPU memory periodically"""
        if epoch % self.memory_cleanup_interval == 0:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                import gc
                gc.collect()
                
                # Log memory usage
                memory_allocated = torch.cuda.memory_allocated() / 1024**3  # GB
                memory_reserved = torch.cuda.memory_reserved() / 1024**3   # GB
                self.logger.info(f"🧹 Memory cleanup - Allocated: {memory_allocated:.2f}GB, Reserved: {memory_reserved:.2f}GB")
    
    def auto_save(self, epoch):
        """Automatic checkpoint saving for Colab sessions"""
        if epoch % self.auto_save_interval == 0:
            self.logger.info(f"💾 Auto-saving checkpoint at epoch {epoch}")
            
            # Save current state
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
            
            # Save to local checkpoint
            auto_save_path = os.path.join(self.config['checkpoint_dir'], f'auto_save_epoch_{epoch}.pth')
            torch.save(checkpoint_data, auto_save_path)
            
            # Save to Google Drive if configured
            if self.save_to_drive and self.drive_path:
                try:
                    drive_auto_save = os.path.join(self.drive_path, f'auto_save_epoch_{epoch}.pth')
                    torch.save(checkpoint_data, drive_auto_save)
                    self.logger.info(f"💾 Auto-save backed up to Drive: {drive_auto_save}")
                except Exception as e:
                    self.logger.error(f"❌ Failed to backup to Drive: {e}")
    
    def train(self):
        """Enhanced training loop with Colab-specific features"""
        self.logger.info("🎯 Starting ColabTrainer training loop...")
        
        try:
            for epoch in range(self.start_epoch, self.config['num_epochs']):
                # Check session time before each epoch
                if self.check_session_time():
                    self.logger.warning("⚠️  Approaching session timeout - saving and stopping")
                    self.auto_save(epoch)
                    break
                
                # Train epoch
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
                
                # Log to console with Colab-friendly formatting
                self.logger.info(
                    f'📊 Epoch {epoch:3d} | '
                    f'Train Loss: {train_loss:.4f} | Train Acc: {train_accuracy:.4f} | '
                    f'Val Loss: {val_loss:.4f} | Val Acc: {val_accuracy:.4f} | '
                    f'LR: {self.optimizer.param_groups[0]["lr"]:.2e}'
                )
                
                # Save best checkpoint
                is_best = val_accuracy > self.best_val_accuracy
                if is_best:
                    self.best_val_loss = val_loss
                    self.best_val_accuracy = val_accuracy
                    self.logger.info(f"🎉 New best accuracy: {val_accuracy:.4f}")
                
                # Regular checkpoint saving
                from utils.utils import save_checkpoint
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
                }\n                \n                if self.use_amp:\n                    checkpoint_data['scaler_state_dict'] = self.scaler.state_dict()
                
                save_checkpoint(checkpoint_data, is_best, self.config['checkpoint_dir'])
                
                # Save to Google Drive if best
                if self.save_to_drive and self.drive_path and is_best:
                    self.save_checkpoint_to_drive()
                
                # Periodic auto-save
                self.auto_save(epoch)
                
                # Memory cleanup
                self.cleanup_memory(epoch)
                
                # Early stopping
                if hasattr(self, 'patience_counter'):
                    if val_loss < self.best_val_loss:
                        self.patience_counter = 0
                    else:
                        self.patience_counter += 1
                        if self.patience_counter >= self.config['patience']:
                            self.logger.info(f"⏹️  Early stopping at epoch {epoch}")
                            break
                else:
                    self.patience_counter = 0
        
        except KeyboardInterrupt:
            self.logger.info("⚠️  Training interrupted by user")
            self.auto_save(epoch if 'epoch' in locals() else self.start_epoch)
            
        except Exception as e:
            self.logger.error(f"❌ Training error: {e}")
            self.auto_save(epoch if 'epoch' in locals() else self.start_epoch)
            raise
        
        finally:
            # Final cleanup and summary
            self.logger.info("🏁 Training completed!")
            self.logger.info(f"🏆 Best validation accuracy: {self.best_val_accuracy:.4f}")
            
            # Display session statistics
            total_hours = (time.time() - self.session_start_time) / 3600
            self.logger.info(f"⏱️  Total training time: {total_hours:.2f} hours")
            
            self.writer.close()
            
            # Clean up GPU memory
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                import gc
                gc.collect()
    
    def display_progress_summary(self):
        """Display a summary of training progress"""
        print("=" * 60)
        print("🎯 TRAINING PROGRESS SUMMARY")
        print("=" * 60)
        print(f"📊 Best Validation Accuracy: {self.best_val_accuracy:.4f}")
        print(f"📉 Best Validation Loss: {self.best_val_loss:.4f}")
        print(f"🔄 Completed Epochs: {self.start_epoch}")
        
        # Check checkpoint locations
        checkpoint_path = os.path.join(self.config['checkpoint_dir'], 'best_model.pth')
        if os.path.exists(checkpoint_path):
            print(f"💾 Best Model Saved: {checkpoint_path}")
        
        if self.drive_path:
            drive_checkpoint = os.path.join(self.drive_path, 'best_model.pth')
            if os.path.exists(drive_checkpoint):
                print(f"☁️  Drive Backup: {drive_checkpoint}")
        
        print("=" * 60)


def create_colab_trainer(custom_config=None):
    """Factory function to create ColabTrainer with optimized settings"""
    
    # Default Colab configuration
    default_config = {
        'data_root': "/content/Doctor's Handwritten Prescription BD dataset",
        'batch_size': 64 if torch.cuda.is_available() else 16,
        'num_epochs': 50,
        'learning_rate': 1e-3,
        'weight_decay': 1e-4,
        'hidden_size': 256,
        'input_channels': 3,
        'grad_clip': 5.0,
        'patience': 10,
        'num_workers': 2,
        'log_interval': 50,
        'checkpoint_dir': '/content/ocr_model/checkpoints',
        'log_dir': '/content/ocr_model/logs',
        'resume_checkpoint': None,
        'mixed_precision': torch.cuda.is_available(),
        'save_to_drive': True,
        'drive_path': '/content/drive/MyDrive/OCR_Checkpoints',
        'auto_save_interval': 10,
        'memory_cleanup_interval': 20,
    }
    
    # Update with custom config if provided
    if custom_config:
        default_config.update(custom_config)
    
    # Create directories
    for dir_path in [default_config['checkpoint_dir'], default_config['log_dir']]:
        os.makedirs(dir_path, exist_ok=True)
    
    if default_config['drive_path']:
        os.makedirs(default_config['drive_path'], exist_ok=True)
    
    return ColabTrainer(default_config)