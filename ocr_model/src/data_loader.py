"""
Data loader and preprocessing utilities for handwritten prescription OCR
"""
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import cv2
import numpy as np
from PIL import Image
import os
import string
import albumentations as A
from albumentations.pytorch import ToTensorV2


class PrescriptionDataset(Dataset):
    """Dataset class for handwritten prescription images"""
    
    def __init__(self, csv_file, img_dir, transform=None, max_len=25):
        """
        Args:
            csv_file: Path to CSV file with labels
            img_dir: Directory containing images
            transform: Optional transforms to be applied on images
            max_len: Maximum length of text sequences
        """
        self.data = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform
        self.max_len = max_len
        
        # Create character vocabulary
        chars = set()
        for label in self.data['MEDICINE_NAME'].fillna(''):
            chars.update(list(label.lower()))
        for label in self.data['GENERIC_NAME'].fillna(''):
            chars.update(list(label.lower()))
            
        # Add special characters
        chars.update(list(string.ascii_lowercase))
        chars.update(list(string.digits))
        chars.update([' ', '-', '.', ',', '(', ')', '/'])
        
        self.chars = sorted(list(chars))
        self.char_to_idx = {char: idx + 1 for idx, char in enumerate(self.chars)}  # 0 reserved for blank
        self.char_to_idx['<blank>'] = 0
        self.idx_to_char = {idx: char for char, idx in self.char_to_idx.items()}
        self.vocab_size = len(self.char_to_idx)
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        # Get image path and load image
        img_name = self.data.iloc[idx]['IMAGE']
        img_path = os.path.join(self.img_dir, img_name)
        
        try:
            # Load image using PIL first, then convert to numpy
            image = Image.open(img_path).convert('RGB')
            image = np.array(image)
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Return a blank image if loading fails
            image = np.zeros((64, 256, 3), dtype=np.uint8)
        
        # Get labels
        medicine_name = str(self.data.iloc[idx]['MEDICINE_NAME']).lower() if pd.notna(self.data.iloc[idx]['MEDICINE_NAME']) else ''
        generic_name = str(self.data.iloc[idx]['GENERIC_NAME']).lower() if pd.notna(self.data.iloc[idx]['GENERIC_NAME']) else ''
        
        # Use medicine name as primary target, generic name as secondary
        target_text = medicine_name if medicine_name else generic_name
        
        # Apply transforms
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']
        
        # Encode text to indices
        target_indices = self.encode_text(target_text)
        
        return {
            'image': image,
            'target': torch.tensor(target_indices, dtype=torch.long),
            'target_length': torch.tensor(len(target_indices), dtype=torch.long),
            'target_text': target_text
        }
    
    def encode_text(self, text):
        """Convert text to list of character indices"""
        indices = []
        for char in text[:self.max_len]:
            if char in self.char_to_idx:
                indices.append(self.char_to_idx[char])
            else:
                indices.append(self.char_to_idx.get(' ', 0))  # Unknown char -> space
        return indices
    
    def decode_text(self, indices):
        """Convert list of indices back to text"""
        text = ''
        for idx in indices:
            if idx == 0:  # blank token
                continue
            char = self.idx_to_char.get(idx, '')
            text += char
        return text


def get_transforms(is_training=True):
    """Get image transforms for training or validation"""
    if is_training:
        return A.Compose([
            A.Resize(64, 256),  # Height, Width
            A.RandomBrightnessContrast(p=0.3),
            A.GaussNoise(p=0.2),
            A.RandomGamma(p=0.2),
            A.CLAHE(p=0.3),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
    else:
        return A.Compose([
            A.Resize(64, 256),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])


def collate_fn(batch):
    """Custom collate function for DataLoader"""
    images = torch.stack([item['image'] for item in batch])
    
    # Pad target sequences to same length
    max_target_len = max([item['target'].size(0) for item in batch])
    targets = []
    target_lengths = []
    
    for item in batch:
        target = item['target']
        target_length = item['target_length']
        
        # Pad with zeros (blank tokens)
        if target.size(0) < max_target_len:
            padding = torch.zeros(max_target_len - target.size(0), dtype=torch.long)
            target = torch.cat([target, padding])
        
        targets.append(target)
        target_lengths.append(target_length)
    
    targets = torch.stack(targets)
    target_lengths = torch.stack(target_lengths)
    target_texts = [item['target_text'] for item in batch]
    
    return {
        'images': images,
        'targets': targets,
        'target_lengths': target_lengths,
        'target_texts': target_texts
    }


def create_data_loaders(data_root, batch_size=32, num_workers=4):
    """Create train, validation, and test data loaders"""
    
    # Define paths
    train_csv = os.path.join(data_root, "Training/training_labels.csv")
    train_img_dir = os.path.join(data_root, "Training/training_words")
    
    val_csv = os.path.join(data_root, "Validation/validation_labels.csv")
    val_img_dir = os.path.join(data_root, "Validation/validation_words")
    
    test_csv = os.path.join(data_root, "Testing/testing_labels.csv")
    test_img_dir = os.path.join(data_root, "Testing/testing_words")
    
    # Create transforms
    train_transform = get_transforms(is_training=True)
    val_transform = get_transforms(is_training=False)
    
    # Create datasets
    train_dataset = PrescriptionDataset(train_csv, train_img_dir, transform=train_transform)
    val_dataset = PrescriptionDataset(val_csv, val_img_dir, transform=val_transform)
    test_dataset = PrescriptionDataset(test_csv, test_img_dir, transform=val_transform)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader, train_dataset.vocab_size, train_dataset