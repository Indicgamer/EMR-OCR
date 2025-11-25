"""
CRNN (Convolutional Recurrent Neural Network) model for handwritten text recognition
Combines CNN feature extraction with LSTM sequence modeling and CTC decoding
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """Residual block for improved gradient flow"""
    
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # Shortcut connection
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class CNNFeatureExtractor(nn.Module):
    """CNN backbone for feature extraction from images"""
    
    def __init__(self, input_channels=3):
        super(CNNFeatureExtractor, self).__init__()
        
        # Initial convolution
        self.conv1 = nn.Conv2d(input_channels, 64, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        
        # Residual blocks
        self.layer1 = self._make_layer(64, 64, 2, stride=1)
        self.layer2 = self._make_layer(64, 128, 2, stride=2)
        self.layer3 = self._make_layer(128, 256, 2, stride=2)
        self.layer4 = self._make_layer(256, 512, 2, stride=2)
        
        # Additional conv layers for feature refinement
        self.conv_final = nn.Sequential(
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),  # Reduce height only
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True)
        )
        
    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(ResidualBlock(in_channels, out_channels, stride))
        for _ in range(1, blocks):
            layers.append(ResidualBlock(out_channels, out_channels))
        return nn.Sequential(*layers)
    
    def forward(self, x):
        # Input shape: [batch_size, channels, height, width]
        out = F.relu(self.bn1(self.conv1(x)))
        
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        
        out = self.conv_final(out)
        
        # Reshape for RNN: [batch_size, channels, height, width] -> [batch_size, width, channels*height]
        batch_size, channels, height, width = out.size()
        out = out.permute(0, 3, 1, 2)  # [batch_size, width, channels, height]
        out = out.contiguous().view(batch_size, width, channels * height)
        
        return out


class BidirectionalLSTM(nn.Module):
    """Bidirectional LSTM layer"""
    
    def __init__(self, input_size, hidden_size, output_size):
        super(BidirectionalLSTM, self).__init__()
        self.rnn = nn.LSTM(input_size, hidden_size, bidirectional=True, batch_first=True)
        self.linear = nn.Linear(hidden_size * 2, output_size)
        
    def forward(self, x):
        # x shape: [batch_size, sequence_length, input_size]
        rnn_out, _ = self.rnn(x)  # [batch_size, sequence_length, hidden_size * 2]
        output = self.linear(rnn_out)  # [batch_size, sequence_length, output_size]
        return output


class CRNN(nn.Module):
    """Complete CRNN model for handwritten text recognition"""
    
    def __init__(self, vocab_size, input_channels=3, hidden_size=256):
        super(CRNN, self).__init__()
        
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        
        # CNN feature extractor
        self.cnn = CNNFeatureExtractor(input_channels)
        
        # Calculate CNN output features
        # After all conv and pooling operations, height should be 4 (64/16)
        # Width remains the same due to (2,1) pooling
        cnn_output_size = 512 * 4  # 512 channels * 4 height
        
        # RNN layers
        self.rnn1 = BidirectionalLSTM(cnn_output_size, hidden_size, hidden_size)
        self.rnn2 = BidirectionalLSTM(hidden_size, hidden_size, vocab_size)
        
        # Dropout for regularization
        self.dropout = nn.Dropout(0.2)
        
    def forward(self, x):
        # x shape: [batch_size, channels, height, width]
        
        # CNN feature extraction
        features = self.cnn(x)  # [batch_size, width, feature_size]
        
        # Apply dropout
        features = self.dropout(features)
        
        # RNN sequence modeling
        rnn_out = self.rnn1(features)  # [batch_size, width, hidden_size]
        rnn_out = self.dropout(rnn_out)
        
        output = self.rnn2(rnn_out)  # [batch_size, width, vocab_size]
        
        # Apply log softmax for CTC loss
        output = F.log_softmax(output, dim=2)
        
        # Permute for CTC loss: [width, batch_size, vocab_size]
        output = output.permute(1, 0, 2)
        
        return output


class CTCLoss(nn.Module):
    """CTC Loss wrapper"""
    
    def __init__(self, blank=0):
        super(CTCLoss, self).__init__()
        self.ctc_loss = nn.CTCLoss(blank=blank, reduction='mean', zero_infinity=True)
        
    def forward(self, predictions, targets, pred_lengths, target_lengths):
        """
        Args:
            predictions: [seq_length, batch_size, vocab_size] (log probabilities)
            targets: [batch_size, max_target_length] (target indices)
            pred_lengths: [batch_size] (sequence lengths)
            target_lengths: [batch_size] (target lengths)
        """
        # Flatten targets and remove padding
        targets_flat = []
        for i, length in enumerate(target_lengths):
            targets_flat.extend(targets[i][:length].tolist())
        targets_flat = torch.tensor(targets_flat, device=predictions.device)
        
        loss = self.ctc_loss(predictions, targets_flat, pred_lengths, target_lengths)
        return loss


def create_model(vocab_size, input_channels=3, hidden_size=256):
    """Create CRNN model with specified parameters"""
    model = CRNN(vocab_size, input_channels, hidden_size)
    return model


def count_parameters(model):
    """Count trainable parameters in the model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Test the model
    vocab_size = 100
    model = create_model(vocab_size)
    
    # Test input
    batch_size = 4
    channels = 3
    height = 64
    width = 256
    
    x = torch.randn(batch_size, channels, height, width)
    output = model(x)
    
    print(f"Model created successfully!")
    print(f"Number of parameters: {count_parameters(model):,}")
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Expected output shape: [seq_length, batch_size, vocab_size] = [{width}, {batch_size}, {vocab_size}]")