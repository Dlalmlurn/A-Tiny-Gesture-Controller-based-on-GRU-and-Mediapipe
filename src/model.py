"""
PyTorch Model Architecture for Gesture Recognition

This module defines the neural network architecture for gesture classification.

Architecture:
    Input: (Batch, 30, 63)
    - GRU Layer 1 (128 units, bidirectional=False)
    - Dropout (0.2)
    - GRU Layer 2 (64 units)
    - Dropout (0.2)
    - Dense Layer (32 units, ReLU)
    - Output Layer (5 units, Softmax)

Why GRU over LSTM?
    - Fewer parameters (faster training/inference)
    - Less prone to overfitting on small datasets
    - Comparable performance for gesture recognition
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GestureRecognitionModel(nn.Module):
    """
    GRU-based model for gesture recognition

    Args:
        input_size: Number of features per timestep (default: 63)
        hidden_sizes: List of hidden layer sizes (default: [128, 64])
        num_classes: Number of gesture classes (default: 5)
        dropout_rate: Dropout probability (default: 0.2)
        use_lstm: Use LSTM instead of GRU (default: False)
        bidirectional: Use bidirectional RNN (default: False)
    """

    def __init__(self,
                 input_size=63,
                 hidden_sizes=[128, 64],
                 num_classes=5,
                 dropout_rate=0.2,
                 use_lstm=False,
                 bidirectional=False):
        super(GestureRecognitionModel, self).__init__()

        self.input_size = input_size
        self.hidden_sizes = hidden_sizes
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
        self.use_lstm = use_lstm
        self.bidirectional = bidirectional

        # Choose RNN type
        RNN = nn.LSTM if use_lstm else nn.GRU

        # First RNN layer
        self.rnn1 = RNN(
            input_size=input_size,
            hidden_size=hidden_sizes[0],
            num_layers=1,
            batch_first=True,
            dropout=0,
            bidirectional=bidirectional
        )
        self.dropout1 = nn.Dropout(dropout_rate)

        # Calculate input size for second RNN layer
        rnn2_input_size = hidden_sizes[0] * (2 if bidirectional else 1)

        # Second RNN layer
        self.rnn2 = RNN(
            input_size=rnn2_input_size,
            hidden_size=hidden_sizes[1],
            num_layers=1,
            batch_first=True,
            dropout=0,
            bidirectional=bidirectional
        )
        self.dropout2 = nn.Dropout(dropout_rate)

        # Calculate input size for dense layer
        dense_input_size = hidden_sizes[1] * (2 if bidirectional else 1)

        # Dense layers
        self.fc1 = nn.Linear(dense_input_size, 32)
        self.dropout3 = nn.Dropout(dropout_rate)

        # Output layer
        self.fc2 = nn.Linear(32, num_classes)

    def forward(self, x):
        """
        Forward pass

        Args:
            x: Input tensor of shape (batch, seq_len, input_size)

        Returns:
            Output tensor of shape (batch, num_classes)
        """
        # First RNN layer
        # x shape: (batch, 30, 63)
        out, _ = self.rnn1(x)
        # out shape: (batch, 30, hidden_sizes[0]) or (batch, 30, hidden_sizes[0]*2)
        out = self.dropout1(out)

        # Second RNN layer
        out, _ = self.rnn2(out)
        # out shape: (batch, 30, hidden_sizes[1]) or (batch, 30, hidden_sizes[1]*2)
        out = self.dropout2(out)

        # Take the last timestep output
        out = out[:, -1, :]
        # out shape: (batch, hidden_sizes[1]) or (batch, hidden_sizes[1]*2)

        # Dense layer
        out = self.fc1(out)
        out = F.relu(out)
        out = self.dropout3(out)

        # Output layer
        out = self.fc2(out)
        # out shape: (batch, num_classes)

        return out

    def predict_proba(self, x):
        """
        Predict with softmax probabilities

        Args:
            x: Input tensor

        Returns:
            Probability distribution
        """
        logits = self.forward(x)
        return F.softmax(logits, dim=1)


def create_gesture_model(input_size=63,
                         hidden_sizes=[128, 64],
                         num_classes=5,
                         dropout_rate=0.2,
                         use_lstm=False,
                         bidirectional=False):
    """
    Create gesture recognition model

    Args:
        input_size: Number of features per timestep
        hidden_sizes: List of RNN hidden sizes
        num_classes: Number of gesture classes
        dropout_rate: Dropout rate
        use_lstm: Use LSTM instead of GRU
        bidirectional: Use bidirectional RNN

    Returns:
        PyTorch model
    """
    model = GestureRecognitionModel(
        input_size=input_size,
        hidden_sizes=hidden_sizes,
        num_classes=num_classes,
        dropout_rate=dropout_rate,
        use_lstm=use_lstm,
        bidirectional=bidirectional
    )
    return model


def count_parameters(model):
    """
    Count trainable and total parameters

    Args:
        model: PyTorch model

    Returns:
        Dictionary with parameter counts
    """
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    return {
        'trainable': trainable,
        'non_trainable': total - trainable,
        'total': total
    }


if __name__ == "__main__":
    # Test model creation
    print("=" * 60)
    print("Testing PyTorch Model Architecture")
    print("=" * 60)

    # Create GRU model
    print("\n1. Standard GRU Model:")
    print("-" * 60)
    gru_model = create_gesture_model(use_lstm=False, bidirectional=False)
    print(gru_model)

    params = count_parameters(gru_model)
    print(f"\nParameters:")
    print(f"  Trainable: {params['trainable']:,}")
    print(f"  Non-trainable: {params['non_trainable']:,}")
    print(f"  Total: {params['total']:,}")

    # Test forward pass
    print("\n2. Testing Forward Pass:")
    print("-" * 60)
    batch_size = 4
    seq_len = 30
    input_size = 63

    x = torch.randn(batch_size, seq_len, input_size)
    print(f"Input shape: {x.shape}")

    output = gru_model(x)
    print(f"Output shape: {output.shape}")

    probs = gru_model.predict_proba(x)
    print(f"Probabilities shape: {probs.shape}")
    print(f"Probabilities sum: {probs.sum(dim=1)}")

    # Create LSTM model
    print("\n3. Standard LSTM Model:")
    print("-" * 60)
    lstm_model = create_gesture_model(use_lstm=True, bidirectional=False)

    params = count_parameters(lstm_model)
    print(f"Parameters:")
    print(f"  Trainable: {params['trainable']:,}")
    print(f"  Non-trainable: {params['non_trainable']:,}")
    print(f"  Total: {params['total']:,}")

    # Create Bidirectional GRU model
    print("\n4. Bidirectional GRU Model:")
    print("-" * 60)
    bi_model = create_gesture_model(use_lstm=False, bidirectional=True)

    params = count_parameters(bi_model)
    print(f"Parameters:")
    print(f"  Trainable: {params['trainable']:,}")
    print(f"  Non-trainable: {params['non_trainable']:,}")
    print(f"  Total: {params['total']:,}")

    print("\n" + "=" * 60)
    print("Model Testing Complete!")
    print("=" * 60)
