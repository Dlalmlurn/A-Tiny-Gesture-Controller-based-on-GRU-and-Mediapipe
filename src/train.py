"""
Training Script for Gesture Recognition Model (PyTorch)

This script trains the GRU/LSTM model on preprocessed gesture data.

Features:
- Automatic model checkpoint saving
- Early stopping
- Learning rate scheduling
- Training history visualization

Usage:
    python train.py
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import json

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model import create_gesture_model, count_parameters


class GestureDataset(Dataset):
    """Custom Dataset for gesture sequences"""

    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class GestureModelTrainer:
    """
    Trainer class for gesture recognition model
    """

    def __init__(self,
                 processed_data_dir='data/processed',
                 model_save_dir='data/models',
                 log_dir='logs'):
        """
        Initialize trainer

        Args:
            processed_data_dir: Directory containing processed data
            model_save_dir: Directory to save trained models
            log_dir: Directory for TensorBoard logs
        """
        self.processed_data_dir = processed_data_dir
        self.model_save_dir = model_save_dir
        self.log_dir = log_dir

        # Create directories
        os.makedirs(model_save_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)

        # Gesture names
        self.gestures = ['Swipe_Left', 'Swipe_Right', 'Zoom_In', 'Zoom_Out', 'No_Gesture']

        # Device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        print("=" * 60)
        print("Gesture Model Trainer Initialized (PyTorch)")
        print("=" * 60)
        print(f"Processed Data Directory: {processed_data_dir}")
        print(f"Model Save Directory: {model_save_dir}")
        print(f"Log Directory: {log_dir}")
        print(f"Device: {self.device}")
        print("=" * 60)

    def load_data(self):
        """
        Load preprocessed training and test data

        Returns:
            X_train, X_test, y_train, y_test
        """
        print("\nLoading preprocessed data...")

        X_train = np.load(os.path.join(self.processed_data_dir, 'X_train.npy'))
        X_test = np.load(os.path.join(self.processed_data_dir, 'X_test.npy'))
        y_train = np.load(os.path.join(self.processed_data_dir, 'y_train.npy'))
        y_test = np.load(os.path.join(self.processed_data_dir, 'y_test.npy'))

        print(f"Training data: {X_train.shape}")
        print(f"Training labels: {y_train.shape}")
        print(f"Test data: {X_test.shape}")
        print(f"Test labels: {y_test.shape}")

        # Print class distribution
        print("\nTraining set class distribution:")
        for i, gesture in enumerate(self.gestures):
            count = np.sum(y_train == i)
            percentage = (count / len(y_train)) * 100
            print(f"  {gesture}: {count} ({percentage:.1f}%)")

        return X_train, X_test, y_train, y_test

    def train(self,
             use_lstm=False,
             bidirectional=False,
             hidden_sizes=[128, 64],
             dropout_rate=0.2,
             learning_rate=0.001,
             batch_size=32,
             epochs=100,
             patience=15,
             lr_patience=5):
        """
        Train gesture recognition model

        Args:
            use_lstm: Use LSTM instead of GRU
            bidirectional: Use bidirectional RNN
            hidden_sizes: List of RNN hidden sizes
            dropout_rate: Dropout rate
            learning_rate: Learning rate
            batch_size: Batch size
            epochs: Maximum number of epochs
            patience: Early stopping patience
            lr_patience: Learning rate reduction patience

        Returns:
            model, history
        """
        # Load data
        X_train, X_test, y_train, y_test = self.load_data()

        # Create datasets and dataloaders
        train_dataset = GestureDataset(X_train, y_train)
        test_dataset = GestureDataset(X_test, y_test)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        # Get input shape and number of classes
        input_size = X_train.shape[2]  # 63
        num_classes = len(self.gestures)

        print("\n" + "=" * 60)
        print("Model Configuration")
        print("=" * 60)
        print(f"Input size: {input_size}")
        print(f"Number of classes: {num_classes}")
        print(f"RNN type: {'LSTM' if use_lstm else 'GRU'}")
        print(f"Bidirectional: {bidirectional}")
        print(f"Hidden sizes: {hidden_sizes}")
        print(f"Dropout rate: {dropout_rate}")
        print(f"Learning rate: {learning_rate}")
        print(f"Batch size: {batch_size}")
        print(f"Max epochs: {epochs}")
        print(f"Device: {self.device}")
        print("=" * 60)

        # Create model
        model = create_gesture_model(
            input_size=input_size,
            hidden_sizes=hidden_sizes,
            num_classes=num_classes,
            dropout_rate=dropout_rate,
            use_lstm=use_lstm,
            bidirectional=bidirectional
        )
        model = model.to(self.device)

        # Print model summary
        print("\n" + "=" * 60)
        print("Model Summary")
        print("=" * 60)
        print(model)

        params = count_parameters(model)
        print(f"\nTotal parameters: {params['total']:,}")
        print(f"Trainable parameters: {params['trainable']:,}")

        # Loss and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=0.01)

        # Learning rate scheduler
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=lr_patience, verbose=True
        )

        # Training history
        model_name = f"{'bi' if bidirectional else ''}{'lstm' if use_lstm else 'gru'}_model"
        history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }

        # Early stopping
        best_val_loss = float('inf')
        best_val_acc = 0.0
        epochs_no_improve = 0
        best_model_path = os.path.join(self.model_save_dir, f'{model_name}_best.pth')

        print("\n" + "=" * 60)
        print("Starting Training")
        print("=" * 60)

        for epoch in range(epochs):
            # Training phase
            model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0

            for batch_X, batch_y in train_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)

                # Forward pass
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)

                # Backward pass
                loss.backward()
                optimizer.step()

                # Statistics
                train_loss += loss.item() * batch_X.size(0)
                _, predicted = torch.max(outputs.data, 1)
                train_total += batch_y.size(0)
                train_correct += (predicted == batch_y).sum().item()

            # Calculate training metrics
            train_loss = train_loss / len(train_dataset)
            train_acc = train_correct / train_total

            # Validation phase
            model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0

            with torch.no_grad():
                for batch_X, batch_y in test_loader:
                    batch_X = batch_X.to(self.device)
                    batch_y = batch_y.to(self.device)

                    outputs = model(batch_X)
                    loss = criterion(outputs, batch_y)

                    val_loss += loss.item() * batch_X.size(0)
                    _, predicted = torch.max(outputs.data, 1)
                    val_total += batch_y.size(0)
                    val_correct += (predicted == batch_y).sum().item()

            # Calculate validation metrics
            val_loss = val_loss / len(test_dataset)
            val_acc = val_correct / val_total

            # Update history
            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_acc)
            history['val_loss'].append(val_loss)
            history['val_acc'].append(val_acc)

            # Print progress
            print(f"Epoch [{epoch+1}/{epochs}] "
                  f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
                  f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

            # Learning rate scheduling
            scheduler.step(val_loss)

            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_val_loss = val_loss
                epochs_no_improve = 0
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_acc': val_acc,
                    'val_loss': val_loss,
                    'config': {
                        'input_size': input_size,
                        'hidden_sizes': hidden_sizes,
                        'num_classes': num_classes,
                        'dropout_rate': dropout_rate,
                        'use_lstm': use_lstm,
                        'bidirectional': bidirectional
                    }
                }, best_model_path)
                print(f"  → Best model saved! Val Acc: {val_acc:.4f}")
            else:
                epochs_no_improve += 1

            # Early stopping
            if epochs_no_improve >= patience:
                print(f"\nEarly stopping triggered after {epoch+1} epochs")
                break

        # Load best model
        checkpoint = torch.load(best_model_path)
        model.load_state_dict(checkpoint['model_state_dict'])

        # Evaluate on test set
        print("\n" + "=" * 60)
        print("Evaluation on Test Set")
        print("=" * 60)
        print(f"Best Val Loss: {checkpoint['val_loss']:.4f}")
        print(f"Best Val Accuracy: {checkpoint['val_acc']:.4f}")

        # Save final model
        final_model_path = os.path.join(self.model_save_dir, f'{model_name}_final.pth')
        torch.save({
            'model_state_dict': model.state_dict(),
            'config': checkpoint['config']
        }, final_model_path)
        print(f"\nFinal model saved to: {final_model_path}")

        # Save training history
        history_path = os.path.join(self.model_save_dir, f'{model_name}_history.json')
        with open(history_path, 'w') as f:
            json.dump(history, f)

        # Plot training history
        print("\nPlotting training history...")
        plot_path = os.path.join(self.model_save_dir, f'{model_name}_history.png')
        self.plot_history(history, plot_path)

        print("\n" + "=" * 60)
        print("Training Complete!")
        print("=" * 60)

        return model, history

    def plot_history(self, history, save_path):
        """Plot training history"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))

        # Accuracy plot
        axes[0].plot(history['train_acc'], label='Train Accuracy')
        axes[0].plot(history['val_acc'], label='Val Accuracy')
        axes[0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Loss plot
        axes[1].plot(history['train_loss'], label='Train Loss')
        axes[1].plot(history['val_loss'], label='Val Loss')
        axes[1].set_title('Model Loss', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training history saved to {save_path}")
        plt.close()


def main():
    """Main entry point"""
    # Configuration
    CONFIG = {
        'processed_data_dir': 'data/processed',
        'model_save_dir': 'data/models',
        'log_dir': 'logs',

        # Model architecture
        'use_lstm': False,  # Use GRU by default (faster)
        'bidirectional': False,
        'hidden_sizes': [128, 64],
        'dropout_rate': 0.2,

        # Training hyperparameters
        'learning_rate': 0.001,
        'batch_size': 32,
        'epochs': 100,
        'patience': 15,
        'lr_patience': 5
    }

    print("=" * 60)
    print("Gesture Recognition Model Training (PyTorch)")
    print("=" * 60)
    print("\nConfiguration:")
    for key, value in CONFIG.items():
        print(f"  {key}: {value}")
    print("=" * 60)

    # Initialize trainer
    trainer = GestureModelTrainer(
        processed_data_dir=CONFIG['processed_data_dir'],
        model_save_dir=CONFIG['model_save_dir'],
        log_dir=CONFIG['log_dir']
    )

    # Train model
    try:
        model, history = trainer.train(
            use_lstm=CONFIG['use_lstm'],
            bidirectional=CONFIG['bidirectional'],
            hidden_sizes=CONFIG['hidden_sizes'],
            dropout_rate=CONFIG['dropout_rate'],
            learning_rate=CONFIG['learning_rate'],
            batch_size=CONFIG['batch_size'],
            epochs=CONFIG['epochs'],
            patience=CONFIG['patience'],
            lr_patience=CONFIG['lr_patience']
        )

        print("\nTraining completed successfully!")

    except FileNotFoundError as e:
        print(f"\nError: {e}")
        print("\nPlease run the following steps first:")
        print("  1. python src/collect_data.py  (collect training data)")
        print("  2. python src/preprocess.py     (preprocess data)")
        print("  3. python src/train.py          (train model)")

    except Exception as e:
        print(f"\nError during training: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
