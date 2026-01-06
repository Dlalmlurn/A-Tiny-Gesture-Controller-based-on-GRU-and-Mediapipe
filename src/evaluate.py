"""
Model Evaluation Script (PyTorch)

This script evaluates the trained model and generates visualizations.

Usage:
    python evaluate.py
"""

import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model import GestureRecognitionModel
from utils.visualization import (
    plot_confusion_matrix,
    plot_class_distribution
)


class ModelEvaluator:
    """Model evaluation class"""

    def __init__(self,
                 model_path,
                 processed_data_dir='data/processed',
                 output_dir='evaluation_results'):
        """Initialize evaluator"""
        self.model_path = model_path
        self.processed_data_dir = processed_data_dir
        self.output_dir = output_dir

        os.makedirs(output_dir, exist_ok=True)

        # Gesture names
        self.gestures = ['Swipe_Left', 'Swipe_Right', 'Zoom_In', 'Zoom_Out', 'No_Gesture']

        # Load model
        print(f"Loading model from: {model_path}")
        checkpoint = torch.load(model_path, map_location='cpu')

        config = checkpoint['config']
        self.model = GestureRecognitionModel(
            input_size=config['input_size'],
            hidden_sizes=config['hidden_sizes'],
            num_classes=config['num_classes'],
            dropout_rate=config['dropout_rate'],
            use_lstm=config['use_lstm'],
            bidirectional=config['bidirectional']
        )
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        print("Model loaded successfully!")

        print("=" * 60)
        print("Model Evaluator Initialized (PyTorch)")
        print("=" * 60)

    def load_data(self):
        """Load test data"""
        print("\nLoading test data...")

        X_test = np.load(os.path.join(self.processed_data_dir, 'X_test.npy'))
        y_test = np.load(os.path.join(self.processed_data_dir, 'y_test.npy'))

        print(f"Test data shape: {X_test.shape}")
        print(f"Test labels shape: {y_test.shape}")

        return X_test, y_test

    def evaluate(self):
        """Comprehensive model evaluation"""
        # Load data
        X_test, y_test = self.load_data()

        # Make predictions
        print("\nMaking predictions on test set...")
        X_test_tensor = torch.FloatTensor(X_test)

        with torch.no_grad():
            logits = self.model(X_test_tensor)
            y_pred_proba = F.softmax(logits, dim=1).numpy()

        y_pred = np.argmax(y_pred_proba, axis=1)
        y_pred_confidence = np.max(y_pred_proba, axis=1)

        # Calculate metrics
        print("\n" + "=" * 60)
        print("Evaluation Metrics")
        print("=" * 60)

        accuracy = accuracy_score(y_test, y_pred)
        print(f"\nOverall Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

        # Classification report
        print("\nClassification Report:")
        print("-" * 60)
        print(classification_report(
            y_test,
            y_pred,
            target_names=self.gestures,
            digits=4
        ))

        avg_confidence = np.mean(y_pred_confidence)
        print(f"\nAverage Prediction Confidence: {avg_confidence:.4f} ({avg_confidence*100:.2f}%)")

        # Confusion Matrix
        print("\nGenerating visualizations...")
        cm_path = os.path.join(self.output_dir, 'confusion_matrix.png')
        plot_confusion_matrix(
            y_test,
            y_pred,
            self.gestures,
            normalize=False,
            save_path=cm_path
        )

        # Normalized confusion matrix
        cm_norm_path = os.path.join(self.output_dir, 'confusion_matrix_normalized.png')
        plot_confusion_matrix(
            y_test,
            y_pred,
            self.gestures,
            normalize=True,
            title='Normalized Confusion Matrix',
            save_path=cm_norm_path
        )

        # Class distribution
        dist_path = os.path.join(self.output_dir, 'class_distribution.png')
        plot_class_distribution(
            y_test,
            self.gestures,
            save_path=dist_path
        )

        # Save results
        results_file = os.path.join(self.output_dir, 'evaluation_results.txt')
        with open(results_file, 'w') as f:
            f.write("=" * 60 + "\n")
            f.write("Model Evaluation Results (PyTorch)\n")
            f.write("=" * 60 + "\n\n")

            f.write(f"Model: {self.model_path}\n")
            f.write(f"Test Samples: {len(y_test)}\n\n")

            f.write(f"Overall Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)\n")
            f.write(f"Average Confidence: {avg_confidence:.4f} ({avg_confidence*100:.2f}%)\n\n")

            f.write("Classification Report:\n")
            f.write("-" * 60 + "\n")
            f.write(classification_report(
                y_test,
                y_pred,
                target_names=self.gestures,
                digits=4
            ))

        print(f"\nResults saved to: {results_file}")

        print("\n" + "=" * 60)
        print("Evaluation Complete!")
        print("=" * 60)
        print("\nGenerated files:")
        print(f"  1. {cm_path}")
        print(f"  2. {cm_norm_path}")
        print(f"  3. {dist_path}")
        print(f"  4. {results_file}")
        print("=" * 60)


def main():
    """Main entry point"""
    MODEL_PATH = 'data/models/gru_model_best.pth'
    PROCESSED_DATA_DIR = 'data/processed'
    OUTPUT_DIR = 'evaluation_results'

    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model not found at {MODEL_PATH}")
        print("\nPlease train a model first:")
        print("  python src/train.py")
        return

    try:
        evaluator = ModelEvaluator(
            model_path=MODEL_PATH,
            processed_data_dir=PROCESSED_DATA_DIR,
            output_dir=OUTPUT_DIR
        )

        evaluator.evaluate()

    except FileNotFoundError as e:
        print(f"\nError: {e}")
        print("\nPlease ensure you have:")
        print("  1. Collected data (python src/collect_data.py)")
        print("  2. Preprocessed data (python src/preprocess.py)")
        print("  3. Trained model (python src/train.py)")

    except Exception as e:
        print(f"\nError during evaluation: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
