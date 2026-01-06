"""
Visualization utilities for model evaluation
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix
import itertools


def plot_confusion_matrix(y_true, y_pred, classes,
                         normalize=False,
                         title='Confusion Matrix',
                         cmap=plt.cm.Blues,
                         save_path=None):
    """
    Plot confusion matrix

    Args:
        y_true: True labels
        y_pred: Predicted labels
        classes: List of class names
        normalize: Whether to normalize values
        title: Plot title
        cmap: Color map
        save_path: Path to save figure (optional)
    """
    # Compute confusion matrix
    cm = confusion_matrix(y_true, y_pred)

    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        print("Normalized confusion matrix")
    else:
        print('Confusion matrix, without normalization')

    print(cm)

    # Plot
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, interpolation='nearest', cmap=cmap)
    ax.figure.colorbar(im, ax=ax)

    # Set ticks
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=classes,
           yticklabels=classes,
           title=title,
           ylabel='True label',
           xlabel='Predicted label')

    # Rotate the tick labels
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right",
             rotation_mode="anchor")

    # Loop over data dimensions and create text annotations
    fmt = '.2f' if normalize else 'd'
    thresh = cm.max() / 2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        ax.text(j, i, format(cm[i, j], fmt),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black")

    fig.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")

    plt.show()

    return cm


def plot_training_history(history, save_path=None):
    """
    Plot training history (accuracy and loss curves)

    Args:
        history: Keras training history object
        save_path: Path to save figure (optional)
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # Accuracy plot
    axes[0].plot(history.history['accuracy'], label='Train Accuracy')
    axes[0].plot(history.history['val_accuracy'], label='Val Accuracy')
    axes[0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Loss plot
    axes[1].plot(history.history['loss'], label='Train Loss')
    axes[1].plot(history.history['val_loss'], label='Val Loss')
    axes[1].set_title('Model Loss', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training history saved to {save_path}")

    plt.show()


def plot_tsne(features, labels, classes, title='t-SNE Visualization',
              save_path=None):
    """
    Plot t-SNE visualization of features

    Args:
        features: Feature vectors of shape (n_samples, n_features)
        labels: Labels of shape (n_samples,)
        classes: List of class names
        title: Plot title
        save_path: Path to save figure (optional)
    """
    print("Computing t-SNE embedding (this may take a while)...")

    # Apply t-SNE
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    features_2d = tsne.fit_transform(features)

    # Plot
    fig, ax = plt.subplots(figsize=(12, 10))

    # Create color map
    colors = plt.cm.tab10(np.linspace(0, 1, len(classes)))

    # Plot each class
    for i, class_name in enumerate(classes):
        mask = labels == i
        ax.scatter(features_2d[mask, 0],
                  features_2d[mask, 1],
                  c=[colors[i]],
                  label=class_name,
                  alpha=0.7,
                  s=50,
                  edgecolors='black',
                  linewidth=0.5)

    ax.set_title(title, fontsize=16, fontweight='bold')
    ax.set_xlabel('t-SNE Dimension 1', fontsize=12)
    ax.set_ylabel('t-SNE Dimension 2', fontsize=12)
    ax.legend(fontsize=10, loc='best')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"t-SNE plot saved to {save_path}")

    plt.show()


def plot_sequence_samples(sequences, labels, classes, n_samples=4,
                         save_path=None):
    """
    Plot sample sequences for each class

    Args:
        sequences: Sequences of shape (n_samples, seq_len, n_features)
        labels: Labels of shape (n_samples,)
        classes: List of class names
        n_samples: Number of samples to plot per class
        save_path: Path to save figure (optional)
    """
    n_classes = len(classes)
    fig, axes = plt.subplots(n_classes, n_samples,
                            figsize=(n_samples*4, n_classes*3))

    if n_classes == 1:
        axes = axes.reshape(1, -1)
    if n_samples == 1:
        axes = axes.reshape(-1, 1)

    for i, class_name in enumerate(classes):
        # Get samples for this class
        class_mask = labels == i
        class_sequences = sequences[class_mask]

        # Plot n_samples
        for j in range(min(n_samples, len(class_sequences))):
            seq = class_sequences[j]  # Shape: (seq_len, n_features)

            # Plot first 3 features (x, y, z of first landmark)
            axes[i, j].plot(seq[:, 0], label='x', alpha=0.7)
            axes[i, j].plot(seq[:, 1], label='y', alpha=0.7)
            axes[i, j].plot(seq[:, 2], label='z', alpha=0.7)

            axes[i, j].set_title(f'{class_name} - Sample {j+1}')
            axes[i, j].set_xlabel('Frame')
            axes[i, j].set_ylabel('Coordinate Value')
            axes[i, j].legend()
            axes[i, j].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Sequence samples saved to {save_path}")

    plt.show()


def plot_class_distribution(labels, classes, save_path=None):
    """
    Plot class distribution bar chart

    Args:
        labels: Array of labels
        classes: List of class names
        save_path: Path to save figure (optional)
    """
    unique, counts = np.unique(labels, return_counts=True)

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(range(len(unique)), counts, color=plt.cm.tab10.colors)
    ax.set_xticks(range(len(unique)))
    ax.set_xticklabels([classes[i] for i in unique])
    ax.set_xlabel('Class', fontsize=12)
    ax.set_ylabel('Number of Samples', fontsize=12)
    ax.set_title('Class Distribution', fontsize=14, fontweight='bold')

    # Add value labels on bars
    for i, (bar, count) in enumerate(zip(bars, counts)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{count}',
                ha='center', va='bottom', fontsize=10)

    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Class distribution saved to {save_path}")

    plt.show()


def plot_prediction_confidence(confidences, true_labels, pred_labels, classes,
                               save_path=None):
    """
    Plot prediction confidence distribution

    Args:
        confidences: Confidence scores of shape (n_samples,)
        true_labels: True labels
        pred_labels: Predicted labels
        classes: List of class names
        save_path: Path to save figure (optional)
    """
    correct = true_labels == pred_labels
    incorrect = ~correct

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # Histogram of confidences
    axes[0].hist(confidences[correct], bins=20, alpha=0.7,
                label='Correct', color='green', edgecolor='black')
    axes[0].hist(confidences[incorrect], bins=20, alpha=0.7,
                label='Incorrect', color='red', edgecolor='black')
    axes[0].set_xlabel('Confidence Score', fontsize=12)
    axes[0].set_ylabel('Frequency', fontsize=12)
    axes[0].set_title('Confidence Distribution', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Box plot by class
    class_confidences = [confidences[pred_labels == i] for i in range(len(classes))]
    axes[1].boxplot(class_confidences, labels=classes)
    axes[1].set_xlabel('Predicted Class', fontsize=12)
    axes[1].set_ylabel('Confidence Score', fontsize=12)
    axes[1].set_title('Confidence by Class', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confidence plot saved to {save_path}")

    plt.show()


if __name__ == "__main__":
    # Test visualization functions
    print("Testing visualization utilities...")

    # Generate dummy data
    n_samples = 100
    n_classes = 4
    classes = ['Swipe_Left', 'Swipe_Right', 'Zoom', 'No_Gesture']

    y_true = np.random.randint(0, n_classes, n_samples)
    y_pred = np.random.randint(0, n_classes, n_samples)
    features = np.random.randn(n_samples, 128)

    # Test confusion matrix
    plot_confusion_matrix(y_true, y_pred, classes)

    # Test t-SNE
    plot_tsne(features, y_true, classes)

    # Test class distribution
    plot_class_distribution(y_true, classes)
