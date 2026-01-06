"""
Data Preprocessing Script

This script loads raw gesture sequences and prepares them for training.

Key Steps:
1. Load all sequences from raw data directory
2. Apply normalization (already done during collection, but verify)
3. Create train/test split
4. Save processed data to .npy files

Output:
    - X_train.npy: Training sequences (n_samples, 30, 63)
    - y_train.npy: Training labels (n_samples,)
    - X_test.npy: Test sequences (n_samples, 30, 63)
    - y_test.npy: Test labels (n_samples,)
"""

import os
import sys
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle
import glob
from tqdm import tqdm

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class GestureDataPreprocessor:
    """
    Preprocessor for gesture sequence data

    Handles:
    - Loading raw sequences
    - Validation and filtering
    - Train/test split
    - Data augmentation (optional)
    """

    def __init__(self, raw_data_dir='data/raw', processed_data_dir='data/processed'):
        """
        Initialize preprocessor

        Args:
            raw_data_dir: Directory containing raw sequences
            processed_data_dir: Directory to save processed data
        """
        self.raw_data_dir = raw_data_dir
        self.processed_data_dir = processed_data_dir
        self.gestures = ['Swipe_Left', 'Swipe_Right', 'Zoom_In', 'Zoom_Out', 'No_Gesture']

        # Create processed data directory
        os.makedirs(processed_data_dir, exist_ok=True)

        print("=" * 60)
        print("Gesture Data Preprocessor Initialized")
        print("=" * 60)
        print(f"Raw Data Directory: {raw_data_dir}")
        print(f"Processed Data Directory: {processed_data_dir}")
        print(f"Gestures: {self.gestures}")
        print("=" * 60)

    def load_sequences(self):
        """
        Load all sequences from raw data directory

        Returns:
            X: Numpy array of shape (n_samples, seq_len, n_features)
            y: Numpy array of shape (n_samples,)
        """
        sequences = []
        labels = []

        print("\nLoading sequences...")

        for gesture_idx, gesture_name in enumerate(self.gestures):
            gesture_dir = os.path.join(self.raw_data_dir, gesture_name)

            if not os.path.exists(gesture_dir):
                print(f"Warning: Directory {gesture_dir} does not exist. Skipping.")
                continue

            # Get all .npy files
            sequence_files = glob.glob(os.path.join(gesture_dir, '*.npy'))

            print(f"\n{gesture_name}:")
            print(f"  Found {len(sequence_files)} sequences")

            for filepath in tqdm(sequence_files, desc=f"  Loading"):
                try:
                    # Load sequence
                    sequence = np.load(filepath)

                    # Validate shape
                    if len(sequence.shape) != 2:
                        print(f"  Warning: Invalid shape {sequence.shape} in {filepath}. Skipping.")
                        continue

                    # Expected shape: (30, 63)
                    seq_len, n_features = sequence.shape

                    if n_features != 63:
                        print(f"  Warning: Expected 63 features, got {n_features} in {filepath}. Skipping.")
                        continue

                    # Add to dataset
                    sequences.append(sequence)
                    labels.append(gesture_idx)

                except Exception as e:
                    print(f"  Error loading {filepath}: {e}")
                    continue

        # Convert to numpy arrays
        X = np.array(sequences)
        y = np.array(labels)

        print("\n" + "=" * 60)
        print("Data Loading Complete")
        print("=" * 60)
        print(f"Total sequences: {len(X)}")
        print(f"Sequence shape: {X.shape}")
        print(f"Labels shape: {y.shape}")

        # Print class distribution
        print("\nClass distribution:")
        for gesture_idx, gesture_name in enumerate(self.gestures):
            count = np.sum(y == gesture_idx)
            percentage = (count / len(y)) * 100 if len(y) > 0 else 0
            print(f"  {gesture_name}: {count} ({percentage:.1f}%)")

        print("=" * 60)

        return X, y

    def augment_sequences(self, X, y, noise_factor=0.01, rotation_angle=5):
        """
        Apply data augmentation to sequences (optional)

        Techniques:
        1. Add Gaussian noise
        2. Small rotations
        3. Time warping (speed variation)

        Args:
            X: Sequences of shape (n_samples, seq_len, n_features)
            y: Labels of shape (n_samples,)
            noise_factor: Standard deviation of Gaussian noise
            rotation_angle: Maximum rotation angle in degrees

        Returns:
            Augmented X and y
        """
        print("\nApplying data augmentation...")

        X_aug = []
        y_aug = []

        for i in tqdm(range(len(X)), desc="Augmenting"):
            seq = X[i]
            label = y[i]

            # Original sequence
            X_aug.append(seq)
            y_aug.append(label)

            # Augmentation 1: Add Gaussian noise
            noisy_seq = seq + np.random.normal(0, noise_factor, seq.shape)
            X_aug.append(noisy_seq)
            y_aug.append(label)

            # Augmentation 2: Horizontal Mirror (flip x-coordinates)
            # For swipes: Swipe_Left ↔ Swipe_Right
            # For zooms: Zoom_In ↔ Zoom_Out (镜像会反转旋转方向)
            mirrored_seq = seq.copy()
            mirrored_seq[:, 0::3] *= -1  # Flip x-coordinates

            # Determine mirrored label
            if label == 0:  # Swipe_Left -> Swipe_Right
                mirrored_label = 1
            elif label == 1:  # Swipe_Right -> Swipe_Left
                mirrored_label = 0
            elif label == 2:  # Zoom_In (顺时针) -> Zoom_Out (逆时针)
                mirrored_label = 3
            elif label == 3:  # Zoom_Out (逆时针) -> Zoom_In (顺时针)
                mirrored_label = 2
            else:  # No_Gesture stays No_Gesture
                mirrored_label = label

            X_aug.append(mirrored_seq)
            y_aug.append(mirrored_label)

        X_aug = np.array(X_aug)
        y_aug = np.array(y_aug)

        print(f"Augmentation complete: {len(X)} -> {len(X_aug)} sequences")

        return X_aug, y_aug

    def split_data(self, X, y, test_size=0.2, random_state=42):
        """
        Split data into train and test sets

        Args:
            X: Sequences
            y: Labels
            test_size: Proportion of test data
            random_state: Random seed

        Returns:
            X_train, X_test, y_train, y_test
        """
        print(f"\nSplitting data (test_size={test_size})...")

        # Shuffle first
        X, y = shuffle(X, y, random_state=random_state)

        # Split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        print(f"Train set: {len(X_train)} sequences")
        print(f"Test set: {len(X_test)} sequences")

        # Print class distribution in splits
        print("\nTrain set distribution:")
        for gesture_idx, gesture_name in enumerate(self.gestures):
            count = np.sum(y_train == gesture_idx)
            percentage = (count / len(y_train)) * 100
            print(f"  {gesture_name}: {count} ({percentage:.1f}%)")

        print("\nTest set distribution:")
        for gesture_idx, gesture_name in enumerate(self.gestures):
            count = np.sum(y_test == gesture_idx)
            percentage = (count / len(y_test)) * 100
            print(f"  {gesture_name}: {count} ({percentage:.1f}%)")

        return X_train, X_test, y_train, y_test

    def save_processed_data(self, X_train, X_test, y_train, y_test):
        """
        Save processed data to disk

        Args:
            X_train: Training sequences
            X_test: Test sequences
            y_train: Training labels
            y_test: Test labels
        """
        print("\nSaving processed data...")

        # Save paths
        paths = {
            'X_train': os.path.join(self.processed_data_dir, 'X_train.npy'),
            'X_test': os.path.join(self.processed_data_dir, 'X_test.npy'),
            'y_train': os.path.join(self.processed_data_dir, 'y_train.npy'),
            'y_test': os.path.join(self.processed_data_dir, 'y_test.npy'),
        }

        # Save
        np.save(paths['X_train'], X_train)
        np.save(paths['X_test'], X_test)
        np.save(paths['y_train'], y_train)
        np.save(paths['y_test'], y_test)

        print("\nFiles saved:")
        for name, path in paths.items():
            size_mb = os.path.getsize(path) / (1024 * 1024)
            print(f"  {name}: {path} ({size_mb:.2f} MB)")

    def process(self, apply_augmentation=False):
        """
        Complete preprocessing pipeline

        Args:
            apply_augmentation: Whether to apply data augmentation
        """
        # Load sequences
        X, y = self.load_sequences()

        if len(X) == 0:
            print("\nError: No sequences loaded. Please collect data first.")
            return

        # Apply augmentation (optional)
        if apply_augmentation:
            X, y = self.augment_sequences(X, y)

        # Split data
        X_train, X_test, y_train, y_test = self.split_data(X, y)

        # Save processed data
        self.save_processed_data(X_train, X_test, y_train, y_test)

        print("\n" + "=" * 60)
        print("Preprocessing Complete!")
        print("=" * 60)
        print("Summary:")
        print(f"  Total sequences: {len(X)}")
        print(f"  Training sequences: {len(X_train)}")
        print(f"  Test sequences: {len(X_test)}")
        print(f"  Sequence shape: {X_train.shape[1:]}")
        print(f"  Number of classes: {len(self.gestures)}")
        print("=" * 60)


def main():
    """Main entry point"""
    # Configuration
    RAW_DATA_DIR = 'data/raw'
    PROCESSED_DATA_DIR = 'data/processed'
    APPLY_AUGMENTATION = True  # 启用数据增强(镜像翻转解决左右手问题)

    # Initialize preprocessor
    preprocessor = GestureDataPreprocessor(
        raw_data_dir=RAW_DATA_DIR,
        processed_data_dir=PROCESSED_DATA_DIR
    )

    # Run preprocessing
    try:
        preprocessor.process(apply_augmentation=APPLY_AUGMENTATION)
    except Exception as e:
        print(f"\nError during preprocessing: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
