"""
MediaPipe utilities for hand landmark detection and processing
"""

import cv2
import numpy as np
import mediapipe as mp


class MediaPipeHandler:
    """
    Wrapper class for MediaPipe hand detection

    Handles:
    - Hand landmark detection
    - Coordinate extraction
    - Relative coordinate normalization
    - Scale-invariant transformation
    """

    def __init__(self,
                 max_num_hands=1,
                 min_detection_confidence=0.7,
                 min_tracking_confidence=0.5):
        """
        Initialize MediaPipe Hands

        Args:
            max_num_hands: Maximum number of hands to detect
            min_detection_confidence: Minimum confidence for detection
            min_tracking_confidence: Minimum confidence for tracking
        """
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )

        # 21 landmarks per hand, 3 coordinates (x, y, z) each
        self.num_landmarks = 21
        self.num_coords = 3

    def process_frame(self, frame):
        """
        Process a single frame and extract hand landmarks

        Args:
            frame: BGR image from cv2

        Returns:
            landmarks: Numpy array of shape (21, 3) or None if no hand detected
            annotated_frame: Frame with hand landmarks drawn
        """
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Process the frame
        results = self.hands.process(rgb_frame)

        # Create annotated frame
        annotated_frame = frame.copy()

        landmarks = None
        if results.multi_hand_landmarks:
            # Get first hand (assuming single hand tracking)
            hand_landmarks = results.multi_hand_landmarks[0]

            # Draw landmarks on frame
            self.mp_drawing.draw_landmarks(
                annotated_frame,
                hand_landmarks,
                self.mp_hands.HAND_CONNECTIONS,
                self.mp_drawing_styles.get_default_hand_landmarks_style(),
                self.mp_drawing_styles.get_default_hand_connections_style()
            )

            # Extract landmarks as numpy array
            landmarks = self._extract_landmarks(hand_landmarks)

        return landmarks, annotated_frame

    def _extract_landmarks(self, hand_landmarks):
        """
        Extract landmarks from MediaPipe hand object

        Args:
            hand_landmarks: MediaPipe hand landmarks object

        Returns:
            Numpy array of shape (21, 3)
        """
        landmarks = []
        for landmark in hand_landmarks.landmark:
            landmarks.append([landmark.x, landmark.y, landmark.z])
        return np.array(landmarks)

    @staticmethod
    def normalize_landmarks(landmarks):
        """
        Normalize landmarks to be relative to wrist and scale-invariant

        核心预处理步骤：
        1. 转换为相对于手腕(Point 0)的坐标
        2. 除以手掌最大跨度，实现尺度不变性

        Args:
            landmarks: Numpy array of shape (21, 3)

        Returns:
            Normalized landmarks of shape (21, 3)
        """
        if landmarks is None or len(landmarks) == 0:
            return None

        # Step 1: 转换为相对坐标 (相对于手腕 Point 0)
        wrist = landmarks[0].copy()
        relative_landmarks = landmarks - wrist

        # Step 2: 计算手掌跨度 (用于尺度归一化)
        # 使用多个关键点之间的最大距离作为参考
        distances = []
        key_points = [0, 5, 9, 13, 17]  # 手腕和四个指根
        for i in range(len(key_points)):
            for j in range(i+1, len(key_points)):
                dist = np.linalg.norm(
                    landmarks[key_points[i]] - landmarks[key_points[j]]
                )
                distances.append(dist)

        max_distance = max(distances) if distances else 1.0

        # 避免除以零
        if max_distance < 1e-6:
            max_distance = 1.0

        # Step 3: 尺度归一化
        normalized_landmarks = relative_landmarks / max_distance

        return normalized_landmarks

    @staticmethod
    def flatten_landmarks(landmarks):
        """
        Flatten landmarks from (21, 3) to (63,)

        Args:
            landmarks: Numpy array of shape (21, 3)

        Returns:
            Flattened array of shape (63,)
        """
        if landmarks is None:
            return np.zeros(63)
        return landmarks.flatten()

    def close(self):
        """Release MediaPipe resources"""
        self.hands.close()

    def __enter__(self):
        """Context manager support"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager support"""
        self.close()


def visualize_landmarks_3d(landmarks, title="Hand Landmarks"):
    """
    Visualize hand landmarks in 3D space (optional utility)

    Args:
        landmarks: Numpy array of shape (21, 3)
        title: Plot title
    """
    try:
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D

        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')

        # Plot points
        ax.scatter(landmarks[:, 0], landmarks[:, 1], landmarks[:, 2],
                  c='red', marker='o', s=50)

        # Label key points
        key_points = {
            0: 'Wrist',
            4: 'Thumb',
            8: 'Index',
            12: 'Middle',
            16: 'Ring',
            20: 'Pinky'
        }

        for idx, label in key_points.items():
            ax.text(landmarks[idx, 0], landmarks[idx, 1], landmarks[idx, 2],
                   label, fontsize=9)

        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title(title)

        plt.show()

    except ImportError:
        print("Matplotlib required for 3D visualization")


if __name__ == "__main__":
    # Test MediaPipe handler
    print("Testing MediaPipe Handler...")

    cap = cv2.VideoCapture(0)

    with MediaPipeHandler() as mp_handler:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Process frame
            landmarks, annotated_frame = mp_handler.process_frame(frame)

            if landmarks is not None:
                # Normalize landmarks
                normalized = mp_handler.normalize_landmarks(landmarks)
                flattened = mp_handler.flatten_landmarks(normalized)

                print(f"Detected landmarks shape: {landmarks.shape}")
                print(f"Normalized shape: {normalized.shape}")
                print(f"Flattened shape: {flattened.shape}")

            # Display
            cv2.imshow('MediaPipe Test', annotated_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
