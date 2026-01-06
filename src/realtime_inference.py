"""
Real-time Gesture Recognition and Inference (PyTorch)

This script performs real-time gesture recognition using webcam and trained model.

Usage:
    python realtime_inference.py

Controls:
    's' - Start capturing gesture (30 frames)
    'q' - Quit
    'r' - Reset statistics
"""

import os
import sys
import cv2
import numpy as np
import time

import torch
import torch.nn.functional as F

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.mediapipe_utils import MediaPipeHandler
from src.model import GestureRecognitionModel


class GestureRecognizer:
    """On-demand gesture recognition system (press 's' to recognize)"""

    def __init__(self,
                 model_path,
                 sequence_length=30,
                 confidence_threshold=0.8):
        """
        Initialize gesture recognizer

        Args:
            model_path: Path to trained model (.pth file)
            sequence_length: Number of frames to capture per gesture
            confidence_threshold: Minimum confidence for valid prediction
        """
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

        # Configuration
        self.sequence_length = sequence_length
        self.confidence_threshold = confidence_threshold

        # Gesture classes
        self.gestures = ['Swipe_Left', 'Swipe_Right', 'Zoom_In', 'Zoom_Out', 'No_Gesture']

        # Capture state
        self.is_capturing = False
        self.sequence_buffer = []
        self.frames_captured = 0

        # Recognition results
        self.current_gesture = None
        self.current_confidence = 0.0
        self.last_probabilities = None

        # Statistics
        self.gesture_counts = {gesture: 0 for gesture in self.gestures}
        self.total_predictions = 0

        # MediaPipe handler
        self.mp_handler = MediaPipeHandler()

        print("=" * 60)
        print("Gesture Recognizer Initialized (PyTorch)")
        print("=" * 60)
        print(f"Model: {model_path}")
        print(f"Sequence Length: {sequence_length} frames")
        print(f"Confidence Threshold: {confidence_threshold}")
        print(f"Gestures: {self.gestures}")
        print("\nMode: ON-DEMAND (Press 's' to capture)")
        print("=" * 60)

    def predict(self, sequence):
        """
        Predict gesture from sequence

        Args:
            sequence: Numpy array of shape (seq_len, n_features)

        Returns:
            gesture_name, confidence, all_probabilities
        """
        # Convert to tensor and add batch dimension
        sequence_tensor = torch.FloatTensor(sequence).unsqueeze(0)  # (1, seq_len, n_features)

        # Predict
        with torch.no_grad():
            logits = self.model(sequence_tensor)
            probabilities = F.softmax(logits, dim=1)[0].numpy()

        # Get prediction
        predicted_class = np.argmax(probabilities)
        confidence = probabilities[predicted_class]
        gesture_name = self.gestures[predicted_class]

        return gesture_name, confidence, probabilities

    def start_capture(self):
        """Start capturing a gesture sequence"""
        if not self.is_capturing:
            self.is_capturing = True
            self.sequence_buffer = []
            self.frames_captured = 0
            print("\n[CAPTURE STARTED] Perform gesture now...")

    def process_frame(self, frame):
        """Process a single frame"""
        # Extract landmarks
        landmarks, annotated_frame = self.mp_handler.process_frame(frame)

        # If we're capturing and hand is detected, add to buffer
        if self.is_capturing and landmarks is not None:
            normalized = self.mp_handler.normalize_landmarks(landmarks)
            flattened = self.mp_handler.flatten_landmarks(normalized)
            self.sequence_buffer.append(flattened)
            self.frames_captured += 1

            # If we've captured enough frames, predict
            if self.frames_captured >= self.sequence_length:
                self._perform_recognition()

        return annotated_frame

    def _perform_recognition(self):
        """Perform gesture recognition on captured sequence"""
        self.is_capturing = False

        if len(self.sequence_buffer) < self.sequence_length:
            print(f"\n[FAILED] Only captured {len(self.sequence_buffer)}/{self.sequence_length} frames (hand not visible)")
            return

        # Convert buffer to numpy array
        sequence = np.array(self.sequence_buffer[:self.sequence_length])

        # Predict
        gesture, confidence, probabilities = self.predict(sequence)

        # Update state
        self.current_gesture = gesture
        self.current_confidence = confidence
        self.last_probabilities = probabilities
        self.total_predictions += 1

        # Print result
        print(f"\n[RESULT] Gesture: {gesture} | Confidence: {confidence:.2%}")

        if confidence >= self.confidence_threshold:
            if gesture != 'No_Gesture':
                self.gesture_counts[gesture] += 1
                print(f"[ACTION] {gesture} recognized!")
            else:
                print("[INFO] No gesture detected")
        else:
            print(f"[WARNING] Low confidence (< {self.confidence_threshold:.0%}), action not triggered")

    def reset_statistics(self):
        """Reset gesture statistics"""
        self.gesture_counts = {gesture: 0 for gesture in self.gestures}
        self.total_predictions = 0
        print("\n[RESET] Statistics reset")

    def draw_info_overlay(self, frame, fps):
        """Draw information overlay on frame"""
        h, w = frame.shape[:2]

        # Background panel
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (650, 450), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        # Title
        cv2.putText(frame, "Gesture Recognition (On-Demand Mode)",
                   (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                   (255, 255, 255), 2)

        # Mode instruction
        if self.is_capturing:
            status_text = f"CAPTURING... {self.frames_captured}/{self.sequence_length}"
            status_color = (0, 255, 255)  # Yellow
        else:
            status_text = "IDLE - Press 's' to start"
            status_color = (200, 200, 200)  # Gray

        cv2.putText(frame, status_text,
                   (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                   status_color, 2)

        # Last prediction result
        if self.current_gesture:
            gesture_text = f"Last: {self.current_gesture}"
            conf_text = f"Confidence: {self.current_confidence:.1%}"

            color = (0, 255, 0) if self.current_confidence >= self.confidence_threshold else (0, 165, 255)

            cv2.putText(frame, gesture_text,
                       (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                       color, 2)
            cv2.putText(frame, conf_text,
                       (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                       color, 2)

        # FPS
        cv2.putText(frame, f"FPS: {fps:.1f}",
                   (20, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                   (255, 255, 255), 2)

        # Probability bars
        if self.last_probabilities is not None:
            cv2.putText(frame, "Probabilities:",
                       (20, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                       (255, 255, 255), 2)

            y_offset = 260
            bar_width = 350
            bar_height = 20

            for i, (gesture, prob) in enumerate(zip(self.gestures, self.last_probabilities)):
                # Draw bar background
                cv2.rectangle(frame,
                            (20, y_offset + i*35),
                            (20 + bar_width, y_offset + i*35 + bar_height),
                            (50, 50, 50), -1)

                # Draw probability bar
                prob_width = int(bar_width * prob)
                color = (0, 255, 0) if prob >= self.confidence_threshold else (0, 165, 255)
                cv2.rectangle(frame,
                            (20, y_offset + i*35),
                            (20 + prob_width, y_offset + i*35 + bar_height),
                            color, -1)

                # Draw text
                text = f"{gesture}: {prob:.1%}"
                cv2.putText(frame, text,
                           (380, y_offset + i*35 + 15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                           (255, 255, 255), 1)

        # Statistics
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, h-150), (400, h-10), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        cv2.putText(frame, "Statistics:",
                   (20, h-120), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                   (255, 255, 255), 2)

        y_offset = h - 90
        for gesture, count in self.gesture_counts.items():
            if gesture != 'No_Gesture':
                text = f"{gesture}: {count}"
                cv2.putText(frame, text,
                           (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                           (200, 200, 200), 1)
                y_offset += 25

        # Controls hint
        overlay = frame.copy()
        cv2.rectangle(overlay, (w-300, h-80), (w-10, h-10), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        cv2.putText(frame, "Controls:",
                   (w-280, h-50), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                   (255, 255, 255), 1)
        cv2.putText(frame, "'s': Capture | 'r': Reset | 'q': Quit",
                   (w-280, h-25), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                   (200, 200, 200), 1)

    def run(self):
        """Run on-demand gesture recognition"""
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        print("\n" + "=" * 60)
        print("CONTROLS:")
        print("  's' - Start capturing gesture (30 frames)")
        print("  'r' - Reset statistics")
        print("  'q' - Quit")
        print("=" * 60 + "\n")

        frame_count = 0
        fps_start_time = time.time()
        fps = 0

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame = cv2.flip(frame, 1)

                # Process frame
                annotated_frame = self.process_frame(frame)

                # Calculate FPS
                frame_count += 1
                if frame_count >= 10:
                    fps = frame_count / (time.time() - fps_start_time)
                    frame_count = 0
                    fps_start_time = time.time()

                # Draw overlay
                self.draw_info_overlay(annotated_frame, fps)

                # Display
                cv2.imshow('Gesture Recognition (On-Demand Mode)', annotated_frame)

                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    self.start_capture()
                elif key == ord('r'):
                    self.reset_statistics()

        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.mp_handler.close()

            # Print final statistics
            print("\n" + "=" * 60)
            print("Session Statistics")
            print("=" * 60)
            print(f"Total recognitions: {self.total_predictions}")
            print("Gesture counts:")
            for gesture, count in self.gesture_counts.items():
                if gesture != 'No_Gesture':
                    print(f"  {gesture}: {count}")
            print("=" * 60)


def main():
    """Main entry point"""
    MODEL_PATH = 'data/models/gru_model_best.pth'
    SEQUENCE_LENGTH = 30
    CONFIDENCE_THRESHOLD = 0.8

    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model not found at {MODEL_PATH}")
        print("\nPlease train a model first:")
        print("  python src/train.py")
        return

    try:
        recognizer = GestureRecognizer(
            model_path=MODEL_PATH,
            sequence_length=SEQUENCE_LENGTH,
            confidence_threshold=CONFIDENCE_THRESHOLD
        )
        recognizer.run()

    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
