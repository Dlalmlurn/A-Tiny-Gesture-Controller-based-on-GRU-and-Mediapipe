"""
Data Collection Script for Gesture Recognition

This script captures hand gesture sequences using webcam and MediaPipe.

Key Features:
- Real-time hand tracking
- Sequence-based recording (fixed length)
- Automatic normalization
- Multiple gesture support
- Progress tracking

Usage:
    python collect_data.py

Controls:
    's' - Start recording current gesture
    'q' - Quit
    '0-4' - Select gesture class (0=Swipe_Left, 1=Swipe_Right, 2=Zoom_In, 3=Zoom_Out, 4=No_Gesture)
"""

import os
import sys
import cv2
import numpy as np
from collections import deque
import time

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.mediapipe_utils import MediaPipeHandler


class GestureDataCollector:
    """
    Data collector for gesture sequences

    Attributes:
        sequence_length: Number of frames per sequence
        gestures: List of gesture names
        save_dir: Directory to save collected data
    """

    def __init__(self, sequence_length=30, save_dir='data/raw'):
        """
        Initialize data collector

        Args:
            sequence_length: Number of frames per sequence (default: 30 frames ≈ 1 second)
            save_dir: Directory to save data
        """
        self.sequence_length = sequence_length
        self.gestures = ['Swipe_Left', 'Swipe_Right', 'Zoom_In', 'Zoom_Out', 'No_Gesture']
        self.save_dir = save_dir

        # Create directories for each gesture
        for gesture in self.gestures:
            os.makedirs(os.path.join(save_dir, gesture), exist_ok=True)

        # Initialize MediaPipe handler
        self.mp_handler = MediaPipeHandler()

        # Recording state
        self.is_recording = False
        self.current_gesture = 0  # Index in self.gestures
        self.sequence_buffer = deque(maxlen=sequence_length)
        self.sequence_count = {gesture: self._count_existing_sequences(gesture)
                              for gesture in self.gestures}

        print("=" * 60)
        print("Gesture Data Collector Initialized")
        print("=" * 60)
        print(f"Sequence Length: {sequence_length} frames")
        print(f"Gestures: {self.gestures}")
        print(f"Save Directory: {save_dir}")
        print("\nExisting sequences:")
        for gesture, count in self.sequence_count.items():
            print(f"  {gesture}: {count} sequences")
        print("=" * 60)

    def _count_existing_sequences(self, gesture):
        """Count existing sequence files for a gesture"""
        gesture_dir = os.path.join(self.save_dir, gesture)
        if not os.path.exists(gesture_dir):
            return 0
        return len([f for f in os.listdir(gesture_dir) if f.endswith('.npy')])

    def collect(self):
        """
        Main collection loop

        Controls:
            's' - Start/Stop recording
            '0-4' - Select gesture class
            'q' - Quit
        """
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        print("\n" + "=" * 60)
        print("CONTROLS:")
        print("  's' - Start/Stop recording")
        print("  '0' - Swipe_Left")
        print("  '1' - Swipe_Right")
        print("  '2' - Zoom_In (顺时针画圈)")
        print("  '3' - Zoom_Out (逆时针画圈)")
        print("  '4' - No_Gesture")
        print("  'q' - Quit")
        print("=" * 60 + "\n")

        frame_count = 0
        fps_start_time = time.time()
        fps = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame")
                break

            # Flip frame for mirror effect
            frame = cv2.flip(frame, 1)

            # Process frame
            landmarks, annotated_frame = self.mp_handler.process_frame(frame)

            # Calculate FPS
            frame_count += 1
            if frame_count >= 10:
                fps = frame_count / (time.time() - fps_start_time)
                frame_count = 0
                fps_start_time = time.time()

            # Normalize and collect landmarks
            if landmarks is not None:
                normalized = self.mp_handler.normalize_landmarks(landmarks)
                flattened = self.mp_handler.flatten_landmarks(normalized)

                if self.is_recording:
                    self.sequence_buffer.append(flattened)

            # Create info overlay
            self._draw_info_overlay(annotated_frame, landmarks is not None, fps)

            # Display
            cv2.imshow('Gesture Data Collection', annotated_frame)

            # Handle key presses
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                print("\nQuitting...")
                break
            elif key == ord('s'):
                self._toggle_recording()
            elif key in [ord('0'), ord('1'), ord('2'), ord('3'), ord('4')]:
                self.current_gesture = int(chr(key))
                print(f"\nSelected gesture: {self.gestures[self.current_gesture]}")

            # Auto-save when sequence is complete
            if self.is_recording and len(self.sequence_buffer) == self.sequence_length:
                self._save_sequence()

        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        self.mp_handler.close()

        # Print final statistics
        print("\n" + "=" * 60)
        print("Data Collection Complete!")
        print("=" * 60)
        print("Collected sequences:")
        for gesture, count in self.sequence_count.items():
            print(f"  {gesture}: {count} sequences")
        print("=" * 60)

    def _toggle_recording(self):
        """Toggle recording state"""
        self.is_recording = not self.is_recording

        if self.is_recording:
            self.sequence_buffer.clear()
            print(f"\n[RECORDING] {self.gestures[self.current_gesture]} "
                  f"(Sequence {self.sequence_count[self.gestures[self.current_gesture]] + 1})")
        else:
            print("[STOPPED] Recording stopped manually")
            self.sequence_buffer.clear()

    def _save_sequence(self):
        """Save current sequence to disk"""
        gesture_name = self.gestures[self.current_gesture]
        sequence_array = np.array(list(self.sequence_buffer))

        # Generate filename
        sequence_num = self.sequence_count[gesture_name]
        filename = f"{gesture_name}_{sequence_num:04d}.npy"
        filepath = os.path.join(self.save_dir, gesture_name, filename)

        # Save
        np.save(filepath, sequence_array)

        # Update count
        self.sequence_count[gesture_name] += 1

        print(f"[SAVED] {filepath} - Shape: {sequence_array.shape}")

        # Stop recording after saving
        self.is_recording = False
        self.sequence_buffer.clear()

    def _draw_info_overlay(self, frame, hand_detected, fps):
        """
        Draw information overlay on frame

        Args:
            frame: Frame to draw on
            hand_detected: Whether hand is detected
            fps: Current FPS
        """
        h, w = frame.shape[:2]

        # Background panel
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (500, 280), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        # Title
        cv2.putText(frame, "Gesture Data Collector",
                   (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                   (255, 255, 255), 2)

        # Current gesture
        cv2.putText(frame, f"Current Gesture: {self.gestures[self.current_gesture]}",
                   (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                   (0, 255, 0), 2)

        # Recording status
        status_color = (0, 0, 255) if self.is_recording else (200, 200, 200)
        status_text = "RECORDING" if self.is_recording else "IDLE"
        cv2.putText(frame, f"Status: {status_text}",
                   (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                   status_color, 2)

        # Buffer status
        buffer_text = f"Buffer: {len(self.sequence_buffer)}/{self.sequence_length}"
        cv2.putText(frame, buffer_text,
                   (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                   (255, 255, 0), 2)

        # Hand detection status
        hand_text = "Hand: DETECTED" if hand_detected else "Hand: NOT DETECTED"
        hand_color = (0, 255, 0) if hand_detected else (0, 0, 255)
        cv2.putText(frame, hand_text,
                   (20, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                   hand_color, 2)

        # FPS
        cv2.putText(frame, f"FPS: {fps:.1f}",
                   (20, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                   (255, 255, 255), 2)

        # Sequence counts
        y_offset = 230
        for i, (gesture, count) in enumerate(self.sequence_count.items()):
            color = (0, 255, 0) if i == self.current_gesture else (200, 200, 200)
            cv2.putText(frame, f"{i}:{gesture[:10]}: {count}",
                       (20, y_offset + i*25), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                       color, 1)

        # Recording indicator (pulsing red circle)
        if self.is_recording:
            pulse = int(abs(np.sin(time.time() * 5)) * 20) + 10
            cv2.circle(frame, (w - 50, 50), pulse, (0, 0, 255), -1)
            cv2.putText(frame, "REC", (w - 80, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)


def main():
    """Main entry point"""
    # Configuration
    SEQUENCE_LENGTH = 30  # 30 frames ≈ 1 second at 30 FPS
    SAVE_DIR = 'data/raw'

    # Initialize collector
    collector = GestureDataCollector(
        sequence_length=SEQUENCE_LENGTH,
        save_dir=SAVE_DIR
    )

    # Start collection
    try:
        collector.collect()
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
