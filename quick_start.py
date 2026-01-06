"""
Quick Start Script

This script provides a simple interface to run all project components.

Usage:
    python quick_start.py [command]

Commands:
    collect     - Start data collection
    preprocess  - Preprocess collected data
    train       - Train the model
    evaluate    - Evaluate trained model
    inference   - Run real-time inference
    test_model  - Test model architecture
    all         - Run complete pipeline (not recommended)
"""

import os
import sys
import subprocess


def print_banner():
    """Print project banner"""
    print("=" * 60)
    print("    Gesture Recognition System - Quick Start")
    print("=" * 60)
    print()


def run_command(script_name, description):
    """
    Run a Python script

    Args:
        script_name: Name of the script to run
        description: Description of what the script does
    """
    print(f"\n{'=' * 60}")
    print(f"{description}")
    print(f"{'=' * 60}\n")

    script_path = os.path.join('src', script_name)

    if not os.path.exists(script_path):
        print(f"Error: Script not found at {script_path}")
        return False

    try:
        result = subprocess.run(
            [sys.executable, script_path],
            check=True
        )
        return result.returncode == 0
    except subprocess.CalledProcessError as e:
        print(f"\nError running {script_name}: {e}")
        return False
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
        return False


def collect_data():
    """Run data collection"""
    return run_command('collect_data.py', 'Data Collection')


def preprocess_data():
    """Run data preprocessing"""
    return run_command('preprocess.py', 'Data Preprocessing')


def train_model():
    """Run model training"""
    return run_command('train.py', 'Model Training')


def evaluate_model():
    """Run model evaluation"""
    return run_command('evaluate.py', 'Model Evaluation')


def run_inference():
    """Run real-time inference"""
    return run_command('realtime_inference.py', 'Real-time Inference')


def test_model_architecture():
    """Test model architecture"""
    return run_command('model.py', 'Model Architecture Test')


def run_all():
    """Run complete pipeline"""
    print("\n" + "=" * 60)
    print("WARNING: Running complete pipeline")
    print("=" * 60)
    print("\nThis will run all steps in sequence:")
    print("  1. Data Collection")
    print("  2. Data Preprocessing")
    print("  3. Model Training")
    print("  4. Model Evaluation")
    print("\nThis may take a long time. Are you sure? (y/n)")

    response = input("> ").strip().lower()
    if response != 'y':
        print("Cancelled.")
        return

    steps = [
        ('collect_data.py', 'Data Collection'),
        ('preprocess.py', 'Data Preprocessing'),
        ('train.py', 'Model Training'),
        ('evaluate.py', 'Model Evaluation'),
    ]

    for script, description in steps:
        if not run_command(script, description):
            print(f"\nPipeline stopped at: {description}")
            return

    print("\n" + "=" * 60)
    print("Complete pipeline finished successfully!")
    print("=" * 60)


def show_usage():
    """Show usage information"""
    print_banner()
    print("Usage: python quick_start.py [command]\n")
    print("Commands:")
    print("  collect     - Start data collection")
    print("  preprocess  - Preprocess collected data")
    print("  train       - Train the model")
    print("  evaluate    - Evaluate trained model")
    print("  inference   - Run real-time inference")
    print("  test_model  - Test model architecture")
    print("  all         - Run complete pipeline (not recommended)")
    print("\nRecommended workflow:")
    print("  1. python quick_start.py collect")
    print("  2. python quick_start.py preprocess")
    print("  3. python quick_start.py train")
    print("  4. python quick_start.py evaluate")
    print("  5. python quick_start.py inference")
    print()


def main():
    """Main entry point"""
    if len(sys.argv) < 2:
        show_usage()
        return

    command = sys.argv[1].lower()

    print_banner()

    commands = {
        'collect': collect_data,
        'preprocess': preprocess_data,
        'train': train_model,
        'evaluate': evaluate_model,
        'inference': run_inference,
        'test_model': test_model_architecture,
        'all': run_all,
    }

    if command in commands:
        commands[command]()
    else:
        print(f"Unknown command: {command}\n")
        show_usage()


if __name__ == "__main__":
    main()
