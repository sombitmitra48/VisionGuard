
"""
VisionGuard - Day 5 Training Configuration
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Training settings
IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 15

LEARNING_RATE = 0.0001
WEIGHT_DECAY = 0.0001

EARLY_STOPPING_PATIENCE = 4

# Class names and labels
CLASS_NAMES = {
    0: "Normal",
    1: "Defective"
}

# Output directories
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
LOG_DIR = PROJECT_ROOT / "logs"
PLOT_DIR = PROJECT_ROOT / "outputs" / "plots"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"

for directory in [
    CHECKPOINT_DIR,
    LOG_DIR,
    PLOT_DIR,
    REPORT_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)