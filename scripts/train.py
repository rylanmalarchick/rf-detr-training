#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Rylan Malarchick

"""
Training script for RF-DETR drone detection model.

This is a standalone script that can be run directly without installing
the package. For installed usage, use: python -m rf_detr_drone train

Usage:
    python scripts/train.py --data-dir data --epochs 50 --batch-size 8
    python scripts/train.py --help

Examples:
    # Quick test run
    python scripts/train.py --epochs 5 --batch-size 4

    # Full training with W&B logging
    python scripts/train.py --epochs 50 --batch-size 8 --wandb-project airhound

    # Training without W&B (TensorBoard only)
    python scripts/train.py --epochs 50 --no-wandb

Author: Rylan Malarchick
Date: 2025
"""

import sys
from pathlib import Path

# Add src to path for development usage
src_path = Path(__file__).parent.parent / "src"
if src_path.exists():
    sys.path.insert(0, str(src_path))

from rf_detr_drone.cli import train_cli

if __name__ == "__main__":
    sys.exit(train_cli())
