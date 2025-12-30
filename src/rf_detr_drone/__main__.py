# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Rylan Malarchick

"""
Package entrypoint for running RF-DETR training as a module.

Usage:
    python -m rf_detr_drone train --data-dir data --epochs 50
    python -m rf_detr_drone export weights/best.pt --format onnx
"""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
