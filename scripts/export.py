#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Rylan Malarchick

"""
Export script for RF-DETR drone detection model.

This is a standalone script that can be run directly without installing
the package. For installed usage, use: python -m rf_detr_drone export

Usage:
    python scripts/export.py weights/best.pt --format onnx
    python scripts/export.py weights/best.pt --format tensorrt --fp16
    python scripts/export.py --help

Examples:
    # Export to ONNX
    python scripts/export.py weights/drone_rfdetr_best.pt --format onnx

    # Export to ONNX with FP32 precision
    python scripts/export.py weights/drone_rfdetr_best.pt --fp32

    # Export to TensorRT (run on Jetson)
    python scripts/export.py weights/drone_rfdetr_best.pt --format tensorrt

Author: Rylan Malarchick
Date: 2025
"""

import sys
from pathlib import Path

# Add src to path for development usage
src_path = Path(__file__).parent.parent / "src"
if src_path.exists():
    sys.path.insert(0, str(src_path))

from rf_detr_drone.cli import export_cli

if __name__ == "__main__":
    sys.exit(export_cli())
