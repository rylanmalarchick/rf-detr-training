# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Rylan Malarchick

"""
RF-DETR Drone Detection Training Package.

This package provides tools for fine-tuning RF-DETR (Real-time Fast DEtection
TRansformer) on drone detection datasets for the AIRHOUND UAV perception pipeline.

Key components:
    - DroneTrainer: Main training class with logging integration
    - ModelExporter: Export to ONNX and TensorRT formats
    - TrainingConfig: Frozen dataclass for training hyperparameters
    - DataConfig: Frozen dataclass for dataset configuration
    - ExportConfig: Frozen dataclass for export settings

Usage:
    >>> from rf_detr_drone import DroneTrainer, TrainingConfig, DataConfig
    >>> from pathlib import Path
    >>> trainer = DroneTrainer(
    ...     training_config=TrainingConfig(epochs=50, batch_size=8),
    ...     data_config=DataConfig(data_dir=Path("data")),
    ... )
    >>> result = trainer.train()
    >>> print(f"Best mAP: {result.best_map:.4f}")

CLI Usage:
    $ python -m rf_detr_drone train --data-dir data --epochs 50
    $ python -m rf_detr_drone export weights/best.pt --format onnx

Author: Rylan Malarchick
Date: 2025

See Also:
    - SPIE-Conference-Roadmap.md: Project roadmap and milestones
    - coding_standards.md: Coding standards for this project
"""

from .config import (
    DATA_DEFAULTS,
    EXPORT_DEFAULTS,
    LOGGING_DEFAULTS,
    TRAINING_DEFAULTS,
    DataConfig,
    ExportConfig,
    LoggingConfig,
    TrainingConfig,
    get_device,
    validate_data_config,
)
from .export import ExportResult, ModelExporter, export_to_onnx, export_to_tensorrt
from .train import DroneTrainer, TrainingResult, setup_console_logging, train_model

__all__ = [
    # Main classes
    "DroneTrainer",
    "ModelExporter",
    # Result containers
    "TrainingResult",
    "ExportResult",
    # Configurations
    "TrainingConfig",
    "DataConfig",
    "ExportConfig",
    "LoggingConfig",
    # Default instances
    "TRAINING_DEFAULTS",
    "DATA_DEFAULTS",
    "EXPORT_DEFAULTS",
    "LOGGING_DEFAULTS",
    # Convenience functions
    "train_model",
    "export_to_onnx",
    "export_to_tensorrt",
    "setup_console_logging",
    "validate_data_config",
    "get_device",
]

__version__ = "1.0.0"
