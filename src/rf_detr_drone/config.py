# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Rylan Malarchick

"""
RF-DETR Drone Training Configuration.

This module provides frozen dataclass configurations for RF-DETR training.
All hyperparameters are centralized here for reproducibility and easy tuning.

Key components:
    - TrainingConfig: Training hyperparameters (epochs, batch_size, lr, etc.)
    - DataConfig: Dataset paths and augmentation settings
    - ExportConfig: ONNX/TensorRT export settings
    - LoggingConfig: TensorBoard, W&B, console logging settings

Usage:
    >>> from rf_detr_drone.config import TrainingConfig, TRAINING_DEFAULTS
    >>> config = TrainingConfig(epochs=100, batch_size=16)
    >>> print(config.to_dict())

Author: Rylan Malarchick
Date: 2025
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

# =============================================================================
# Constants
# =============================================================================

DEFAULT_DATA_DIR = Path("data")
DEFAULT_WEIGHTS_DIR = Path("weights")
DEFAULT_RUNS_DIR = Path("runs")

DETERMINISTIC_SEED = 42

# RTX 4070 has 12GB VRAM - these are conservative defaults
DEFAULT_BATCH_SIZE = 8
DEFAULT_EPOCHS = 50
DEFAULT_LEARNING_RATE = 1e-4

# Jetson Orin 16GB targets
JETSON_TARGET_FPS = 15
JETSON_MAX_BATCH_SIZE = 4


# =============================================================================
# Training Configuration
# =============================================================================


@dataclass(frozen=True)
class TrainingConfig:
    """
    Frozen training hyperparameters for RF-DETR fine-tuning.

    These parameters control the training loop. Frozen to prevent accidental
    modification during training runs.

    Parameters
    ----------
    epochs : int
        Number of training epochs. Default: 50.
    batch_size : int
        Batch size for training. RTX 4070 can handle 8-16. Default: 8.
    learning_rate : float
        Initial learning rate for optimizer. Default: 1e-4.
    weight_decay : float
        L2 regularization weight decay. Default: 1e-4.
    gradient_clip : float
        Maximum gradient norm for clipping. Default: 0.1.
    warmup_epochs : int
        Number of warmup epochs for learning rate scheduler. Default: 5.
    seed : int
        Random seed for reproducibility. Default: 42.
    device : str
        Device to train on ('cuda', 'cpu', 'auto'). Default: 'auto'.
    num_workers : int
        Number of data loader workers. Default: 4.
    pin_memory : bool
        Whether to pin memory for faster GPU transfer. Default: True.
    amp : bool
        Whether to use automatic mixed precision (FP16). Default: True.
    save_best : bool
        Whether to save best model by validation mAP. Default: True.
    save_last : bool
        Whether to save last model checkpoint. Default: True.
    eval_interval : int
        Evaluate on validation set every N epochs. Default: 5.
    checkpoint_interval : int
        Save checkpoint every N epochs. Default: 10.

    Examples
    --------
    >>> config = TrainingConfig(epochs=100, batch_size=16)
    >>> print(f"Training for {config.epochs} epochs")
    Training for 100 epochs
    """

    epochs: int = DEFAULT_EPOCHS
    batch_size: int = DEFAULT_BATCH_SIZE
    learning_rate: float = DEFAULT_LEARNING_RATE
    weight_decay: float = 1e-4
    gradient_clip: float = 0.1
    warmup_epochs: int = 5
    seed: int = DETERMINISTIC_SEED
    device: str = "auto"
    num_workers: int = 4
    pin_memory: bool = True
    amp: bool = True
    save_best: bool = True
    save_last: bool = True
    eval_interval: int = 5
    checkpoint_interval: int = 10

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary for serialization."""
        return {
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "gradient_clip": self.gradient_clip,
            "warmup_epochs": self.warmup_epochs,
            "seed": self.seed,
            "device": self.device,
            "num_workers": self.num_workers,
            "pin_memory": self.pin_memory,
            "amp": self.amp,
            "save_best": self.save_best,
            "save_last": self.save_last,
            "eval_interval": self.eval_interval,
            "checkpoint_interval": self.checkpoint_interval,
        }


# =============================================================================
# Data Configuration
# =============================================================================


@dataclass(frozen=True)
class DataConfig:
    """
    Frozen dataset configuration for RF-DETR training.

    Parameters
    ----------
    data_dir : Path
        Root directory containing train/valid/test splits. Default: 'data'.
    image_size : int
        Input image size (square). RF-DETR base uses 560. Default: 560.
    num_classes : int
        Number of object classes. Default: 1 (drone only).
    class_names : tuple
        Tuple of class names. Default: ('drone',).
    train_augment : bool
        Whether to apply training augmentations. Default: True.
    mosaic : bool
        Whether to use mosaic augmentation. Default: True.
    mixup : bool
        Whether to use mixup augmentation. Default: True.

    Examples
    --------
    >>> config = DataConfig(data_dir=Path("my_data"))
    >>> print(config.class_names)
    ('drone',)
    """

    data_dir: Path = DEFAULT_DATA_DIR
    image_size: int = 560
    num_classes: int = 1
    class_names: tuple = ("drone",)
    train_augment: bool = True
    mosaic: bool = True
    mixup: bool = True

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary for serialization."""
        return {
            "data_dir": str(self.data_dir),
            "image_size": self.image_size,
            "num_classes": self.num_classes,
            "class_names": list(self.class_names),
            "train_augment": self.train_augment,
            "mosaic": self.mosaic,
            "mixup": self.mixup,
        }

    @property
    def train_images_dir(self) -> Path:
        """Path to training images directory."""
        return self.data_dir / "train" / "images"

    @property
    def train_labels_dir(self) -> Path:
        """Path to training labels directory."""
        return self.data_dir / "train" / "labels"

    @property
    def valid_images_dir(self) -> Path:
        """Path to validation images directory."""
        return self.data_dir / "valid" / "images"

    @property
    def valid_labels_dir(self) -> Path:
        """Path to validation labels directory."""
        return self.data_dir / "valid" / "labels"

    @property
    def data_yaml_path(self) -> Path:
        """Path to data.yaml file."""
        return self.data_dir / "data.yaml"


# =============================================================================
# Export Configuration
# =============================================================================


@dataclass(frozen=True)
class ExportConfig:
    """
    Frozen export configuration for ONNX/TensorRT conversion.

    Parameters
    ----------
    output_dir : Path
        Directory to save exported models. Default: 'weights'.
    onnx_opset : int
        ONNX opset version. Default: 17.
    onnx_simplify : bool
        Whether to simplify ONNX graph. Default: True.
    fp16 : bool
        Whether to export in FP16 precision. Default: True.
    dynamic_batch : bool
        Whether to allow dynamic batch size. Default: False.
    input_size : int
        Input image size for export. Default: 560.
    batch_size : int
        Fixed batch size for export. Default: 1.
    tensorrt : bool
        Whether to convert to TensorRT engine. Default: False.
    tensorrt_workspace : int
        TensorRT workspace size in GB. Default: 4.

    Examples
    --------
    >>> config = ExportConfig(fp16=True, tensorrt=True)
    >>> print(f"Exporting with FP16: {config.fp16}")
    Exporting with FP16: True
    """

    output_dir: Path = DEFAULT_WEIGHTS_DIR
    onnx_opset: int = 17
    onnx_simplify: bool = True
    fp16: bool = True
    dynamic_batch: bool = False
    input_size: int = 560
    batch_size: int = 1
    tensorrt: bool = False
    tensorrt_workspace: int = 4

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary for serialization."""
        return {
            "output_dir": str(self.output_dir),
            "onnx_opset": self.onnx_opset,
            "onnx_simplify": self.onnx_simplify,
            "fp16": self.fp16,
            "dynamic_batch": self.dynamic_batch,
            "input_size": self.input_size,
            "batch_size": self.batch_size,
            "tensorrt": self.tensorrt,
            "tensorrt_workspace": self.tensorrt_workspace,
        }


# =============================================================================
# Logging Configuration
# =============================================================================


@dataclass(frozen=True)
class LoggingConfig:
    """
    Frozen logging configuration for training monitoring.

    Parameters
    ----------
    log_dir : Path
        Directory for logs and TensorBoard. Default: 'runs'.
    tensorboard : bool
        Whether to log to TensorBoard. Default: True.
    wandb : bool
        Whether to log to Weights & Biases. Default: True.
    wandb_project : str
        W&B project name. Default: 'rf-detr-drone'.
    wandb_entity : Optional[str]
        W&B entity (username/team). Default: None (uses default).
    console_log_interval : int
        Log to console every N batches. Default: 50.
    verbose : bool
        Whether to print verbose output. Default: True.

    Examples
    --------
    >>> config = LoggingConfig(wandb=True, wandb_project="airhound")
    >>> print(f"Logging to project: {config.wandb_project}")
    Logging to project: airhound
    """

    log_dir: Path = DEFAULT_RUNS_DIR
    tensorboard: bool = True
    wandb: bool = True
    wandb_project: str = "rf-detr-drone"
    wandb_entity: Optional[str] = None
    wandb_run_name: Optional[str] = None
    console_log_interval: int = 50
    verbose: bool = True

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary for serialization."""
        return {
            "log_dir": str(self.log_dir),
            "tensorboard": self.tensorboard,
            "wandb": self.wandb,
            "wandb_project": self.wandb_project,
            "wandb_entity": self.wandb_entity,
            "wandb_run_name": self.wandb_run_name,
            "console_log_interval": self.console_log_interval,
            "verbose": self.verbose,
        }


# =============================================================================
# Default Configuration Instances
# =============================================================================

TRAINING_DEFAULTS = TrainingConfig()
DATA_DEFAULTS = DataConfig()
EXPORT_DEFAULTS = ExportConfig()
LOGGING_DEFAULTS = LoggingConfig()


# =============================================================================
# Configuration Utilities
# =============================================================================


def validate_data_config(config: DataConfig) -> None:
    """
    Validate data configuration paths exist.

    Parameters
    ----------
    config : DataConfig
        Data configuration to validate.

    Raises
    ------
    FileNotFoundError
        If data directory or required subdirectories don't exist.
    ValueError
        If data.yaml is missing or malformed.
    """
    if not config.data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {config.data_dir}")

    if not config.train_images_dir.exists():
        raise FileNotFoundError(f"Training images not found: {config.train_images_dir}")

    if not config.train_labels_dir.exists():
        raise FileNotFoundError(f"Training labels not found: {config.train_labels_dir}")

    if not config.valid_images_dir.exists():
        raise FileNotFoundError(f"Validation images not found: {config.valid_images_dir}")

    if not config.valid_labels_dir.exists():
        raise FileNotFoundError(f"Validation labels not found: {config.valid_labels_dir}")

    if not config.data_yaml_path.exists():
        raise FileNotFoundError(f"data.yaml not found: {config.data_yaml_path}")


def get_device(device: str) -> str:
    """
    Resolve device string to actual device.

    Parameters
    ----------
    device : str
        Device specification ('cuda', 'cpu', 'auto').

    Returns
    -------
    str
        Resolved device string.
    """
    if device == "auto":
        try:
            import torch  # type: ignore[import-not-found]

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"
    return device
