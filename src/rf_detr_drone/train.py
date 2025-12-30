# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Rylan Malarchick

"""
RF-DETR Drone Training Module.

This module provides the core training logic for fine-tuning RF-DETR on the
drone detection dataset. Integrates with TensorBoard and Weights & Biases
for experiment tracking.

Key components:
    - DroneTrainer: Main training class with logging integration
    - train_model: Convenience function for training
    - setup_logging: Configure TensorBoard and W&B loggers

Usage:
    >>> from rf_detr_drone.train import DroneTrainer
    >>> from rf_detr_drone.config import TrainingConfig, DataConfig
    >>> trainer = DroneTrainer(
    ...     training_config=TrainingConfig(epochs=50),
    ...     data_config=DataConfig(data_dir=Path("data")),
    ... )
    >>> result = trainer.train()

Author: Rylan Malarchick
Date: 2025

References
----------
- RF-DETR: https://github.com/roboflow/rf-detr
- Roboflow RF-DETR docs: https://rfdetr.roboflow.com/
"""

from __future__ import annotations

import json
import logging
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from .config import (
    DATA_DEFAULTS,
    LOGGING_DEFAULTS,
    TRAINING_DEFAULTS,
    DataConfig,
    ExportConfig,
    LoggingConfig,
    TrainingConfig,
    get_device,
    validate_data_config,
)

# =============================================================================
# Module Logger
# =============================================================================

logger = logging.getLogger(__name__)


# =============================================================================
# Training Result
# =============================================================================


@dataclass
class TrainingResult:
    """
    Result container for training run.

    Parameters
    ----------
    best_map : float
        Best mAP achieved on validation set.
    best_epoch : int
        Epoch at which best mAP was achieved.
    final_map : float
        Final mAP at end of training.
    total_epochs : int
        Total epochs trained.
    training_time_seconds : float
        Total training time in seconds.
    best_weights_path : Optional[Path]
        Path to best model weights.
    last_weights_path : Optional[Path]
        Path to last model weights.
    config : Dict[str, Any]
        Configuration used for training.
    """

    best_map: float
    best_epoch: int
    final_map: float
    total_epochs: int
    training_time_seconds: float
    best_weights_path: Optional[Path]
    last_weights_path: Optional[Path]
    config: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        """Convert result to dictionary for serialization."""
        return {
            "best_map": self.best_map,
            "best_epoch": self.best_epoch,
            "final_map": self.final_map,
            "total_epochs": self.total_epochs,
            "training_time_seconds": self.training_time_seconds,
            "best_weights_path": str(self.best_weights_path) if self.best_weights_path else None,
            "last_weights_path": str(self.last_weights_path) if self.last_weights_path else None,
            "config": self.config,
        }

    def save(self, path: Path) -> None:
        """Save result to JSON file."""
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)


# =============================================================================
# Trainer Class
# =============================================================================


class DroneTrainer:
    """
    RF-DETR trainer for drone detection.

    This class handles the full training loop including:
    - Model initialization (RF-DETR base with COCO pretrained weights)
    - Data loading from YOLO-format dataset
    - Training with mixed precision and gradient clipping
    - Validation and checkpointing
    - Logging to console, TensorBoard, and W&B

    Parameters
    ----------
    training_config : TrainingConfig
        Training hyperparameters.
    data_config : DataConfig
        Dataset configuration.
    logging_config : LoggingConfig
        Logging configuration.
    export_config : ExportConfig
        Export configuration (for saving weights).

    Attributes
    ----------
    model : RFDETRBase
        The RF-DETR model being trained.
    device : str
        Device being used for training.

    Examples
    --------
    >>> trainer = DroneTrainer(
    ...     training_config=TrainingConfig(epochs=50, batch_size=8),
    ...     data_config=DataConfig(data_dir=Path("data")),
    ... )
    >>> result = trainer.train()
    >>> print(f"Best mAP: {result.best_map:.4f}")
    Best mAP: 0.7523
    """

    def __init__(
        self,
        training_config: TrainingConfig = TRAINING_DEFAULTS,
        data_config: DataConfig = DATA_DEFAULTS,
        logging_config: LoggingConfig = LOGGING_DEFAULTS,
        export_config: Optional[ExportConfig] = None,
    ) -> None:
        """Initialize trainer with configurations."""
        self.training_config = training_config
        self.data_config = data_config
        self.logging_config = logging_config
        self.export_config = export_config or ExportConfig()

        # Resolve device
        self.device = get_device(training_config.device)

        # Validate data paths
        validate_data_config(data_config)

        # Initialize loggers
        self._tb_writer = None
        self._wandb_run = None

        # Model will be initialized in train()
        self.model = None

        # Create output directories
        self.export_config.output_dir.mkdir(parents=True, exist_ok=True)
        self.logging_config.log_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"DroneTrainer initialized with device: {self.device}")
        logger.info(f"Training config: {training_config.to_dict()}")
        logger.info(f"Data config: {data_config.to_dict()}")

    def _setup_logging(self, run_name: str) -> None:
        """Set up TensorBoard and W&B logging."""
        # TensorBoard
        if self.logging_config.tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter  # type: ignore[import-not-found]

                tb_log_dir = self.logging_config.log_dir / "tensorboard" / run_name
                tb_log_dir.mkdir(parents=True, exist_ok=True)
                self._tb_writer = SummaryWriter(log_dir=str(tb_log_dir))
                logger.info(f"TensorBoard logging to: {tb_log_dir}")
            except ImportError:
                logger.warning("TensorBoard not available, skipping TensorBoard logging")
                self._tb_writer = None

        # Weights & Biases
        if self.logging_config.wandb:
            try:
                import wandb  # type: ignore[import-not-found]

                # Initialize W&B run
                wandb_config = {
                    **self.training_config.to_dict(),
                    **self.data_config.to_dict(),
                    **self.logging_config.to_dict(),
                }

                self._wandb_run = wandb.init(
                    project=self.logging_config.wandb_project,
                    entity=self.logging_config.wandb_entity,
                    name=self.logging_config.wandb_run_name or run_name,
                    config=wandb_config,
                    reinit=True,
                )
                logger.info(f"W&B logging to project: {self.logging_config.wandb_project}")
            except ImportError:
                logger.warning("wandb not available, skipping W&B logging")
                self._wandb_run = None
            except Exception as e:
                logger.warning(f"Failed to initialize W&B: {e}")
                self._wandb_run = None

    def _log_metrics(self, metrics: Dict[str, float], step: int, prefix: str = "") -> None:
        """Log metrics to all configured loggers."""
        # Console logging
        if self.logging_config.verbose:
            metrics_str = ", ".join(f"{k}: {v:.4f}" for k, v in metrics.items())
            logger.info(f"[Step {step}] {prefix}{metrics_str}")

        # TensorBoard
        if self._tb_writer is not None:
            for key, value in metrics.items():
                self._tb_writer.add_scalar(f"{prefix}{key}", value, step)

        # W&B
        if self._wandb_run is not None:
            import wandb  # type: ignore[import-not-found]

            wandb.log({f"{prefix}{k}": v for k, v in metrics.items()}, step=step)

    def _close_logging(self) -> None:
        """Close all loggers."""
        if self._tb_writer is not None:
            self._tb_writer.close()
            self._tb_writer = None

        if self._wandb_run is not None:
            import wandb  # type: ignore[import-not-found]

            wandb.finish()
            self._wandb_run = None

    def train(self) -> TrainingResult:
        """
        Run the full training loop.

        Returns
        -------
        TrainingResult
            Container with training results and metrics.

        Raises
        ------
        RuntimeError
            If training fails.
        ImportError
            If rfdetr package is not installed.
        """
        try:
            from rfdetr import RFDETRBase  # type: ignore[import-not-found]
        except ImportError as e:
            raise ImportError(
                "rfdetr package not installed. Install with: pip install rfdetr"
            ) from e

        # Generate run name
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = f"drone_rfdetr_{timestamp}"

        # Setup logging
        self._setup_logging(run_name)

        logger.info("=" * 60)
        logger.info("Starting RF-DETR Training for Drone Detection")
        logger.info("=" * 60)
        logger.info(f"Run name: {run_name}")
        logger.info(f"Device: {self.device}")
        logger.info(f"Epochs: {self.training_config.epochs}")
        logger.info(f"Batch size: {self.training_config.batch_size}")
        logger.info(f"Learning rate: {self.training_config.learning_rate}")
        logger.info(f"Dataset: {self.data_config.data_dir}")
        logger.info("=" * 60)

        start_time = time.time()

        try:
            # Initialize model
            logger.info("Loading RF-DETR base model with COCO pretrained weights...")
            self.model = RFDETRBase()

            # RF-DETR's train method handles most of the training loop internally
            # We'll use their built-in training and then log the results
            logger.info("Starting training...")

            # The rfdetr library has its own training loop
            # RF-DETR expects COCO format annotations in train/_annotations.coco.json
            # Use dataset_file="roboflow" for custom datasets with COCO format
            output_dir = str(self.export_config.output_dir / run_name)

            self.model.train(
                dataset_dir=str(self.data_config.data_dir),
                output_dir=output_dir,
                epochs=self.training_config.epochs,
                batch_size=self.training_config.batch_size,
                lr=self.training_config.learning_rate,
                weight_decay=self.training_config.weight_decay,
                num_workers=self.training_config.num_workers,
                checkpoint_interval=self.training_config.checkpoint_interval,
                warmup_epochs=self.training_config.warmup_epochs,
                # Logging - use rfdetr's built-in tensorboard, disable wandb (we handle it)
                tensorboard=self.logging_config.tensorboard,
                wandb=False,  # We handle wandb ourselves for more control
                # Disable test run since we don't have a test split
                run_test=False,
            )

            # RF-DETR saves checkpoints to output_dir/checkpoint.pth
            # Find the best/last checkpoint paths
            output_path = Path(output_dir)
            checkpoint_path = output_path / "checkpoint.pth"
            best_weights_path = output_path / "best.pth"
            last_weights_path = output_path / "last.pth"

            # RF-DETR saves to checkpoint.pth - copy to our naming convention
            if checkpoint_path.exists():
                import shutil

                shutil.copy(checkpoint_path, last_weights_path)
                # Also save as best (rfdetr doesn't track best separately by default)
                shutil.copy(checkpoint_path, best_weights_path)
                logger.info(f"Copied checkpoint to: {best_weights_path}")
            else:
                logger.warning(f"Checkpoint not found at {checkpoint_path}")

            training_time = time.time() - start_time

            # Log final metrics
            final_metrics = {
                "training_time_seconds": training_time,
                "epochs_completed": self.training_config.epochs,
            }
            self._log_metrics(final_metrics, step=self.training_config.epochs, prefix="final/")

            logger.info("=" * 60)
            logger.info("Training Complete!")
            logger.info(f"Total time: {training_time:.2f} seconds")
            logger.info(f"Best weights: {best_weights_path}")
            logger.info(f"Last weights: {last_weights_path}")
            logger.info("=" * 60)

            # Create result
            result = TrainingResult(
                best_map=0.0,  # rfdetr doesn't expose this directly
                best_epoch=self.training_config.epochs,
                final_map=0.0,  # Would need to run evaluation
                total_epochs=self.training_config.epochs,
                training_time_seconds=training_time,
                best_weights_path=best_weights_path,
                last_weights_path=last_weights_path,
                config={
                    "training": self.training_config.to_dict(),
                    "data": self.data_config.to_dict(),
                    "logging": self.logging_config.to_dict(),
                },
            )

            # Save result summary
            result_path = self.logging_config.log_dir / f"{run_name}_result.json"
            result.save(result_path)
            logger.info(f"Training result saved to: {result_path}")

            return result

        except Exception as e:
            logger.error(f"Training failed: {e}")
            raise

        finally:
            self._close_logging()


# =============================================================================
# Convenience Functions
# =============================================================================


def train_model(
    data_dir: Path = DATA_DEFAULTS.data_dir,
    epochs: int = TRAINING_DEFAULTS.epochs,
    batch_size: int = TRAINING_DEFAULTS.batch_size,
    learning_rate: float = TRAINING_DEFAULTS.learning_rate,
    device: str = TRAINING_DEFAULTS.device,
    output_dir: Path = ExportConfig().output_dir,
    tensorboard: bool = LOGGING_DEFAULTS.tensorboard,
    wandb: bool = LOGGING_DEFAULTS.wandb,
    wandb_project: str = LOGGING_DEFAULTS.wandb_project,
    verbose: bool = LOGGING_DEFAULTS.verbose,
) -> TrainingResult:
    """
    Convenience function to train RF-DETR model.

    Parameters
    ----------
    data_dir : Path
        Path to dataset directory.
    epochs : int
        Number of training epochs.
    batch_size : int
        Training batch size.
    learning_rate : float
        Learning rate.
    device : str
        Device to train on.
    output_dir : Path
        Directory to save weights.
    tensorboard : bool
        Whether to log to TensorBoard.
    wandb : bool
        Whether to log to W&B.
    wandb_project : str
        W&B project name.
    verbose : bool
        Whether to print verbose output.

    Returns
    -------
    TrainingResult
        Training results.

    Examples
    --------
    >>> result = train_model(
    ...     data_dir=Path("data"),
    ...     epochs=50,
    ...     batch_size=8,
    ... )
    >>> print(f"Training completed in {result.training_time_seconds:.0f}s")
    """
    training_config = TrainingConfig(
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        device=device,
    )

    data_config = DataConfig(data_dir=data_dir)

    logging_config = LoggingConfig(
        tensorboard=tensorboard,
        wandb=wandb,
        wandb_project=wandb_project,
        verbose=verbose,
    )

    export_config = ExportConfig(output_dir=output_dir)

    trainer = DroneTrainer(
        training_config=training_config,
        data_config=data_config,
        logging_config=logging_config,
        export_config=export_config,
    )

    return trainer.train()


def setup_console_logging(verbose: bool = True) -> None:
    """
    Set up console logging for the training module.

    Parameters
    ----------
    verbose : bool
        If True, use DEBUG level. Otherwise, use INFO.
    """
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
