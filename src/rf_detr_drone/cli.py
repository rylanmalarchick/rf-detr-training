# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Rylan Malarchick

"""
RF-DETR Command Line Interface.

This module provides CLI entrypoints for training and exporting RF-DETR models
for drone detection. Integrates with argparse for command-line argument parsing.

Usage:
    # Training
    $ python -m rf_detr_drone.cli train --data-dir data --epochs 50 --batch-size 8

    # Export
    $ python -m rf_detr_drone.cli export --weights weights/best.pt --format onnx

Author: Rylan Malarchick
Date: 2025
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import (
    DATA_DEFAULTS,
    EXPORT_DEFAULTS,
    LOGGING_DEFAULTS,
    TRAINING_DEFAULTS,
    DataConfig,
    ExportConfig,
    LoggingConfig,
    TrainingConfig,
)
from .export import ModelExporter
from .train import DroneTrainer, setup_console_logging


def create_train_parser() -> argparse.ArgumentParser:
    """Create argument parser for training command."""
    parser = argparse.ArgumentParser(
        description="Train RF-DETR model for drone detection",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Data arguments
    data_group = parser.add_argument_group("Data")
    data_group.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_DEFAULTS.data_dir,
        help="Path to dataset directory containing train/valid splits",
    )
    data_group.add_argument(
        "--image-size",
        type=int,
        default=DATA_DEFAULTS.image_size,
        help="Input image size (square)",
    )

    # Training arguments
    train_group = parser.add_argument_group("Training")
    train_group.add_argument(
        "--epochs",
        type=int,
        default=TRAINING_DEFAULTS.epochs,
        help="Number of training epochs",
    )
    train_group.add_argument(
        "--batch-size",
        type=int,
        default=TRAINING_DEFAULTS.batch_size,
        help="Training batch size",
    )
    train_group.add_argument(
        "--lr",
        "--learning-rate",
        type=float,
        default=TRAINING_DEFAULTS.learning_rate,
        dest="learning_rate",
        help="Learning rate",
    )
    train_group.add_argument(
        "--weight-decay",
        type=float,
        default=TRAINING_DEFAULTS.weight_decay,
        help="Weight decay for optimizer",
    )
    train_group.add_argument(
        "--gradient-clip",
        type=float,
        default=TRAINING_DEFAULTS.gradient_clip,
        help="Gradient clipping max norm",
    )
    train_group.add_argument(
        "--warmup-epochs",
        type=int,
        default=TRAINING_DEFAULTS.warmup_epochs,
        help="Number of warmup epochs",
    )
    train_group.add_argument(
        "--seed",
        type=int,
        default=TRAINING_DEFAULTS.seed,
        help="Random seed for reproducibility",
    )
    train_group.add_argument(
        "--device",
        type=str,
        default=TRAINING_DEFAULTS.device,
        choices=["auto", "cuda", "cpu"],
        help="Device to train on",
    )
    train_group.add_argument(
        "--workers",
        type=int,
        default=TRAINING_DEFAULTS.num_workers,
        help="Number of data loader workers",
    )
    train_group.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable automatic mixed precision (FP16)",
    )

    # Output arguments
    output_group = parser.add_argument_group("Output")
    output_group.add_argument(
        "--output-dir",
        type=Path,
        default=EXPORT_DEFAULTS.output_dir,
        help="Directory to save model weights",
    )
    output_group.add_argument(
        "--log-dir",
        type=Path,
        default=LOGGING_DEFAULTS.log_dir,
        help="Directory for training logs",
    )
    output_group.add_argument(
        "--eval-interval",
        type=int,
        default=TRAINING_DEFAULTS.eval_interval,
        help="Evaluate every N epochs",
    )
    output_group.add_argument(
        "--checkpoint-interval",
        type=int,
        default=TRAINING_DEFAULTS.checkpoint_interval,
        help="Save checkpoint every N epochs",
    )

    # Logging arguments
    log_group = parser.add_argument_group("Logging")
    log_group.add_argument(
        "--no-tensorboard",
        action="store_true",
        help="Disable TensorBoard logging",
    )
    log_group.add_argument(
        "--no-wandb",
        action="store_true",
        help="Disable Weights & Biases logging",
    )
    log_group.add_argument(
        "--wandb-project",
        type=str,
        default=LOGGING_DEFAULTS.wandb_project,
        help="Weights & Biases project name",
    )
    log_group.add_argument(
        "--wandb-entity",
        type=str,
        default=LOGGING_DEFAULTS.wandb_entity,
        help="Weights & Biases entity (username/team)",
    )
    log_group.add_argument(
        "--wandb-run-name",
        type=str,
        default=None,
        help="Weights & Biases run name",
    )
    log_group.add_argument(
        "--quiet",
        action="store_true",
        help="Reduce console output",
    )

    return parser


def create_export_parser() -> argparse.ArgumentParser:
    """Create argument parser for export command."""
    parser = argparse.ArgumentParser(
        description="Export RF-DETR model to ONNX/TensorRT",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Required arguments
    parser.add_argument(
        "weights",
        type=Path,
        help="Path to trained model weights (.pt file)",
    )

    # Export arguments
    export_group = parser.add_argument_group("Export")
    export_group.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Output path for exported model",
    )
    export_group.add_argument(
        "--format",
        "-f",
        type=str,
        default="onnx",
        choices=["onnx", "tensorrt", "both"],
        help="Export format",
    )
    export_group.add_argument(
        "--input-size",
        type=int,
        default=EXPORT_DEFAULTS.input_size,
        help="Input image size",
    )
    export_group.add_argument(
        "--batch-size",
        type=int,
        default=EXPORT_DEFAULTS.batch_size,
        help="Batch size for export",
    )
    export_group.add_argument(
        "--opset",
        type=int,
        default=EXPORT_DEFAULTS.onnx_opset,
        help="ONNX opset version",
    )
    export_group.add_argument(
        "--no-simplify",
        action="store_true",
        help="Skip ONNX graph simplification",
    )
    export_group.add_argument(
        "--fp32",
        action="store_true",
        help="Use FP32 precision instead of FP16",
    )
    export_group.add_argument(
        "--dynamic-batch",
        action="store_true",
        help="Enable dynamic batch size",
    )

    # TensorRT arguments
    trt_group = parser.add_argument_group("TensorRT")
    trt_group.add_argument(
        "--workspace",
        type=int,
        default=EXPORT_DEFAULTS.tensorrt_workspace,
        help="TensorRT workspace size in GB",
    )

    # Misc
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Reduce console output",
    )

    return parser


def train_cli(args: list[str] | None = None) -> int:
    """
    CLI entrypoint for training.

    Parameters
    ----------
    args : list[str] | None
        Command line arguments. If None, uses sys.argv.

    Returns
    -------
    int
        Exit code (0 for success, 1 for failure).
    """
    parser = create_train_parser()
    parsed = parser.parse_args(args)

    # Setup logging
    setup_console_logging(verbose=not parsed.quiet)

    # Build configs from arguments
    training_config = TrainingConfig(
        epochs=parsed.epochs,
        batch_size=parsed.batch_size,
        learning_rate=parsed.learning_rate,
        weight_decay=parsed.weight_decay,
        gradient_clip=parsed.gradient_clip,
        warmup_epochs=parsed.warmup_epochs,
        seed=parsed.seed,
        device=parsed.device,
        num_workers=parsed.workers,
        amp=not parsed.no_amp,
        eval_interval=parsed.eval_interval,
        checkpoint_interval=parsed.checkpoint_interval,
    )

    data_config = DataConfig(
        data_dir=parsed.data_dir,
        image_size=parsed.image_size,
    )

    logging_config = LoggingConfig(
        log_dir=parsed.log_dir,
        tensorboard=not parsed.no_tensorboard,
        wandb=not parsed.no_wandb,
        wandb_project=parsed.wandb_project,
        wandb_entity=parsed.wandb_entity,
        wandb_run_name=parsed.wandb_run_name,
        verbose=not parsed.quiet,
    )

    export_config = ExportConfig(
        output_dir=parsed.output_dir,
    )

    try:
        trainer = DroneTrainer(
            training_config=training_config,
            data_config=data_config,
            logging_config=logging_config,
            export_config=export_config,
        )
        result = trainer.train()

        print(f"\nTraining completed successfully!")
        print(f"Best weights: {result.best_weights_path}")
        print(f"Training time: {result.training_time_seconds:.1f} seconds")

        return 0

    except FileNotFoundError as e:
        print(f"\nError: {e}", file=sys.stderr)
        print("Make sure your data directory exists and contains train/valid splits.")
        return 1

    except ImportError as e:
        print(f"\nError: {e}", file=sys.stderr)
        print("Install required packages: pip install rfdetr torch torchvision")
        return 1

    except Exception as e:
        print(f"\nError during training: {e}", file=sys.stderr)
        return 1


def export_cli(args: list[str] | None = None) -> int:
    """
    CLI entrypoint for export.

    Parameters
    ----------
    args : list[str] | None
        Command line arguments. If None, uses sys.argv.

    Returns
    -------
    int
        Exit code (0 for success, 1 for failure).
    """
    parser = create_export_parser()
    parsed = parser.parse_args(args)

    # Setup logging
    setup_console_logging(verbose=not parsed.quiet)

    # Build config from arguments
    export_config = ExportConfig(
        onnx_opset=parsed.opset,
        onnx_simplify=not parsed.no_simplify,
        fp16=not parsed.fp32,
        dynamic_batch=parsed.dynamic_batch,
        input_size=parsed.input_size,
        batch_size=parsed.batch_size,
        tensorrt=parsed.format in ("tensorrt", "both"),
        tensorrt_workspace=parsed.workspace,
    )

    try:
        exporter = ModelExporter(
            weights_path=parsed.weights,
            config=export_config,
        )

        # Export based on format
        if parsed.format == "onnx":
            result = exporter.export_onnx(output_path=parsed.output)
        elif parsed.format == "tensorrt":
            result = exporter.export_tensorrt(output_path=parsed.output)
        else:  # both
            onnx_result = exporter.export_onnx()
            if not onnx_result.success:
                print(f"\nONNX export failed: {onnx_result.error_message}", file=sys.stderr)
                return 1
            result = exporter.export_tensorrt(onnx_path=onnx_result.onnx_path)

        if result.success:
            print(f"\nExport completed successfully!")
            if result.onnx_path:
                print(f"ONNX model: {result.onnx_path}")
            if result.tensorrt_path:
                print(f"TensorRT engine: {result.tensorrt_path}")
            return 0
        else:
            print(f"\nExport failed: {result.error_message}", file=sys.stderr)
            return 1

    except FileNotFoundError as e:
        print(f"\nError: {e}", file=sys.stderr)
        return 1

    except ImportError as e:
        print(f"\nError: {e}", file=sys.stderr)
        print("Install required packages: pip install rfdetr onnx onnxruntime")
        return 1

    except Exception as e:
        print(f"\nError during export: {e}", file=sys.stderr)
        return 1


def main() -> int:
    """Main CLI entrypoint with subcommands."""
    parser = argparse.ArgumentParser(
        description="RF-DETR Drone Detection Training and Export",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Train a model
    python -m rf_detr_drone train --data-dir data --epochs 50 --batch-size 8

    # Export to ONNX
    python -m rf_detr_drone export weights/best.pt --format onnx

    # Export to TensorRT (run on Jetson)
    python -m rf_detr_drone export weights/best.pt --format tensorrt --fp16
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Add train subparser
    train_parser = subparsers.add_parser(
        "train",
        help="Train RF-DETR model",
        parents=[create_train_parser()],
        add_help=False,
    )

    # Add export subparser
    export_parser = subparsers.add_parser(
        "export",
        help="Export model to ONNX/TensorRT",
        parents=[create_export_parser()],
        add_help=False,
    )

    args = parser.parse_args()

    if args.command == "train":
        # Re-parse with train parser to get all arguments
        return train_cli(sys.argv[2:])
    elif args.command == "export":
        # Re-parse with export parser
        return export_cli(sys.argv[2:])
    else:
        parser.print_help()
        return 0


if __name__ == "__main__":
    sys.exit(main())
