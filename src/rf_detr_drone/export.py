# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Rylan Malarchick

"""
RF-DETR Model Export Module.

This module provides functionality to export trained RF-DETR models to
ONNX format and optionally convert to TensorRT engines for deployment
on Jetson platforms.

Key components:
    - ModelExporter: Main export class
    - export_to_onnx: Export model to ONNX format
    - export_to_tensorrt: Convert ONNX to TensorRT engine

Usage:
    >>> from rf_detr_drone.export import ModelExporter
    >>> from rf_detr_drone.config import ExportConfig
    >>> exporter = ModelExporter(weights_path=Path("weights/best.pt"))
    >>> exporter.export_onnx(output_path=Path("weights/model.onnx"))

Author: Rylan Malarchick
Date: 2025

Notes
-----
TensorRT export requires NVIDIA TensorRT SDK and should be run on the target
platform (Jetson Orin) for optimal engine optimization.

References
----------
- ONNX: https://onnx.ai/
- TensorRT: https://developer.nvidia.com/tensorrt
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from .config import EXPORT_DEFAULTS, ExportConfig

# =============================================================================
# Module Logger
# =============================================================================

logger = logging.getLogger(__name__)


# =============================================================================
# Export Result
# =============================================================================


@dataclass
class ExportResult:
    """
    Result container for model export.

    Parameters
    ----------
    onnx_path : Optional[Path]
        Path to exported ONNX model.
    tensorrt_path : Optional[Path]
        Path to TensorRT engine (if converted).
    input_shape : Tuple[int, ...]
        Model input shape.
    precision : str
        Model precision (fp32, fp16).
    success : bool
        Whether export was successful.
    error_message : Optional[str]
        Error message if export failed.
    """

    onnx_path: Optional[Path]
    tensorrt_path: Optional[Path]
    input_shape: Tuple[int, ...]
    precision: str
    success: bool
    error_message: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert result to dictionary for serialization."""
        return {
            "onnx_path": str(self.onnx_path) if self.onnx_path else None,
            "tensorrt_path": str(self.tensorrt_path) if self.tensorrt_path else None,
            "input_shape": list(self.input_shape),
            "precision": self.precision,
            "success": self.success,
            "error_message": self.error_message,
        }

    def save(self, path: Path) -> None:
        """Save result to JSON file."""
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)


# =============================================================================
# Model Exporter
# =============================================================================


class ModelExporter:
    """
    Export RF-DETR models to ONNX and TensorRT formats.

    This class handles:
    - Loading trained RF-DETR weights
    - Exporting to ONNX format with optional simplification
    - Converting ONNX to TensorRT engine for Jetson deployment
    - Validating exported models

    Parameters
    ----------
    weights_path : Path
        Path to trained model weights (.pt file).
    config : ExportConfig
        Export configuration.

    Attributes
    ----------
    weights_path : Path
        Path to model weights.
    model : RFDETRBase
        Loaded RF-DETR model.

    Examples
    --------
    >>> exporter = ModelExporter(
    ...     weights_path=Path("weights/drone_rfdetr_best.pt"),
    ...     config=ExportConfig(fp16=True),
    ... )
    >>> result = exporter.export_onnx()
    >>> print(f"ONNX saved to: {result.onnx_path}")
    ONNX saved to: weights/drone_rfdetr_best.onnx

    See Also
    --------
    ExportConfig : Configuration for export settings.
    ExportResult : Result container for export operations.
    """

    def __init__(
        self,
        weights_path: Path,
        config: ExportConfig = EXPORT_DEFAULTS,
    ) -> None:
        """Initialize exporter with weights and configuration."""
        self.weights_path = Path(weights_path)
        self.config = config
        self.model = None

        if not self.weights_path.exists():
            raise FileNotFoundError(f"Weights file not found: {self.weights_path}")

        # Create output directory
        self.config.output_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"ModelExporter initialized with weights: {self.weights_path}")

    def _load_model(self) -> None:
        """Load the RF-DETR model from weights."""
        if self.model is not None:
            return

        try:
            from rfdetr import RFDETRBase  # type: ignore[import-not-found]
        except ImportError as e:
            raise ImportError(
                "rfdetr package not installed. Install with: pip install rfdetr"
            ) from e

        logger.info(f"Loading model from: {self.weights_path}")
        self.model = RFDETRBase()
        self.model.load(str(self.weights_path))
        logger.info("Model loaded successfully")

    def export_onnx(
        self,
        output_path: Optional[Path] = None,
    ) -> ExportResult:
        """
        Export model to ONNX format.

        Parameters
        ----------
        output_path : Optional[Path]
            Path for output ONNX file. If None, uses weights path with .onnx extension.

        Returns
        -------
        ExportResult
            Result of export operation.

        Raises
        ------
        ImportError
            If required packages are not installed.
        RuntimeError
            If export fails.
        """
        self._load_model()

        # Determine output path
        if output_path is None:
            output_path = self.config.output_dir / f"{self.weights_path.stem}.onnx"
        output_path = Path(output_path)

        logger.info("=" * 60)
        logger.info("Exporting RF-DETR to ONNX")
        logger.info("=" * 60)
        logger.info(f"Input size: {self.config.input_size}")
        logger.info(f"Batch size: {self.config.batch_size}")
        logger.info(f"ONNX opset: {self.config.onnx_opset}")
        logger.info(f"FP16: {self.config.fp16}")
        logger.info(f"Output: {output_path}")
        logger.info("=" * 60)

        input_shape = (
            self.config.batch_size,
            3,
            self.config.input_size,
            self.config.input_size,
        )

        try:
            # RF-DETR has built-in export functionality
            # Model is guaranteed to be loaded after _load_model()
            assert self.model is not None, "Model not loaded"
            self.model.export(
                str(output_path),
                format="onnx",
                opset=self.config.onnx_opset,
                simplify=self.config.onnx_simplify,
            )

            # Verify export
            if not output_path.exists():
                raise RuntimeError("ONNX file was not created")

            logger.info(f"ONNX export successful: {output_path}")
            logger.info(f"File size: {output_path.stat().st_size / 1024 / 1024:.2f} MB")

            # Optionally simplify
            if self.config.onnx_simplify:
                self._simplify_onnx(output_path)

            return ExportResult(
                onnx_path=output_path,
                tensorrt_path=None,
                input_shape=input_shape,
                precision="fp16" if self.config.fp16 else "fp32",
                success=True,
            )

        except Exception as e:
            logger.error(f"ONNX export failed: {e}")
            return ExportResult(
                onnx_path=None,
                tensorrt_path=None,
                input_shape=input_shape,
                precision="fp16" if self.config.fp16 else "fp32",
                success=False,
                error_message=str(e),
            )

    def _simplify_onnx(self, onnx_path: Path) -> None:
        """Simplify ONNX model using onnx-simplifier."""
        try:
            import onnx  # type: ignore[import-not-found]
            from onnxsim import simplify  # type: ignore[import-not-found]

            logger.info("Simplifying ONNX model...")
            model = onnx.load(str(onnx_path))
            model_simplified, check = simplify(model)

            if check:
                onnx.save(model_simplified, str(onnx_path))
                logger.info("ONNX simplification successful")
            else:
                logger.warning("ONNX simplification check failed, keeping original")

        except ImportError:
            logger.warning("onnx-simplifier not installed, skipping simplification")
        except Exception as e:
            logger.warning(f"ONNX simplification failed: {e}")

    def export_tensorrt(
        self,
        onnx_path: Optional[Path] = None,
        output_path: Optional[Path] = None,
    ) -> ExportResult:
        """
        Convert ONNX model to TensorRT engine.

        This method should be run on the target platform (Jetson Orin) for
        optimal engine optimization.

        Parameters
        ----------
        onnx_path : Optional[Path]
            Path to ONNX model. If None, exports ONNX first.
        output_path : Optional[Path]
            Path for output TensorRT engine. If None, uses ONNX path with .engine extension.

        Returns
        -------
        ExportResult
            Result of export operation.

        Notes
        -----
        TensorRT engines are platform-specific and must be generated on the
        target hardware for best performance.
        """
        # Export ONNX first if needed
        if onnx_path is None:
            onnx_result = self.export_onnx()
            if not onnx_result.success or onnx_result.onnx_path is None:
                return onnx_result
            onnx_path = onnx_result.onnx_path

        # At this point onnx_path is guaranteed to be a Path
        onnx_path_resolved = Path(onnx_path)
        if not onnx_path_resolved.exists():
            return ExportResult(
                onnx_path=onnx_path_resolved,
                tensorrt_path=None,
                input_shape=(self.config.batch_size, 3, self.config.input_size, self.config.input_size),
                precision="fp16" if self.config.fp16 else "fp32",
                success=False,
                error_message=f"ONNX file not found: {onnx_path_resolved}",
            )

        # Determine output path
        if output_path is None:
            output_path = onnx_path_resolved.with_suffix(".engine")
        output_path = Path(output_path)

        logger.info("=" * 60)
        logger.info("Converting ONNX to TensorRT")
        logger.info("=" * 60)
        logger.info(f"ONNX input: {onnx_path_resolved}")
        logger.info(f"TensorRT output: {output_path}")
        logger.info(f"FP16: {self.config.fp16}")
        logger.info(f"Workspace: {self.config.tensorrt_workspace} GB")
        logger.info("=" * 60)

        input_shape = (
            self.config.batch_size,
            3,
            self.config.input_size,
            self.config.input_size,
        )

        try:
            # Use trtexec for conversion (available on Jetson)
            cmd = [
                "trtexec",
                f"--onnx={onnx_path_resolved}",
                f"--saveEngine={output_path}",
                f"--workspace={self.config.tensorrt_workspace * 1024}",  # Convert GB to MB
            ]

            if self.config.fp16:
                cmd.append("--fp16")

            if not self.config.dynamic_batch:
                shape_str = f"input:1x3x{self.config.input_size}x{self.config.input_size}"
                cmd.extend(["--shapes", shape_str])

            logger.info(f"Running: {' '.join(cmd)}")
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True,
            )

            if not output_path.exists():
                raise RuntimeError("TensorRT engine was not created")

            logger.info(f"TensorRT export successful: {output_path}")
            logger.info(f"File size: {output_path.stat().st_size / 1024 / 1024:.2f} MB")

            return ExportResult(
                onnx_path=onnx_path_resolved,
                tensorrt_path=output_path,
                input_shape=input_shape,
                precision="fp16" if self.config.fp16 else "fp32",
                success=True,
            )

        except FileNotFoundError:
            error_msg = (
                "trtexec not found. TensorRT export must be run on a system with "
                "NVIDIA TensorRT installed (e.g., Jetson Orin)."
            )
            logger.error(error_msg)
            return ExportResult(
                onnx_path=onnx_path_resolved,
                tensorrt_path=None,
                input_shape=input_shape,
                precision="fp16" if self.config.fp16 else "fp32",
                success=False,
                error_message=error_msg,
            )

        except subprocess.CalledProcessError as e:
            logger.error(f"TensorRT conversion failed: {e.stderr}")
            return ExportResult(
                onnx_path=onnx_path_resolved,
                tensorrt_path=None,
                input_shape=input_shape,
                precision="fp16" if self.config.fp16 else "fp32",
                success=False,
                error_message=e.stderr,
            )

        except Exception as e:
            logger.error(f"TensorRT export failed: {e}")
            return ExportResult(
                onnx_path=onnx_path_resolved,
                tensorrt_path=None,
                input_shape=input_shape,
                precision="fp16" if self.config.fp16 else "fp32",
                success=False,
                error_message=str(e),
            )


# =============================================================================
# Convenience Functions
# =============================================================================


def export_to_onnx(
    weights_path: Path,
    output_path: Optional[Path] = None,
    input_size: int = EXPORT_DEFAULTS.input_size,
    opset: int = EXPORT_DEFAULTS.onnx_opset,
    simplify: bool = EXPORT_DEFAULTS.onnx_simplify,
    fp16: bool = EXPORT_DEFAULTS.fp16,
) -> ExportResult:
    """
    Convenience function to export model to ONNX.

    Parameters
    ----------
    weights_path : Path
        Path to model weights.
    output_path : Optional[Path]
        Output path for ONNX file.
    input_size : int
        Input image size.
    opset : int
        ONNX opset version.
    simplify : bool
        Whether to simplify ONNX graph.
    fp16 : bool
        Whether to use FP16 precision.

    Returns
    -------
    ExportResult
        Export result.

    Examples
    --------
    >>> result = export_to_onnx(
    ...     weights_path=Path("weights/best.pt"),
    ...     fp16=True,
    ... )
    >>> print(f"Exported to: {result.onnx_path}")
    """
    config = ExportConfig(
        input_size=input_size,
        onnx_opset=opset,
        onnx_simplify=simplify,
        fp16=fp16,
    )

    exporter = ModelExporter(weights_path=weights_path, config=config)
    return exporter.export_onnx(output_path=output_path)


def export_to_tensorrt(
    weights_path: Path,
    output_path: Optional[Path] = None,
    input_size: int = EXPORT_DEFAULTS.input_size,
    fp16: bool = True,
    workspace_gb: int = EXPORT_DEFAULTS.tensorrt_workspace,
) -> ExportResult:
    """
    Convenience function to export model to TensorRT.

    This should be run on the target platform (Jetson Orin).

    Parameters
    ----------
    weights_path : Path
        Path to model weights.
    output_path : Optional[Path]
        Output path for TensorRT engine.
    input_size : int
        Input image size.
    fp16 : bool
        Whether to use FP16 precision.
    workspace_gb : int
        TensorRT workspace size in GB.

    Returns
    -------
    ExportResult
        Export result.

    Examples
    --------
    >>> result = export_to_tensorrt(
    ...     weights_path=Path("weights/best.pt"),
    ...     fp16=True,
    ... )
    >>> print(f"Engine saved to: {result.tensorrt_path}")
    """
    config = ExportConfig(
        input_size=input_size,
        fp16=fp16,
        tensorrt=True,
        tensorrt_workspace=workspace_gb,
    )

    exporter = ModelExporter(weights_path=weights_path, config=config)
    return exporter.export_tensorrt(output_path=output_path)
