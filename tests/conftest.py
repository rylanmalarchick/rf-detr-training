# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Rylan Malarchick

"""
Shared pytest fixtures for RF-DETR drone training tests.

This module provides fixtures for:
- Configuration objects with test-friendly defaults
- Temporary directories for test outputs
- Mock data paths

Author: Rylan Malarchick
Date: 2025
"""

import sys
from pathlib import Path
from typing import Generator

import pytest

# Add src to path for development usage
src_path = Path(__file__).parent.parent / "src"
if src_path.exists():
    sys.path.insert(0, str(src_path))


# =============================================================================
# Constants
# =============================================================================

DETERMINISTIC_SEED = 42


# =============================================================================
# Configuration Fixtures
# =============================================================================


@pytest.fixture
def deterministic_seed() -> int:
    """Fixed seed for reproducible tests."""
    return DETERMINISTIC_SEED


@pytest.fixture
def project_root() -> Path:
    """Path to project root directory."""
    return Path(__file__).parent.parent


@pytest.fixture
def data_dir(project_root: Path) -> Path:
    """Path to data directory."""
    return project_root / "data"


@pytest.fixture
def weights_dir(project_root: Path, tmp_path: Path) -> Path:
    """Temporary weights directory for tests."""
    weights = tmp_path / "weights"
    weights.mkdir(exist_ok=True)
    return weights


@pytest.fixture
def runs_dir(tmp_path: Path) -> Path:
    """Temporary runs directory for tests."""
    runs = tmp_path / "runs"
    runs.mkdir(exist_ok=True)
    return runs


# =============================================================================
# Config Fixtures
# =============================================================================


@pytest.fixture
def training_config():
    """Create a training config with test-friendly defaults."""
    from rf_detr_drone.config import TrainingConfig

    return TrainingConfig(
        epochs=1,
        batch_size=2,
        learning_rate=1e-4,
        seed=DETERMINISTIC_SEED,
        device="cpu",  # Use CPU for tests
        num_workers=0,  # Avoid multiprocessing issues in tests
        amp=False,  # Disable AMP for CPU
        eval_interval=1,
        checkpoint_interval=1,
    )


@pytest.fixture
def data_config(data_dir: Path):
    """Create a data config pointing to actual data."""
    from rf_detr_drone.config import DataConfig

    return DataConfig(data_dir=data_dir)


@pytest.fixture
def logging_config(runs_dir: Path):
    """Create a logging config with disabled external logging."""
    from rf_detr_drone.config import LoggingConfig

    return LoggingConfig(
        log_dir=runs_dir,
        tensorboard=False,  # Disable for tests
        wandb=False,  # Disable for tests
        verbose=False,  # Reduce test output
    )


@pytest.fixture
def export_config(weights_dir: Path):
    """Create an export config for tests."""
    from rf_detr_drone.config import ExportConfig

    return ExportConfig(
        output_dir=weights_dir,
        fp16=False,  # Use FP32 for CPU tests
    )


# =============================================================================
# Data Availability Markers
# =============================================================================


@pytest.fixture
def has_train_data(data_dir: Path) -> bool:
    """Check if training data is available."""
    train_images = data_dir / "train" / "images"
    train_labels = data_dir / "train" / "labels"
    return train_images.exists() and train_labels.exists()


@pytest.fixture
def has_valid_data(data_dir: Path) -> bool:
    """Check if validation data is available."""
    valid_images = data_dir / "valid" / "images"
    valid_labels = data_dir / "valid" / "labels"
    return valid_images.exists() and valid_labels.exists()


def pytest_configure(config):
    """Register custom markers."""
    config.addinivalue_line(
        "markers",
        "requires_data: mark test as requiring dataset files",
    )
    config.addinivalue_line(
        "markers",
        "requires_gpu: mark test as requiring CUDA GPU",
    )
    config.addinivalue_line(
        "markers",
        "slow: mark test as slow (deselect with '-m \"not slow\"')",
    )
