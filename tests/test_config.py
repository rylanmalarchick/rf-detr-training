# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Rylan Malarchick

"""
Unit tests for configuration module.

Tests the frozen dataclass configurations and validation utilities.

Author: Rylan Malarchick
Date: 2025
"""

import sys
from pathlib import Path

import pytest

# Add src to path for development usage
src_path = Path(__file__).parent.parent / "src"
if src_path.exists():
    sys.path.insert(0, str(src_path))

from rf_detr_drone.config import (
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


class TestTrainingConfig:
    """Tests for TrainingConfig frozen dataclass."""

    def test_default_values(self):
        """TrainingConfig should have sensible defaults."""
        config = TrainingConfig()

        assert config.epochs == 50
        assert config.batch_size == 8
        assert config.learning_rate == 1e-4
        assert config.seed == 42
        assert config.device == "auto"
        assert config.amp is True

    def test_custom_values(self):
        """TrainingConfig should accept custom values."""
        config = TrainingConfig(
            epochs=100,
            batch_size=16,
            learning_rate=5e-5,
        )

        assert config.epochs == 100
        assert config.batch_size == 16
        assert config.learning_rate == 5e-5

    def test_frozen(self):
        """TrainingConfig should be immutable."""
        config = TrainingConfig()

        with pytest.raises(AttributeError):
            config.epochs = 100  # type: ignore

    def test_to_dict(self):
        """TrainingConfig.to_dict should return all fields."""
        config = TrainingConfig(epochs=10, batch_size=4)
        d = config.to_dict()

        assert isinstance(d, dict)
        assert d["epochs"] == 10
        assert d["batch_size"] == 4
        assert "learning_rate" in d
        assert "device" in d

    def test_defaults_singleton(self):
        """TRAINING_DEFAULTS should be a valid config."""
        assert isinstance(TRAINING_DEFAULTS, TrainingConfig)
        assert TRAINING_DEFAULTS.epochs == 50


class TestDataConfig:
    """Tests for DataConfig frozen dataclass."""

    def test_default_values(self):
        """DataConfig should have sensible defaults."""
        config = DataConfig()

        assert config.data_dir == Path("data")
        assert config.image_size == 560
        assert config.num_classes == 1
        assert config.class_names == ("drone",)

    def test_path_properties(self):
        """DataConfig should compute derived paths correctly."""
        config = DataConfig(data_dir=Path("/my/data"))

        assert config.train_images_dir == Path("/my/data/train/images")
        assert config.train_labels_dir == Path("/my/data/train/labels")
        assert config.valid_images_dir == Path("/my/data/valid/images")
        assert config.valid_labels_dir == Path("/my/data/valid/labels")
        assert config.data_yaml_path == Path("/my/data/data.yaml")

    def test_to_dict(self):
        """DataConfig.to_dict should serialize correctly."""
        config = DataConfig()
        d = config.to_dict()

        assert isinstance(d, dict)
        assert d["data_dir"] == "data"
        assert d["class_names"] == ["drone"]


class TestExportConfig:
    """Tests for ExportConfig frozen dataclass."""

    def test_default_values(self):
        """ExportConfig should have sensible defaults."""
        config = ExportConfig()

        assert config.output_dir == Path("weights")
        assert config.onnx_opset == 17
        assert config.fp16 is True
        assert config.input_size == 560

    def test_tensorrt_defaults(self):
        """ExportConfig should have TensorRT disabled by default."""
        config = ExportConfig()

        assert config.tensorrt is False
        assert config.tensorrt_workspace == 4


class TestLoggingConfig:
    """Tests for LoggingConfig frozen dataclass."""

    def test_default_values(self):
        """LoggingConfig should have logging enabled by default."""
        config = LoggingConfig()

        assert config.tensorboard is True
        assert config.wandb is True
        assert config.wandb_project == "rf-detr-drone"
        assert config.verbose is True

    def test_custom_wandb(self):
        """LoggingConfig should accept custom W&B settings."""
        config = LoggingConfig(
            wandb_project="airhound",
            wandb_entity="my-team",
            wandb_run_name="test-run",
        )

        assert config.wandb_project == "airhound"
        assert config.wandb_entity == "my-team"
        assert config.wandb_run_name == "test-run"


class TestValidateDataConfig:
    """Tests for validate_data_config function."""

    def test_missing_data_dir(self, tmp_path):
        """validate_data_config should raise if data dir missing."""
        config = DataConfig(data_dir=tmp_path / "nonexistent")

        with pytest.raises(FileNotFoundError, match="Data directory not found"):
            validate_data_config(config)

    def test_missing_train_images(self, tmp_path):
        """validate_data_config should raise if train images missing."""
        (tmp_path / "valid" / "images").mkdir(parents=True)
        (tmp_path / "valid" / "labels").mkdir(parents=True)
        (tmp_path / "data.yaml").touch()

        config = DataConfig(data_dir=tmp_path)

        with pytest.raises(FileNotFoundError, match="Training images not found"):
            validate_data_config(config)

    def test_valid_structure(self, tmp_path):
        """validate_data_config should pass with valid structure."""
        (tmp_path / "train" / "images").mkdir(parents=True)
        (tmp_path / "train" / "labels").mkdir(parents=True)
        (tmp_path / "valid" / "images").mkdir(parents=True)
        (tmp_path / "valid" / "labels").mkdir(parents=True)
        (tmp_path / "data.yaml").touch()

        config = DataConfig(data_dir=tmp_path)

        # Should not raise
        validate_data_config(config)


class TestGetDevice:
    """Tests for get_device function."""

    def test_explicit_cuda(self):
        """get_device should return 'cuda' when explicitly requested."""
        assert get_device("cuda") == "cuda"

    def test_explicit_cpu(self):
        """get_device should return 'cpu' when explicitly requested."""
        assert get_device("cpu") == "cpu"

    def test_auto_returns_string(self):
        """get_device with 'auto' should return either 'cuda' or 'cpu'."""
        result = get_device("auto")
        assert result in ("cuda", "cpu")
