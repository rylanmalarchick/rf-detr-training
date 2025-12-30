#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Rylan Malarchick

"""
Convert YOLO format dataset to COCO format for RF-DETR training.

RF-DETR expects COCO format annotations with:
- train/_annotations.coco.json
- valid/_annotations.coco.json

This script converts YOLO format (images/ + labels/ with .txt files)
to COCO format JSON.

Usage:
    python scripts/convert_yolo_to_coco.py --data-dir data
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from PIL import Image
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def convert_yolo_to_coco(
    images_dir: Path,
    labels_dir: Path,
    class_names: list[str],
    output_path: Path,
) -> dict[str, Any]:
    """
    Convert YOLO format annotations to COCO format.

    Parameters
    ----------
    images_dir : Path
        Directory containing images.
    labels_dir : Path
        Directory containing YOLO format label .txt files.
    class_names : list[str]
        List of class names.
    output_path : Path
        Path to save the COCO JSON file.

    Returns
    -------
    dict[str, Any]
        COCO format annotations dictionary.
    """
    # Initialize COCO structure
    coco_output: dict[str, Any] = {
        "images": [],
        "annotations": [],
        "categories": [],
    }

    # Add categories
    for idx, name in enumerate(class_names):
        coco_output["categories"].append(
            {
                "id": idx,
                "name": name,
                "supercategory": "object",
            }
        )

    # Get all image files
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    image_files = sorted(
        [f for f in images_dir.iterdir() if f.suffix.lower() in image_extensions]
    )

    annotation_id = 0

    for image_id, image_path in enumerate(tqdm(image_files, desc="Converting")):
        # Get image dimensions
        try:
            with Image.open(image_path) as img:
                width, height = img.size
        except Exception as e:
            logger.warning(f"Failed to read image {image_path}: {e}")
            continue

        # Add image info
        # RF-DETR expects images at <split>/<file_name>, so we need to include 'images/' prefix
        coco_output["images"].append(
            {
                "id": image_id,
                "file_name": f"images/{image_path.name}",
                "width": width,
                "height": height,
            }
        )

        # Find corresponding label file
        label_path = labels_dir / f"{image_path.stem}.txt"

        if not label_path.exists():
            # No annotations for this image
            continue

        # Parse YOLO format labels
        with open(label_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue

                class_id = int(parts[0])
                x_center = float(parts[1])
                y_center = float(parts[2])
                bbox_width = float(parts[3])
                bbox_height = float(parts[4])

                # Convert from YOLO (normalized x_center, y_center, w, h)
                # to COCO (absolute x_min, y_min, w, h)
                x_min = (x_center - bbox_width / 2) * width
                y_min = (y_center - bbox_height / 2) * height
                abs_width = bbox_width * width
                abs_height = bbox_height * height

                # Clamp to image bounds
                x_min = max(0, x_min)
                y_min = max(0, y_min)
                abs_width = min(abs_width, width - x_min)
                abs_height = min(abs_height, height - y_min)

                # Skip invalid boxes
                if abs_width <= 0 or abs_height <= 0:
                    continue

                area = abs_width * abs_height

                coco_output["annotations"].append(
                    {
                        "id": annotation_id,
                        "image_id": image_id,
                        "category_id": class_id,
                        "bbox": [x_min, y_min, abs_width, abs_height],
                        "area": area,
                        "iscrowd": 0,
                    }
                )
                annotation_id += 1

    # Save to JSON
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(coco_output, f, indent=2)

    logger.info(f"Saved COCO annotations to: {output_path}")
    logger.info(f"  Images: {len(coco_output['images'])}")
    logger.info(f"  Annotations: {len(coco_output['annotations'])}")
    logger.info(f"  Categories: {len(coco_output['categories'])}")

    return coco_output


def main() -> None:
    """Main entry point for YOLO to COCO conversion."""
    parser = argparse.ArgumentParser(
        description="Convert YOLO format dataset to COCO format for RF-DETR"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Root dataset directory containing train/ and valid/ (default: data)",
    )
    parser.add_argument(
        "--class-names",
        type=str,
        nargs="+",
        default=["drone"],
        help="List of class names (default: ['drone'])",
    )

    args = parser.parse_args()
    data_dir = args.data_dir

    # Convert train split
    train_images = data_dir / "train" / "images"
    train_labels = data_dir / "train" / "labels"
    train_output = data_dir / "train" / "_annotations.coco.json"

    if train_images.exists() and train_labels.exists():
        logger.info("Converting training set...")
        convert_yolo_to_coco(
            images_dir=train_images,
            labels_dir=train_labels,
            class_names=args.class_names,
            output_path=train_output,
        )
    else:
        logger.warning(f"Training data not found at {train_images} or {train_labels}")

    # Convert valid split
    valid_images = data_dir / "valid" / "images"
    valid_labels = data_dir / "valid" / "labels"
    valid_output = data_dir / "valid" / "_annotations.coco.json"

    if valid_images.exists() and valid_labels.exists():
        logger.info("Converting validation set...")
        convert_yolo_to_coco(
            images_dir=valid_images,
            labels_dir=valid_labels,
            class_names=args.class_names,
            output_path=valid_output,
        )
    else:
        logger.warning(f"Validation data not found at {valid_images} or {valid_labels}")

    logger.info("Conversion complete!")


if __name__ == "__main__":
    main()
