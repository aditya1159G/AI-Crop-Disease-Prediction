"""
preprocess.py
=====================================================================
Production-grade data preprocessing pipeline for the AI-Based Crop
Disease Prediction System.

Responsibilities:
    1. Automatically discover class names from the dataset directory
       (dataset/PlantVillage/<class_name>/*.jpg)
    2. Enumerate and validate all image file paths per class
    3. Perform a stratified Train / Validation / Test split
    4. Build efficient tf.data.Dataset pipelines that:
         - Decode and resize images to 224x224
         - Normalize pixel values to [0, 1]
         - Apply data augmentation (training set only)
         - Batch, shuffle, and prefetch for performance
    5. Provide robust error handling and structured logging throughout

Usage:
    from preprocess import DataPreprocessor

    preprocessor = DataPreprocessor(dataset_dir="dataset/PlantVillage")
    train_ds, val_ds, test_ds, class_names = preprocessor.run()
=====================================================================
"""

import os
import sys
import logging
import random
from pathlib import Path
from typing import List, Tuple

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split


# =====================================================================
# LOGGING CONFIGURATION
# =====================================================================
# Centralized logging setup — logs to both console and a rotating file
# so training runs can be audited later in production.
# =====================================================================

LOG_DIR = Path("logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger("preprocess")
logger.setLevel(logging.INFO)

if not logger.handlers:
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(LOG_DIR / "preprocess.log")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)


# =====================================================================
# CONFIGURATION
# =====================================================================
# All tunable parameters are centralized here to avoid magic numbers
# scattered through the pipeline, and to make future config-file
# extraction (e.g. YAML) straightforward.
# =====================================================================

class Config:
    DATASET_DIR: str = "Dataset/PlantVillage"
    IMAGE_SIZE: Tuple[int, int] = (224, 224)
    BATCH_SIZE: int = 32
    CHANNELS: int = 3

    # Split ratios must sum to 1.0
    TRAIN_SPLIT: float = 0.70
    VAL_SPLIT: float = 0.15
    TEST_SPLIT: float = 0.15

    SEED: int = 42
    VALID_EXTENSIONS: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp")


# Ensure reproducibility across numpy, python's random module, and TF
random.seed(Config.SEED)
np.random.seed(Config.SEED)
tf.random.set_seed(Config.SEED)


class DataPreprocessor:
    """
    Encapsulates the full preprocessing pipeline for the crop disease
    image dataset: discovery, validation, splitting, loading,
    normalization, and augmentation.
    """

    def __init__(self, dataset_dir: str = Config.DATASET_DIR):
        self.dataset_dir = Path(dataset_dir)
        self.class_names: List[str] = []
        self.num_classes: int = 0

        # Data augmentation pipeline — applied ONLY to the training set.
        # Implemented as a Keras Sequential model so it can be reused
        # both inside tf.data pipelines and directly inside a model
        # (e.g. as the first layer during deployment/inference-safe
        # training).
        self.augmentation = tf.keras.Sequential(
            [
                tf.keras.layers.RandomFlip("horizontal_and_vertical"),
                tf.keras.layers.RandomRotation(0.2),
                tf.keras.layers.RandomZoom(0.15),
                tf.keras.layers.RandomContrast(0.15),
                tf.keras.layers.RandomBrightness(0.15),
            ],
            name="data_augmentation",
        )

    # -----------------------------------------------------------------
    # STEP 1: VALIDATE DATASET DIRECTORY
    # -----------------------------------------------------------------
    def _validate_dataset_dir(self) -> None:
        """Ensure the dataset directory exists and is not empty."""
        if not self.dataset_dir.exists():
            logger.error(f"Dataset directory not found: {self.dataset_dir}")
            raise FileNotFoundError(
                f"Dataset directory '{self.dataset_dir}' does not exist. "
                f"Please verify the path."
            )

        if not self.dataset_dir.is_dir():
            logger.error(f"Dataset path is not a directory: {self.dataset_dir}")
            raise NotADirectoryError(
                f"'{self.dataset_dir}' exists but is not a directory."
            )

        subdirs = [d for d in self.dataset_dir.iterdir() if d.is_dir()]
        if not subdirs:
            logger.error(f"No class subfolders found inside: {self.dataset_dir}")
            raise ValueError(
                f"Dataset directory '{self.dataset_dir}' contains no class "
                f"subfolders. Expected structure: dataset/PlantVillage/<class_name>/"
            )

        logger.info(f"Dataset directory validated: {self.dataset_dir}")

    # -----------------------------------------------------------------
    # STEP 2: AUTOMATIC CLASS DETECTION
    # -----------------------------------------------------------------
    def _discover_classes(self) -> List[str]:
        """
        Automatically detect class names from subfolder names inside
        the dataset directory. Class names are sorted alphabetically
        for deterministic label-index mapping.
        """
        try:
            class_names = sorted(
                [d.name for d in self.dataset_dir.iterdir() if d.is_dir()]
            )
            if not class_names:
                raise ValueError("No classes detected in dataset directory.")

            logger.info(f"Detected {len(class_names)} classes: {class_names}")
            return class_names

        except Exception as e:
            logger.exception(f"Failed to discover classes: {e}")
            raise

    # -----------------------------------------------------------------
    # STEP 3: COLLECT AND VALIDATE IMAGE FILE PATHS
    # -----------------------------------------------------------------
    def _collect_filepaths_and_labels(self) -> Tuple[List[str], List[int]]:
        """
        Walk through every class folder, collect valid image file paths,
        and assign integer labels. Corrupt, unreadable, or unsupported
        files are skipped with a warning rather than crashing the run.
        """
        filepaths: List[str] = []
        labels: List[int] = []
        skipped_count = 0

        for label_index, class_name in enumerate(self.class_names):
            class_dir = self.dataset_dir / class_name
            image_files = [
                f for f in class_dir.iterdir()
                if f.suffix.lower() in Config.VALID_EXTENSIONS
            ]

            if not image_files:
                logger.warning(f"No valid images found in class folder: {class_dir}")
                continue

            for image_path in image_files:
                try:
                    # Lightweight integrity check: verify the file is a
                    # readable, decodable image before adding it to the
                    # dataset. This prevents pipeline crashes later
                    # during tf.data decoding on corrupt files.
                    raw = tf.io.read_file(str(image_path))
                    tf.io.decode_image(raw, channels=Config.CHANNELS, expand_animations=False)

                    filepaths.append(str(image_path))
                    labels.append(label_index)

                except Exception as e:
                    skipped_count += 1
                    logger.warning(f"Skipping unreadable/corrupt image: {image_path} ({e})")

        if not filepaths:
            logger.error("No valid images were collected across all classes.")
            raise RuntimeError(
                "Preprocessing failed: zero valid images found in dataset."
            )

        logger.info(
            f"Collected {len(filepaths)} valid images "
            f"({skipped_count} skipped due to errors)."
        )
        return filepaths, labels

    # -----------------------------------------------------------------
    # STEP 4: TRAIN / VALIDATION / TEST SPLIT (STRATIFIED)
    # -----------------------------------------------------------------
    def _split_dataset(
        self, filepaths: List[str], labels: List[int]
    ) -> Tuple[
        Tuple[List[str], List[int]],
        Tuple[List[str], List[int]],
        Tuple[List[str], List[int]],
    ]:
        """
        Perform a stratified split into train, validation, and test sets
        so that class proportions are preserved across all three splits.
        """
        assert abs(
            (Config.TRAIN_SPLIT + Config.VAL_SPLIT + Config.TEST_SPLIT) - 1.0
        ) < 1e-6, "Train/Val/Test splits must sum to 1.0"

        try:
            # First split: separate out the training set
            train_paths, temp_paths, train_labels, temp_labels = train_test_split(
                filepaths,
                labels,
                train_size=Config.TRAIN_SPLIT,
                stratify=labels,
                random_state=Config.SEED,
            )

            # Second split: divide remainder into validation and test
            relative_val_size = Config.VAL_SPLIT / (Config.VAL_SPLIT + Config.TEST_SPLIT)
            val_paths, test_paths, val_labels, test_labels = train_test_split(
                temp_paths,
                temp_labels,
                train_size=relative_val_size,
                stratify=temp_labels,
                random_state=Config.SEED,
            )

            logger.info(
                f"Dataset split complete — "
                f"Train: {len(train_paths)}, "
                f"Validation: {len(val_paths)}, "
                f"Test: {len(test_paths)}"
            )

            return (
                (train_paths, train_labels),
                (val_paths, val_labels),
                (test_paths, test_labels),
            )

        except Exception as e:
            logger.exception(f"Dataset splitting failed: {e}")
            raise

    # -----------------------------------------------------------------
    # STEP 5: IMAGE DECODING, RESIZING, NORMALIZATION
    # -----------------------------------------------------------------
    @staticmethod
    def _load_and_preprocess_image(filepath: tf.Tensor, label: tf.Tensor):
        """
        Reads an image file from disk, decodes it, resizes to the target
        input shape, and normalizes pixel values to the [0, 1] range.
        Designed to run inside a tf.data pipeline via .map().
        """
        image = tf.io.read_file(filepath)
        image = tf.io.decode_image(
            image, channels=Config.CHANNELS, expand_animations=False
        )
        image.set_shape([None, None, Config.CHANNELS])
        image = tf.image.resize(image, Config.IMAGE_SIZE)
        image = tf.cast(image, tf.float32) / 255.0  # Normalize to [0, 1]
        return image, label

    # -----------------------------------------------------------------
    # STEP 6: BUILD tf.data PIPELINES
    # -----------------------------------------------------------------
    def _build_dataset(
        self,
        filepaths: List[str],
        labels: List[int],
        training: bool = False,
    ) -> tf.data.Dataset:
        """
        Constructs an optimized tf.data.Dataset pipeline from a list of
        file paths and labels. Augmentation is applied only when
        `training=True`.
        """
        try:
            path_ds = tf.data.Dataset.from_tensor_slices(
                (filepaths, tf.cast(labels, tf.int32))
            )

            if training:
                path_ds = path_ds.shuffle(
                    buffer_size=len(filepaths), seed=Config.SEED
                )

            dataset = path_ds.map(
                self._load_and_preprocess_image,
                num_parallel_calls=tf.data.AUTOTUNE,
            )

            if training:
                dataset = dataset.map(
                    lambda img, lbl: (self.augmentation(img, training=True), lbl),
                    num_parallel_calls=tf.data.AUTOTUNE,
                )

            dataset = dataset.batch(Config.BATCH_SIZE)
            dataset = dataset.prefetch(tf.data.AUTOTUNE)

            return dataset

        except Exception as e:
            logger.exception(f"Failed to build tf.data pipeline: {e}")
            raise

    # -----------------------------------------------------------------
    # ORCHESTRATOR
    # -----------------------------------------------------------------
    def run(self):
        """
        Executes the full preprocessing pipeline end-to-end and returns
        the train, validation, and test tf.data.Dataset objects along
        with the detected class names.
        """
        logger.info("=" * 70)
        logger.info("Starting data preprocessing pipeline")
        logger.info("=" * 70)

        try:
            self._validate_dataset_dir()
            self.class_names = self._discover_classes()
            self.num_classes = len(self.class_names)

            filepaths, labels = self._collect_filepaths_and_labels()

            (train_paths, train_labels), (val_paths, val_labels), (test_paths, test_labels) = (
                self._split_dataset(filepaths, labels)
            )

            train_ds = self._build_dataset(train_paths, train_labels, training=True)
            val_ds = self._build_dataset(val_paths, val_labels, training=False)
            test_ds = self._build_dataset(test_paths, test_labels, training=False)

            logger.info("Preprocessing pipeline completed successfully.")
            logger.info("=" * 70)

            return train_ds, val_ds, test_ds, self.class_names

        except Exception as e:
            logger.exception(f"Preprocessing pipeline failed: {e}")
            raise


# =====================================================================
# STANDALONE EXECUTION (for quick manual verification)
# =====================================================================
if __name__ == "__main__":
    try:
        preprocessor = DataPreprocessor(dataset_dir=Config.DATASET_DIR)
        train_dataset, val_dataset, test_dataset, classes = preprocessor.run()

        logger.info(f"Number of classes detected: {len(classes)}")
        logger.info(f"Train batches: {tf.data.experimental.cardinality(train_dataset).numpy()}")
        logger.info(f"Validation batches: {tf.data.experimental.cardinality(val_dataset).numpy()}")
        logger.info(f"Test batches: {tf.data.experimental.cardinality(test_dataset).numpy()}")

    except Exception as fatal_error:
        logger.critical(f"Fatal error during preprocessing execution: {fatal_error}")
        sys.exit(1)