"""
predict.py
=====================================================================
Inference script for the AI Crop Disease Prediction System.

Loads the best trained model (models/best_model.keras) and runs
single-image inference: given a path to a leaf image, it predicts the
most likely disease class along with a confidence score.

Class names are derived the same way as during training — via
DataPreprocessor's class discovery logic in preprocess.py — ensuring
the label-index mapping stays consistent with what the model was
trained on, without duplicating that logic or modifying preprocess.py.

Exposes one primary helper function:
    predict_image(image_path) -> (class_name: str, confidence: float)

Usage:
    python src/predict.py path/to/leaf_image.jpg
=====================================================================
"""

import sys
import logging
from pathlib import Path
from typing import Tuple, List

import numpy as np
import tensorflow as tf

from preprocess import DataPreprocessor, Config


# =====================================================================
# LOGGING CONFIGURATION
# =====================================================================
LOG_DIR = Path("logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger("predict")
logger.setLevel(logging.INFO)

if not logger.handlers:
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(LOG_DIR / "predict.log")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)


# =====================================================================
# CONFIGURATION
# =====================================================================
MODEL_PATH = Path("models/best_model.keras")
IMAGE_SIZE = Config.IMAGE_SIZE          # (224, 224) — must match training
VALID_EXTENSIONS = Config.VALID_EXTENSIONS


# =====================================================================
# MODULE-LEVEL CACHES
# =====================================================================
# The model and class names are expensive to (re)load, so they are
# lazily loaded once and cached for the lifetime of the process. This
# keeps predict_image() cheap to call repeatedly (e.g. from an API
# endpoint) without reloading the model on every request.
# =====================================================================
_model_cache: tf.keras.Model = None
_class_names_cache: List[str] = None


def _load_model() -> tf.keras.Model:
    """
    Loads the trained model from disk (models/best_model.keras),
    caching it after the first load to avoid redundant disk I/O on
    repeated predictions.

    Returns:
        tf.keras.Model: The loaded Keras model.

    Raises:
        FileNotFoundError: If the model file does not exist.
        RuntimeError: If the model fails to load/deserialize.
    """
    global _model_cache

    if _model_cache is not None:
        return _model_cache

    if not MODEL_PATH.exists():
        logger.error(f"Model file not found: {MODEL_PATH}")
        raise FileNotFoundError(
            f"Could not find trained model at '{MODEL_PATH}'. "
            f"Ensure train.py has been run and the best model checkpoint exists."
        )

    try:
        logger.info(f"Loading model from: {MODEL_PATH}")
        _model_cache = tf.keras.models.load_model(MODEL_PATH)
        logger.info("Model loaded successfully.")
        return _model_cache

    except Exception as e:
        logger.exception(f"Failed to load model from '{MODEL_PATH}': {e}")
        raise RuntimeError(f"Model loading failed: {e}") from e


def _load_class_names() -> List[str]:
    """
    Determines the ordered list of class names using the same
    discovery logic used during training (DataPreprocessor's
    directory-scan in preprocess.py), guaranteeing the label-index
    mapping matches what the model was trained on.

    Note: only the lightweight directory-validation and class-discovery
    steps are invoked here — NOT the full run() pipeline — so this
    stays fast and does not re-scan/re-validate every image file.

    Returns:
        List[str]: Sorted list of class names, matching training order.

    Raises:
        RuntimeError: If class discovery fails (e.g. dataset directory
            missing or empty).
    """
    global _class_names_cache

    if _class_names_cache is not None:
        return _class_names_cache

    try:
        preprocessor = DataPreprocessor(dataset_dir=Config.DATASET_DIR)
        preprocessor._validate_dataset_dir()
        _class_names_cache = preprocessor._discover_classes()
        logger.info(f"Loaded {len(_class_names_cache)} class names for label mapping.")
        return _class_names_cache

    except Exception as e:
        logger.exception(f"Failed to determine class names: {e}")
        raise RuntimeError(
            "Could not derive class names from the dataset directory. "
            "Ensure the dataset structure used for training is still available."
        ) from e


def _load_and_preprocess_image(image_path: str) -> tf.Tensor:
    """
    Loads a single image from disk and applies the exact same
    preprocessing used during training: decode, resize to 224x224,
    and normalize pixel values to [0, 1].

    Args:
        image_path (str): Path to the input image file.

    Returns:
        tf.Tensor: A preprocessed image tensor of shape (1, 224, 224, 3),
            batched for model inference.

    Raises:
        FileNotFoundError: If the image path does not exist.
        ValueError: If the file extension is unsupported or the image
            cannot be decoded.
    """
    image_file = Path(image_path)

    if not image_file.exists():
        logger.error(f"Image file not found: {image_path}")
        raise FileNotFoundError(f"Image file not found: '{image_path}'")

    if image_file.suffix.lower() not in VALID_EXTENSIONS:
        logger.error(f"Unsupported image extension: {image_file.suffix}")
        raise ValueError(
            f"Unsupported file extension '{image_file.suffix}'. "
            f"Supported extensions: {VALID_EXTENSIONS}"
        )

    try:
        raw_image = tf.io.read_file(str(image_file))
        image = tf.io.decode_image(raw_image, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])

        # Resize to match the model's expected input dimensions
        image = tf.image.resize(image, IMAGE_SIZE)

        # Normalize pixel values to [0, 1] — identical to preprocess.py's
        # _load_and_preprocess_image, ensuring train/inference consistency
        image = tf.cast(image, tf.float32) / 255.0

        # Add batch dimension: (224, 224, 3) -> (1, 224, 224, 3)
        image = tf.expand_dims(image, axis=0)

        return image

    except Exception as e:
        logger.exception(f"Failed to load/preprocess image '{image_path}': {e}")
        raise ValueError(f"Could not decode/process image '{image_path}': {e}") from e


def predict_image(image_path: str) -> Tuple[str, float]:
    """
    Predicts the crop disease class for a single input image.

    Steps:
        1. Load (and cache) the trained model and class name mapping.
        2. Load and preprocess the image identically to training.
        3. Run inference and extract the top predicted class.
        4. Print the disease name and confidence score.

    Args:
        image_path (str): Path to the leaf image to classify.

    Returns:
        Tuple[str, float]: The predicted disease class name and its
            confidence score as a percentage (0-100).

    Raises:
        FileNotFoundError: If the image or model file is missing.
        ValueError: If the image cannot be processed.
        RuntimeError: If model loading or inference fails.
    """
    try:
        model = _load_model()
        class_names = _load_class_names()

        image_tensor = _load_and_preprocess_image(image_path)

        # Run inference. verbose=0 keeps prediction calls quiet, since
        # this function may be called repeatedly (e.g. in an API loop).
        predictions = model.predict(image_tensor, verbose=0)

        # predictions shape: (1, num_classes) — softmax probabilities
        top_index = int(np.argmax(predictions[0]))
        confidence = float(predictions[0][top_index]) * 100.0

        if top_index >= len(class_names):
            logger.error(
                f"Predicted class index {top_index} is out of range for "
                f"{len(class_names)} known classes. Model/class-name mismatch."
            )
            raise RuntimeError(
                "Predicted class index does not match known class names. "
                "The model may have been trained with a different dataset/class ordering."
            )

        disease_name = class_names[top_index]
        print("Top index:", top_index)
        print("Class names:", class_names)
        print("Predicted class:", disease_name)

        logger.info(f"Prediction for '{image_path}': {disease_name} ({confidence:.2f}%)")

        print(f"Disease Name: {disease_name}")
        print(f"Confidence Score: {confidence:.2f}%")

        return disease_name, confidence

    except Exception as e:
        logger.exception(f"Prediction failed for image '{image_path}': {e}")
        raise


# =====================================================================
# STANDALONE EXECUTION (CLI usage)
# =====================================================================
if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python src/predict.py <path_to_image>")
        sys.exit(1)

    input_image_path = sys.argv[1]

    try:
        predict_image(input_image_path)
    except Exception as fatal_error:
        logger.critical(f"Fatal error during prediction: {fatal_error}")
        sys.exit(1)
