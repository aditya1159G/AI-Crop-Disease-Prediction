"""
model.py
=====================================================================
Model architecture definition for the AI Crop Disease Prediction
System.

Builds a transfer-learning classifier on top of MobileNetV2
(pretrained on ImageNet), suitable for fine-tuning on the PlantVillage
dataset (~20k images, 38 classes).

Exposes a single public function:
    build_model(num_classes) -> tf.keras.Model (compiled)
=====================================================================
"""

import logging

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers

# ---------------------------------------------------------------------
# Logging setup (module-level, reuses root config if already configured
# elsewhere in the project, e.g. by preprocess.py)
# ---------------------------------------------------------------------
logger = logging.getLogger("model")
logger.setLevel(logging.INFO)
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logger.addHandler(handler)


# ---------------------------------------------------------------------
# Configuration constants for the model architecture
# ---------------------------------------------------------------------
INPUT_SHAPE = (224, 224, 3)   # Matches preprocess.py's IMAGE_SIZE (224x224) + RGB channels
DROPOUT_RATE = 0.3
DENSE_UNITS = 256
LEARNING_RATE = 0.0001


def build_model(num_classes: int) -> tf.keras.Model:
    """
    Builds and compiles a MobileNetV2-based transfer learning model
    for multi-class crop disease classification.

    Architecture:
        MobileNetV2 (frozen, ImageNet weights, include_top=False)
            -> GlobalAveragePooling2D
            -> Dropout(0.3)
            -> Dense(256, relu)
            -> Dense(num_classes, softmax)

    Args:
        num_classes (int): Number of output disease classes.
            Must match the number of classes detected by preprocess.py.

    Returns:
        tf.keras.Model: A compiled Keras model, ready for training.

    Raises:
        ValueError: If num_classes is not a positive integer.
        RuntimeError: If the base MobileNetV2 model fails to load
            (e.g. missing internet access for pretrained weights, or
            a corrupted weights cache).
    """
    # -------------------------------------------------------------
    # Input validation
    # -------------------------------------------------------------
    if not isinstance(num_classes, int) or num_classes <= 0:
        logger.error(f"Invalid num_classes provided: {num_classes}")
        raise ValueError(
            f"num_classes must be a positive integer, got: {num_classes}"
        )

    logger.info("Building MobileNetV2-based transfer learning model...")
    logger.info(f"Input shape: {INPUT_SHAPE} | Num classes: {num_classes}")

    # -------------------------------------------------------------
    # Load MobileNetV2 base model, pretrained on ImageNet.
    # include_top=False strips the original 1000-class ImageNet
    # classification head so we can attach our own custom head.
    # -------------------------------------------------------------
    try:
        base_model = tf.keras.applications.MobileNetV2(
            input_shape=INPUT_SHAPE,
            include_top=False,
            weights="imagenet",
        )
    except Exception as e:
        logger.exception(f"Failed to load MobileNetV2 base model: {e}")
        raise RuntimeError(
            "Could not initialize MobileNetV2 with ImageNet weights. "
            "Check internet connectivity or the local Keras weights cache."
        ) from e

    # -------------------------------------------------------------
    # Freeze the base model so its ImageNet-pretrained weights are
    # NOT updated during initial training. Only the custom head
    # (added below) will be trained. This preserves the general
    # visual features learned from ImageNet and speeds up training
    # while avoiding overfitting on a comparatively small dataset
    # (~20k images).
    # -------------------------------------------------------------
    base_model.trainable = False
    logger.info(
        f"Base model frozen. Trainable layers: "
        f"{sum(1 for l in base_model.layers if l.trainable)} / {len(base_model.layers)}"
    )

    # -------------------------------------------------------------
    # Build the full model by attaching a custom classification head
    # on top of the frozen MobileNetV2 feature extractor.
    # -------------------------------------------------------------
    inputs = tf.keras.Input(shape=INPUT_SHAPE, name="input_image")

    # Feature extraction backbone. training=False ensures BatchNorm
    # layers inside MobileNetV2 run in inference mode even during
    # model.fit(), which is the correct behavior when the base is frozen.
    x = base_model(inputs, training=False)

    # Condenses each feature map to a single value per channel,
    # replacing a Flatten + large Dense layer combo — fewer
    # parameters, less overfitting risk.
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)

    # Regularization: randomly drops 30% of activations during
    # training to reduce overfitting on the custom head.
    x = layers.Dropout(DROPOUT_RATE, name="dropout")(x)

    # Custom dense layer to learn task-specific combinations of the
    # pretrained features before final classification.
    x = layers.Dense(DENSE_UNITS, activation="relu", name="dense_256")(x)

    # Final classification layer: one probability per disease class,
    # softmax ensures outputs sum to 1 (multi-class probability
    # distribution).
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="crop_disease_mobilenetv2")

    # -------------------------------------------------------------
    # Compile the model.
    #   - Adam optimizer with a low learning rate (1e-4), suitable
    #     for fine-tuning on top of a frozen pretrained backbone.
    #   - categorical_crossentropy assumes one-hot encoded labels.
    #   - accuracy metric for straightforward training/validation
    #     monitoring.
    # -------------------------------------------------------------
    try:
        model.compile(
            optimizer=optimizers.Adam(learning_rate=LEARNING_RATE),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
    except Exception as e:
        logger.exception(f"Model compilation failed: {e}")
        raise RuntimeError("Failed to compile the model.") from e

    logger.info("Model built and compiled successfully.")
    logger.info(f"Total parameters: {model.count_params():,}")
    trainable_params = sum(
        tf.keras.backend.count_params(w) for w in model.trainable_weights
    )
    logger.info(f"Trainable parameters: {trainable_params:,}")

    return model
