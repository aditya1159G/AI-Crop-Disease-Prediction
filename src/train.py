"""
train.py
=====================================================================
Training orchestration script for the AI Crop Disease Prediction
System.

Wires together the existing preprocessing pipeline (src/preprocess.py)
and model architecture (src/model.py) to:
    1. Load and preprocess the PlantVillage dataset
    2. Automatically determine the number of classes
    3. Build and compile the MobileNetV2 transfer-learning model
    4. Train with EarlyStopping / ModelCheckpoint / ReduceLROnPlateau
    5. Save the best and final model checkpoints
    6. Plot and save training/validation accuracy & loss curves
    7. Evaluate the trained model on the held-out test set

This script does NOT modify preprocess.py or model.py — it only
imports and orchestrates them.

Usage:
    python src/train.py
=====================================================================
"""

import logging
import sys
from pathlib import Path

import tensorflow as tf
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend, safe for headless/server training
import matplotlib.pyplot as plt

from model import build_model
from preprocess import DataPreprocessor, Config


# =====================================================================
# LOGGING CONFIGURATION
# =====================================================================
LOG_DIR = Path("logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger("train")
logger.setLevel(logging.INFO)

if not logger.handlers:
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(LOG_DIR / "train.log")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)


# =====================================================================
# TRAINING CONFIGURATION
# =====================================================================
EPOCHS = 20
BATCH_SIZE = 32  # NOTE: batching is already applied inside preprocess.py's
                  # DataPreprocessor (Config.BATCH_SIZE). Declared here only
                  # for visibility/documentation of the training configuration.

MODELS_DIR = Path("models")
OUTPUTS_DIR = Path("outputs")

BEST_MODEL_PATH = MODELS_DIR / "best_model.keras"
FINAL_MODEL_PATH = MODELS_DIR / "final_model.keras"
TRAINING_CURVES_PATH = OUTPUTS_DIR / "training_curves.png"


def create_required_directories() -> None:
    """
    Ensures the output directories required for saving models and
    training artifacts exist before training starts.
    """
    try:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        logger.info(f"Verified output directories: '{MODELS_DIR}/', '{OUTPUTS_DIR}/'")
    except Exception as e:
        logger.exception(f"Failed to create required directories: {e}")
        raise


def one_hot_encode_labels(dataset: tf.data.Dataset, num_classes: int) -> tf.data.Dataset:
    """
    Converts integer class labels produced by the preprocessing
    pipeline into one-hot encoded vectors, as required by the model's
    categorical_crossentropy loss function.

    Args:
        dataset (tf.data.Dataset): Batched (image, integer_label) dataset.
        num_classes (int): Total number of classes for one-hot encoding.

    Returns:
        tf.data.Dataset: Dataset yielding (image, one_hot_label) batches.
    """
    return dataset.map(
        lambda images, labels: (images, tf.one_hot(labels, depth=num_classes)),
        num_parallel_calls=tf.data.AUTOTUNE,
    )


def get_callbacks() -> list:
    """
    Builds the list of Keras callbacks used during training:
        - EarlyStopping: halts training if validation loss stops
          improving, restoring the best-performing weights.
        - ModelCheckpoint: persists the best model (by validation loss)
          to disk during training.
        - ReduceLROnPlateau: reduces the learning rate when validation
          loss plateaus, allowing finer convergence.

    Returns:
        list: Configured Keras callback instances.
    """
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1,
    )

    model_checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=str(BEST_MODEL_PATH),
        monitor="val_loss",
        save_best_only=True,
        verbose=1,
    )

    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=3,
        verbose=1,
    )

    return [early_stopping, model_checkpoint, reduce_lr]


def plot_training_curves(history: tf.keras.callbacks.History) -> None:
    """
    Plots training/validation accuracy and loss curves side by side
    and saves the resulting figure to disk.

    Args:
        history (tf.keras.callbacks.History): Object returned by
            model.fit(), containing per-epoch metrics.
    """
    try:
        history_dict = history.history

        required_keys = ["accuracy", "val_accuracy", "loss", "val_loss"]
        missing_keys = [k for k in required_keys if k not in history_dict]
        if missing_keys:
            logger.warning(
                f"Missing expected history keys for plotting: {missing_keys}. "
                f"Plot may be incomplete."
            )

        epochs_range = range(1, len(history_dict.get("loss", [])) + 1)

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # ---- Accuracy subplot ----
        if "accuracy" in history_dict and "val_accuracy" in history_dict:
            axes[0].plot(epochs_range, history_dict["accuracy"], label="Train Accuracy", marker="o")
            axes[0].plot(epochs_range, history_dict["val_accuracy"], label="Validation Accuracy", marker="o")
            axes[0].set_title("Training vs Validation Accuracy")
            axes[0].set_xlabel("Epoch")
            axes[0].set_ylabel("Accuracy")
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)

        # ---- Loss subplot ----
        if "loss" in history_dict and "val_loss" in history_dict:
            axes[1].plot(epochs_range, history_dict["loss"], label="Train Loss", marker="o")
            axes[1].plot(epochs_range, history_dict["val_loss"], label="Validation Loss", marker="o")
            axes[1].set_title("Training vs Validation Loss")
            axes[1].set_xlabel("Epoch")
            axes[1].set_ylabel("Loss")
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)

        fig.tight_layout()
        fig.savefig(TRAINING_CURVES_PATH, dpi=150)
        plt.close(fig)

        logger.info(f"Training curves saved to: {TRAINING_CURVES_PATH}")

    except Exception as e:
        logger.exception(f"Failed to plot/save training curves: {e}")
        # Plotting failure should not crash the whole training run,
        # since the model has already been trained and saved by this point.


def evaluate_model(model: tf.keras.Model, test_ds: tf.data.Dataset) -> None:
    """
    Evaluates the trained model on the held-out test dataset and
    prints the resulting loss and accuracy.

    Args:
        model (tf.keras.Model): The trained Keras model.
        test_ds (tf.data.Dataset): One-hot encoded test dataset.
    """
    try:
        logger.info("Evaluating model on test dataset...")
        test_loss, test_accuracy = model.evaluate(test_ds, verbose=1)

        logger.info(f"Test Accuracy: {test_accuracy:.4f}")
        logger.info(f"Test Loss: {test_loss:.4f}")

        print(f"\nTest Accuracy: {test_accuracy:.4f}")
        print(f"Test Loss: {test_loss:.4f}")

    except Exception as e:
        logger.exception(f"Model evaluation on test dataset failed: {e}")
        raise


def main() -> None:
    """
    Orchestrates the full training pipeline end-to-end.
    """
    logger.info("=" * 70)
    logger.info("Starting AI Crop Disease Prediction — Training Pipeline")
    logger.info("=" * 70)

    try:
        # -----------------------------------------------------------
        # STEP 1: Prepare output directories
        # -----------------------------------------------------------
        create_required_directories()

        # -----------------------------------------------------------
        # STEP 2: Load preprocessed datasets via preprocess.py
        # -----------------------------------------------------------
        logger.info("Running preprocessing pipeline...")
        preprocessor = DataPreprocessor(dataset_dir=Config.DATASET_DIR)
        train_ds, val_ds, test_ds, class_names = preprocessor.run()

        # -----------------------------------------------------------
        # STEP 3: Automatically determine number of classes
        # -----------------------------------------------------------
        num_classes = len(class_names)
        logger.info(f"Number of classes detected automatically: {num_classes}")

        # -----------------------------------------------------------
        # STEP 4: Convert integer labels to one-hot vectors, since
        # model.py compiles with categorical_crossentropy which
        # expects one-hot encoded targets.
        # -----------------------------------------------------------
        train_ds = one_hot_encode_labels(train_ds, num_classes)
        val_ds = one_hot_encode_labels(val_ds, num_classes)
        test_ds = one_hot_encode_labels(test_ds, num_classes)

        # -----------------------------------------------------------
        # STEP 5: Build and compile the model via model.py
        # -----------------------------------------------------------
        logger.info("Building model...")
        model = build_model(num_classes)
        model.summary(print_fn=lambda line: logger.info(line))

        # -----------------------------------------------------------
        # STEP 6: Train the model
        # -----------------------------------------------------------
        logger.info(f"Starting training for {EPOCHS} epochs (batch size={BATCH_SIZE})...")
        callbacks = get_callbacks()

        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=EPOCHS,
            callbacks=callbacks,
            verbose=1,
        )

        # -----------------------------------------------------------
        # STEP 7: Save the final trained model
        # -----------------------------------------------------------
        model.save(FINAL_MODEL_PATH)
        logger.info(f"Final model saved to: {FINAL_MODEL_PATH}")
        logger.info(f"Best model (during training) saved to: {BEST_MODEL_PATH}")

        # -----------------------------------------------------------
        # STEP 8: Plot and save training/validation curves
        # -----------------------------------------------------------
        plot_training_curves(history)

        # -----------------------------------------------------------
        # STEP 9: Evaluate on the test dataset
        # -----------------------------------------------------------
        evaluate_model(model, test_ds)

        logger.info("=" * 70)
        logger.info("Training pipeline completed successfully.")
        logger.info("=" * 70)

    except Exception as e:
        logger.critical(f"Training pipeline failed: {e}")
        raise


if __name__ == "__main__":
    try:
        main()
    except Exception as fatal_error:
        logger.critical(f"Fatal error during training execution: {fatal_error}")
        sys.exit(1)
