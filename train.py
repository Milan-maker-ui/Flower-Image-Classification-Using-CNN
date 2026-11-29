import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

from data_preprocessing import download_and_extract
from model import IMAGE_SIZE, build_model

SEED = 42
BATCH_SIZE = 32
EPOCHS = 20

def plot_history(history, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    for metric, title in [("accuracy", "Model Accuracy"), ("loss", "Model Loss")]:
        plt.figure(figsize=(8, 5))
        plt.plot(history.history[metric], label=f"Training {metric}")
        val_key = f"val_{metric}"
        plt.plot(history.history[val_key], label=f"Validation {metric}")
        plt.title(title)
        plt.xlabel("Epoch")
        plt.ylabel(metric.capitalize())
        plt.legend()
        plt.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(output_dir / f"{metric}.png", dpi=150)
        plt.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="artifacts")
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(SEED)
    flower_dir = download_and_extract(args.data_dir)
    train_ds = tf.keras.utils.image_dataset_from_directory(
        flower_dir, validation_split=0.2, subset="training", seed=SEED,
        image_size=IMAGE_SIZE, batch_size=args.batch_size, label_mode="int"
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        flower_dir, validation_split=0.2, subset="validation", seed=SEED,
        image_size=IMAGE_SIZE, batch_size=args.batch_size, label_mode="int"
    )
    class_names = train_ds.class_names
    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000, seed=SEED).prefetch(autotune)
    val_ds = val_ds.cache().prefetch(autotune)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "class_names.json").write_text(json.dumps(class_names, indent=2))

    model = build_model(num_classes=len(class_names))
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(
            output_dir / "best_flower_model.keras", monitor="val_accuracy",
            save_best_only=True, mode="max"
        ),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
    ]
    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)
    plot_history(history, output_dir)

    best_model = tf.keras.models.load_model(output_dir / "best_flower_model.keras")
    y_true, y_pred = [], []
    for images, labels in val_ds:
        probabilities = best_model.predict(images, verbose=0)
        y_true.extend(labels.numpy().tolist())
        y_pred.extend(np.argmax(probabilities, axis=1).tolist())

    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
    (output_dir / "classification_report.json").write_text(json.dumps(report, indent=2))
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    fig, ax = plt.subplots(figsize=(8, 7))
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=35, colorbar=False)
    ax.set_title("Validation Confusion Matrix")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    loss, accuracy = best_model.evaluate(val_ds, verbose=0)
    metrics = {"validation_loss": float(loss), "validation_accuracy": float(accuracy),
               "class_names": class_names, "epochs_requested": args.epochs}
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f"Saved model and evaluation outputs to: {output_dir.resolve()}")

if __name__ == "__main__":
    main()
