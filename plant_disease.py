"""Audit data, train the original CNN, and classify leaf photos."""

import argparse
import json
import platform
from collections import Counter
from pathlib import Path

from dataset import split_dataset

ROOT = Path(__file__).resolve().parent
IMAGE_SIZE = (128, 128)
LEARNING_RATE = 1e-4


def read_image(path):
    """Decode an RGB JPEG and resize it to the model's input dimensions."""
    import tensorflow as tf

    image = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
    return tf.image.resize(image, IMAGE_SIZE, method="bilinear")


def batches(samples, batch_size, seed=None):
    """Stream images and keep evaluation in stable order."""
    import tensorflow as tf

    paths, labels = zip(*samples)
    dataset = tf.data.Dataset.from_tensor_slices(([str(path) for path in paths], list(labels)))
    if seed is not None:
        dataset = dataset.shuffle(len(samples), seed=seed)
    dataset = dataset.map(
        lambda path, label: (read_image(path), label), num_parallel_calls=tf.data.AUTOTUNE,
    )
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def build_model(num_classes):
    """Preserve the notebook's five convolution/pooling blocks and dense head."""
    from tensorflow import keras
    from tensorflow.keras import layers

    model = keras.Sequential([
        keras.Input(shape=(*IMAGE_SIZE, 3)),
        layers.Rescaling(1 / 255),
    ])
    for filters in (32, 64, 128, 256, 512):
        model.add(layers.Conv2D(filters, 3, padding="same", activation="relu"))
        model.add(layers.Conv2D(filters, 3, activation="relu"))
        model.add(layers.MaxPooling2D())
    model.add(layers.Dropout(0.25))
    model.add(layers.Flatten())
    model.add(layers.Dense(1500, activation="relu"))
    model.add(layers.Dropout(0.4))
    model.add(layers.Dense(num_classes, activation="softmax"))
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def classification_metrics(truth, predicted, names):
    """Report top-1 multiclass metrics and a matrix in class-index order."""
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

    indices = list(range(len(names)))
    report = classification_report(
        truth, predicted, labels=indices, zero_division=0, output_dict=True,
    )
    return {
        "accuracy": float(accuracy_score(truth, predicted)),
        "macro": report["macro avg"],
        "weighted": report["weighted avg"],
        "per_class": {name: report[str(index)] for index, name in enumerate(names)},
        "confusion_matrix": confusion_matrix(truth, predicted, labels=indices).tolist(),
    }


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def plot_history(history, output):
    """Save presentation-style curves from recorded, rather than fixed, epochs."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = range(1, len(history["accuracy"]) + 1)
    for metric in ("accuracy", "loss"):
        title = metric.capitalize()
        fig, ax = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
        ax.plot(epochs, history[metric], "o-", color="#2e7d32", label=f"Training {title}")
        ax.plot(epochs, history[f"val_{metric}"], "o-", color="#ef6c00",
                label=f"Validation {title}")
        ax.set(xlabel="Epoch", ylabel=title, xticks=list(epochs))
        ax.grid(color="#dddddd")
        if metric == "accuracy":
            index = max(range(len(epochs)), key=history["val_accuracy"].__getitem__)
            ax.axvline(epochs[index], color="gray", linestyle="--", linewidth=1)
        ax.legend()
        fig.savefig(output / f"fig_{metric}.png", dpi=200)
        plt.close(fig)


def train(dataset, output, seed=42, epochs=10, batch_size=32):
    """Train, select by validation loss, reload, and report held-out metrics."""
    import keras
    import numpy as np
    import sklearn
    import tensorflow as tf

    if output.exists():
        raise ValueError(f"Run directory already exists: {output}")
    keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    names, splits, audit = split_dataset(dataset, seed)
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = output / "trained_model.keras"

    model = build_model(len(names))
    history = model.fit(
        batches(splits["train"], batch_size, seed=seed),
        validation_data=batches(splits["validation"], batch_size),
        epochs=epochs,
        callbacks=[
            keras.callbacks.TerminateOnNaN(),
            keras.callbacks.ModelCheckpoint(str(checkpoint), monitor="val_loss",
                                            save_best_only=True),
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=5),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=3),
        ],
    ).history
    finite_history = all(np.isfinite(values).all() for values in history.values())
    if not checkpoint.is_file() or not finite_history:
        raise RuntimeError("Training failed to produce a finite validation checkpoint.")
    history = {name: [float(value) for value in values] for name, values in history.items()}
    write_json(output / "training_hist.json", history)
    write_json(output / "metadata.json", {
        "class_names": names,
        "image_size": list(IMAGE_SIZE),
        "image_format": "RGB JPEG",
        "resize": "TensorFlow bilinear",
        "pixel_scaling": "1/255 inside model",
        "seed": seed,
        "epochs_requested": epochs,
        "selected_epoch": int(np.argmin(history["val_loss"])) + 1,
        "batch_size": batch_size,
        "initial_learning_rate": LEARNING_RATE,
        "versions": {
            "python": platform.python_version(),
            "tensorflow": tf.__version__,
            "keras": keras.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "dataset": audit,
    })

    selected = keras.models.load_model(checkpoint, compile=False)
    truth, predictions = [], []
    for images, labels in batches(splits["test"], batch_size):
        truth.extend(labels.numpy())
        scores = selected(images, training=False).numpy()
        if not np.isfinite(scores).all():
            raise RuntimeError("Checkpoint produced non-finite scores.")
        predictions.extend(scores.argmax(axis=1))

    majority = Counter(label for _, label in splits["train"]).most_common(1)[0][0]
    cnn = classification_metrics(truth, predictions, names)
    baseline = classification_metrics(truth, [majority] * len(truth), names)
    difference = cnn["macro"]["f1-score"] - baseline["macro"]["f1-score"]
    write_json(output / "test_metrics.json", {
        "class_names": names,
        "cnn": cnn,
        "majority_baseline_class": names[majority],
        "majority_baseline": baseline,
        "cnn_minus_baseline_macro_f1": difference,
    })
    plot_history(history, output)
    return {
        "cnn_accuracy": cnn["accuracy"],
        "cnn_macro_f1": cnn["macro"]["f1-score"],
        "baseline_macro_f1": baseline["macro"]["f1-score"],
        "macro_f1_difference": difference,
    }


def predict_image(image_path, model_path, *, legacy=False):
    """Classify a JPEG using run metadata or the original H5 preprocessing."""
    import tensorflow as tf
    from tensorflow import keras

    if legacy:
        names = json.loads((ROOT / "legacy_classes.json").read_text(encoding="utf-8"))
        image = keras.utils.img_to_array(
            keras.utils.load_img(image_path, target_size=IMAGE_SIZE, interpolation="nearest")
        )
    else:
        metadata = model_path.parent / "metadata.json"
        names = json.loads(metadata.read_text(encoding="utf-8"))["class_names"]
        image = read_image(str(image_path))

    model = keras.models.load_model(model_path, compile=False)
    if model.input_shape[1:] != (*IMAGE_SIZE, 3) or model.output_shape[-1] != len(names):
        raise ValueError("Model shape is incompatible with its input or class metadata.")
    scores = model(tf.expand_dims(image, 0), training=False)[0]
    tf.debugging.assert_all_finite(scores, "Checkpoint produced non-finite scores.")
    index = int(tf.argmax(scores))
    return {"class_name": names[index], "score": float(scores[index])}


def positive_int(value):
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("audit", help="Inventory and partition the dataset.")
    training = commands.add_parser("train", help="Train and evaluate the CNN.")
    for command in (audit, training):
        command.add_argument("--dataset", type=Path, default=ROOT / "Plant_Disease_Dataset")
        command.add_argument("--seed", type=int, default=42)
    training.add_argument("--output", type=Path, required=True)
    training.add_argument("--epochs", type=positive_int, default=10)
    training.add_argument("--batch-size", type=positive_int, default=32)
    prediction = commands.add_parser("predict", help="Classify one image.")
    prediction.add_argument("image", type=Path)
    prediction.add_argument("--model", type=Path, required=True)
    prediction.add_argument("--legacy", action="store_true")

    args = parser.parse_args()
    try:
        if args.command == "predict":
            result = predict_image(args.image, args.model, legacy=args.legacy)
        else:
            if not 0 <= args.seed < 2**32:
                raise ValueError("Seed must be an unsigned 32-bit integer.")
            if args.command == "audit":
                _, _, result = split_dataset(args.dataset, args.seed)
            else:
                result = train(args.dataset, args.output, args.seed, args.epochs, args.batch_size)
    except ModuleNotFoundError as error:
        parser.exit(1, f"Missing dependency {error.name}. Install requirements.txt.\n")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
