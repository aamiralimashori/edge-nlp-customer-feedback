"""Local review sentiment demo. The IMDb vocabulary reserves 0, 1 and 2."""
import argparse
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

VOCAB = 5000
LENGTH = 200
ARTIFACTS = Path(__file__).resolve().parent / "artifacts"


def encode(text, index):
    words = re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", text.lower())
    if not words:
        raise ValueError("Enter a review containing words")
    sequence = [1]  # IMDb start marker
    for word in words:
        rank = index.get(word)
        sequence.append(rank + 3 if rank is not None and 0 < rank + 3 < VOCAB else 2)
    sequence = sequence[-LENGTH:]
    return [0] * (LENGTH - len(sequence)) + sequence


def build(keras):
    layers = keras.layers
    model = keras.Sequential([
        keras.Input(shape=(LENGTH,), dtype="int32"),
        layers.Embedding(VOCAB, 128),
        layers.Conv1D(64, 5, activation="relu"),
        layers.MaxPooling1D(pool_size=4),
        layers.LSTM(64),
        layers.Dense(64, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def smoke(keras, np):
    model = build(keras)
    index = {"good": 5, "bad": 9}
    x = np.array([encode(word, index) for word in index], dtype="int32")
    model.train_on_batch(x, np.array([[1.0], [0.0]], dtype="float32"))
    before = keras.ops.convert_to_numpy(model(x, training=False))
    with TemporaryDirectory() as folder:
        path = Path(folder) / "check.keras"
        model.save(path)
        loaded = keras.models.load_model(path, compile=False)
        after = keras.ops.convert_to_numpy(loaded(x, training=False))
    if after.shape != (2, 1) or not np.isfinite(after).all():
        raise RuntimeError("Unexpected output from the saved classifier")
    np.testing.assert_allclose(before, after, atol=1e-6)
    print("Training step and model round trip passed.")


def train(keras, limit, epochs):
    imdb = keras.datasets.imdb
    (train_x, train_y), (test_x, test_y) = imdb.load_data(num_words=VOCAB)
    pad = keras.utils.pad_sequences
    x = pad(train_x[:limit], maxlen=LENGTH)
    x_test = pad(test_x[:limit], maxlen=LENGTH)
    model = build(keras)
    model.fit(x, train_y[:limit], batch_size=64, epochs=epochs, validation_split=0.2)
    _, accuracy = model.evaluate(x_test, test_y[:limit], verbose=0)
    print(f"IMDb test accuracy on {len(x_test)} reviews: {accuracy:.3f}")
    words = {word: n for word, n in imdb.get_word_index().items() if n + 3 < VOCAB}
    ARTIFACTS.mkdir(exist_ok=True)
    model.save(ARTIFACTS / "model.keras")
    (ARTIFACTS / "index.json").write_text(json.dumps(words), encoding="utf-8")


def predict(keras, np, text):
    index = json.loads((ARTIFACTS / "index.json").read_text(encoding="utf-8"))
    x = np.array([encode(text, index)], dtype="int32")
    model = keras.models.load_model(ARTIFACTS / "model.keras", compile=False)
    score = float(keras.ops.convert_to_numpy(model(x, training=False))[0, 0])
    label = "positive" if score >= 0.5 else "negative"
    print(f"{label} (positive-class score {score:.3f})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--smoke", action="store_true")
    action.add_argument("--train", action="store_true")
    action.add_argument("--predict", metavar="TEXT")
    parser.add_argument("--limit", type=int, help="Maximum examples per split")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--backend", choices=("tensorflow", "jax"),
                        help="Override the Keras backend for this run")
    args = parser.parse_args()
    if args.epochs < 1 or (args.limit is not None and args.limit < 10):
        parser.error("Use at least one epoch and at least ten samples per split")
    if args.predict is not None and not all(
        (ARTIFACTS / name).is_file() for name in ("index.json", "model.keras")
    ):
        parser.error("Run --train first to save the model and vocabulary")
    if args.backend:
        os.environ["KERAS_BACKEND"] = args.backend
    import numpy as np
    import keras

    keras.utils.set_random_seed(42)
    if args.smoke:
        smoke(keras, np)
    elif args.train:
        train(keras, args.limit, args.epochs)
    else:
        try:
            predict(keras, np, args.predict)
        except ValueError as exc:
            parser.error(str(exc))


if __name__ == "__main__":
    main()
