"""Fit a new slot classifier on frozen statistical representations (Section 5.5)."""
import argparse
import json
from pathlib import Path

import numpy as np

from .config import Config
from .data import iter_batches, load_npz
from .train import configure_tensorflow, file_sha256


def probe(run, fit, test, epochs=5):
    run = Path(run)
    config = Config.load(run / "config.json")
    if not config.uses_private_heads or epochs < 1:
        raise ValueError("The probe requires a MADP checkpoint and positive epochs")
    if file_sha256(fit) == file_sha256(test):
        raise ValueError("Probe training and evaluation require separate data")
    tf = configure_tensorflow(config.seed)
    from .models import build_model
    from .layers import MLP
    from .adversarial import classification_loss
    model = build_model(config)
    train_data = load_npz(fit, config)
    model(next(iter_batches(train_data, config.batch_size)))
    model.load_weights(run / "best.weights.h5")
    model.trainable = False

    def features(arrays):
        z = np.concatenate([model.encode_statistics(b["x_stat"]).numpy()
                            for b in iter_batches(arrays, config.batch_size)])
        return {"z": z, "label": arrays["position"]}

    dataset = features(train_data)
    decoder = MLP((512, 256, 128), output_dim=config.num_positions, name="probe")
    optimizer = tf.keras.optimizers.Adam(config.learning_rate)
    for epoch in range(epochs):
        for b in iter_batches(dataset, config.batch_size, shuffle=True, seed=config.seed + epoch):
            with tf.GradientTape() as tape:
                loss = classification_loss(decoder(b["z"], training=True), b["label"])
            optimizer.apply_gradients(zip(tape.gradient(loss, decoder.trainable_variables),
                                          decoder.trainable_variables))
    heldout = features(load_npz(test, config))
    logits = np.concatenate([decoder(b["z"]).numpy() for b in iter_batches(heldout, config.batch_size)])
    y = heldout["label"]
    counts = np.bincount(y, minlength=config.num_positions)
    p = counts[counts > 0] / len(y)
    entropy = float(-np.dot(p, np.log(p)))
    ce = float(classification_loss(logits, y))
    return dict(count=len(y), slot_counts=counts.tolist(), majority_accuracy=float(p.max()),
                accuracy=float(np.mean(logits.argmax(1) == y)), entropy_nats=entropy,
                cross_entropy_nats=ce, empirical_lower_bound_nats=entropy - ce,
                mean_min_slot_probability=float(tf.reduce_mean(tf.reduce_min(tf.nn.softmax(logits), axis=1))),
                fit_sha256=file_sha256(fit), test_sha256=file_sha256(test),
                synthetic=any((Path(x).parent / "SYNTHETIC_DATA.json").exists() for x in (fit, test)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "fit", "test", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    report = probe(args.run, args.fit, args.test, args.epochs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
