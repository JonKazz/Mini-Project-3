"""Sweep depth, width, and learning rate on a Fashion-MNIST subset.

The images are the Zalando set already saved by pull_fashion_mnist.py.
Each pixel is divided by 255. The subset is balanced: 200 training images
and 100 test images from each of the 10 classes. Updates use batches of 64,
the same mean-gradient step as train_bp.m.

Weights use a fan-in scale. The paper's 0.5 * randn draw is built for two
inputs and saturates a sigmoid on a 784-pixel image. One extra run keeps
that original scale for comparison.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from network import train

DATA = Path(__file__).resolve().parent / "data"
RESULTS = Path(__file__).resolve().parent / "results"
PER_CLASS_TRAIN = 200
PER_CLASS_TEST = 100
BATCH = 64
STEPS = 4_000
CHECK_EVERY = 100
SEED = 5000

ARCHITECTURES = [
    ("narrow", [784, 32, 10]),
    ("medium", [784, 64, 10]),
    ("wide", [784, 128, 10]),
    ("deep", [784, 64, 32, 10]),
]


def step_schedule(iteration: int) -> float:
    """2.0 for the first 1,000 steps, then 0.5."""
    return 2.0 if iteration < 1_000 else 0.5


RATES = [
    ("0.5", 0.5),
    ("1", 1.0),
    ("2", 2.0),
    ("2 then 0.5", step_schedule),
]


def subset(images, labels, per_class, rng):
    picks = []
    for cls in range(10):
        index = np.flatnonzero(labels == cls)
        picks.append(rng.choice(index, size=per_class, replace=False))
    chosen = np.concatenate(picks)
    X = images[chosen].reshape(len(chosen), -1).T.astype(float) / 255.0
    y = labels[chosen]
    Y = np.zeros((10, len(chosen)))
    Y[y, np.arange(len(chosen))] = 1.0
    return X, Y


def load():
    rng = np.random.default_rng(SEED)
    train_x, train_y = subset(
        np.load(DATA / "train_images.npy"),
        np.load(DATA / "train_labels.npy"),
        PER_CLASS_TRAIN,
        rng,
    )
    test_x, test_y = subset(
        np.load(DATA / "test_images.npy"),
        np.load(DATA / "test_labels.npy"),
        PER_CLASS_TEST,
        rng,
    )
    return train_x, train_y, test_x, test_y


def first_time(record, level):
    log = record["test_accuracy_log"]
    hits = np.flatnonzero(log >= level)
    if len(hits) == 0:
        return None
    return float(record["seconds_log"][hits[0]])


def run_sweep():
    X, Y, X_test, Y_test = load()
    jobs = [(name, layers, rate_name, eta, "fan_in") for name, layers in ARCHITECTURES for rate_name, eta in RATES]
    jobs.append(("medium", [784, 64, 10], "2", 2.0, "higham"))
    rows = []
    curves = []
    for name, layers, rate_name, eta, scale in jobs:
        record = train(
            X,
            Y,
            layers,
            eta=eta,
            n_iter=STEPS,
            batch_size=BATCH,
            seed=SEED,
            cost_every=CHECK_EVERY,
            scale=scale,
            X_test=X_test,
            Y_test=Y_test,
        )
        to_70 = first_time(record, 0.70)
        to_80 = first_time(record, 0.80)
        rate_label = rate_name if scale == "fan_in" else f"{rate_name}, paper init"
        row = {
            "architecture": name,
            "layers": " ".join(str(size) for size in layers),
            "learning_rate": rate_label,
            "scale": scale,
            "seconds": round(record["seconds"], 2),
            "steps": record["steps"],
            "train_accuracy": round(record["accuracy"], 4),
            "test_accuracy": round(record["test_accuracy"], 4),
            "final_cost": round(record["final_cost"], 2),
            "seconds_to_70": "" if to_70 is None else round(to_70, 3),
            "seconds_to_80": "" if to_80 is None else round(to_80, 3),
        }
        rows.append(row)
        curves.append((f"{name}, {rate_label}", record["seconds_log"], record["test_accuracy_log"]))
        reached = f"{to_70:.2f}s to 70%" if to_70 is not None else "never 70%"
        print(
            f"{name:8} {row['layers']:18} eta {rate_label:18} "
            f"test {record['test_accuracy']:.1%}  train {record['accuracy']:.1%}  "
            f"{record['seconds']:.2f}s  {reached}"
        )
    return rows, curves


def save_table(rows):
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "fashion_sweep.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def save_time_plot(rows):
    reached = [row for row in rows if row["seconds_to_70"] != ""]
    reached.sort(key=lambda row: float(row["seconds_to_70"]), reverse=True)
    labels = [f"{row['architecture']}, {row['learning_rate']}" for row in reached]
    seconds = [float(row["seconds_to_70"]) for row in reached]
    colors = ["#2a6f4e" if row["seconds_to_80"] != "" else "#d4a017" for row in reached]
    figure, axis = plt.subplots(figsize=(8, 6.5))
    axis.barh(labels, seconds, color=colors)
    axis.set_xlabel("Seconds to reach 70% test accuracy")
    axis.set_title("Green also reached 80%. Gold stopped below 80%.")
    figure.tight_layout()
    path = RESULTS / "fashion_time.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def save_curves(curves):
    figure, axis = plt.subplots(figsize=(7, 4.5))
    for label, seconds, scores in curves:
        if label.endswith("paper init") or label.endswith(", 2") or "then" in label:
            axis.plot(seconds, scores, label=label)
    axis.set_xlabel("Training time (seconds)")
    axis.set_ylabel("Test accuracy")
    axis.set_ylim(0, 1)
    axis.legend(fontsize=7, loc="lower right")
    axis.set_title("Fashion-MNIST test accuracy")
    figure.tight_layout()
    path = RESULTS / "fashion_curves.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def main():
    rows, curves = run_sweep()
    table = save_table(rows)
    plot = save_time_plot(rows)
    curves_path = save_curves(curves)
    ranked = sorted(rows, key=lambda row: row["test_accuracy"], reverse=True)
    best = ranked[0]
    fastest = min(
        (row for row in rows if row["seconds_to_70"] != ""),
        key=lambda row: float(row["seconds_to_70"]),
    )
    print()
    print(
        f"best test accuracy: {best['architecture']} {best['layers']} "
        f"at {best['learning_rate']} ({best['test_accuracy']:.1%} in {best['seconds']:.2f}s)"
    )
    print(
        f"fastest to 70%: {fastest['architecture']} {fastest['layers']} "
        f"at {fastest['learning_rate']} in {fastest['seconds_to_70']}s"
    )
    print(f"saved: {table}")
    print(f"saved: {plot}")
    print(f"saved: {curves_path}")


if __name__ == "__main__":
    main()
