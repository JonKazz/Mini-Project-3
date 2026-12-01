"""Sweep depth, width, and learning rate on the Higham 10-point data.

Each run stops when every training point is classified correctly, or at
MAX_ITER. The comparison is training time against that perfect fit.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from network import higham_data, train

RESULTS = Path(__file__).resolve().parent / "results"
MAX_ITER = 500_000
CHECK_EVERY = 5_000
SEED = 5000

ARCHITECTURES = [
    ("narrow", [2, 2, 2]),
    ("paper", [2, 2, 3, 2]),
    ("medium", [2, 8, 8, 2]),
    ("wide", [2, 20, 2]),
    ("deep", [2, 4, 4, 4, 2]),
]


def step_schedule(iteration: int) -> float:
    """0.2 for the first 50,000 steps, then 0.02."""
    return 0.2 if iteration < 50_000 else 0.02


RATES = [
    ("0.01", 0.01),
    ("0.05", 0.05),
    ("0.5", 0.5),
    ("0.2 then 0.02", step_schedule),
]


def run_sweep():
    X, Y = higham_data()
    rows = []
    for name, layers in ARCHITECTURES:
        for rate_name, eta in RATES:
            record = train(
                X,
                Y,
                layers,
                eta=eta,
                n_iter=MAX_ITER,
                seed=SEED,
                cost_every=CHECK_EVERY,
                target_accuracy=1.0,
            )
            solved = record["accuracy"] >= 1.0
            row = {
                "architecture": name,
                "layers": " ".join(str(size) for size in layers),
                "learning_rate": rate_name,
                "seconds": round(record["seconds"], 2),
                "steps": record["steps"],
                "final_cost": record["final_cost"],
                "accuracy": record["accuracy"],
                "solved": solved,
            }
            rows.append(row)
            status = "10/10" if solved else f"{record['accuracy']:.0%}"
            print(
                f"{name:8} {row['layers']:16} eta {rate_name:14} "
                f"{status:6} {row['seconds']:7.2f}s  cost {row['final_cost']:.4f}"
            )
    return rows


def save_table(rows):
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "higham_sweep.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def save_plot(rows):
    labels = [f"{row['architecture']}, {row['learning_rate']}" for row in rows]
    seconds = [row["seconds"] for row in rows]
    colors = ["#2a6f4e" if row["solved"] else "#a33b3b" for row in rows]
    order = np.argsort(seconds)
    labels = [labels[i] for i in order]
    seconds = [seconds[i] for i in order]
    colors = [colors[i] for i in order]

    figure, axis = plt.subplots(figsize=(8, 6))
    axis.barh(labels, seconds, color=colors)
    axis.set_xlabel("Training time (seconds)")
    axis.set_title("Time until all 10 points are classified")
    figure.tight_layout()
    path = RESULTS / "higham_sweep.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def main():
    rows = run_sweep()
    table = save_table(rows)
    plot = save_plot(rows)
    solved = [row for row in rows if row["solved"]]
    solved.sort(key=lambda row: row["seconds"])
    print()
    if solved:
        best = solved[0]
        print(
            f"fastest perfect fit: {best['architecture']} {best['layers']} "
            f"at {best['learning_rate']} in {best['seconds']:.2f}s"
        )
    print(f"saved: {table}")
    print(f"saved: {plot}")


if __name__ == "__main__":
    main()
