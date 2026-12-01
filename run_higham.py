"""Train the paper's network on its original 10-point dataset.

The default run is the architecture and learning rate from netbp.m:
layers [2, 2, 3, 2], fixed learning rate 0.05, one million stochastic steps.
Pass different layer sizes or a learning rate to change that setup.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from network import forward, higham_data, train

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def parse_layers(text: str) -> list[int]:
    layers = [int(piece) for piece in text.split(",") if piece.strip()]
    if len(layers) < 2:
        raise argparse.ArgumentTypeError("provide at least two layer sizes, such as 2,2,3,2")
    return layers


def save_cost(record, path: Path):
    figure, axis = plt.subplots(figsize=(6, 4))
    axis.semilogy(record["iterations"], record["cost"], color="tab:blue")
    axis.set_xlabel("Iteration")
    axis.set_ylabel("Cost")
    axis.set_title("Higham 10-point data")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_boundary(X, Y, record, path: Path):
    grid = np.linspace(0, 1, 200)
    xx, yy = np.meshgrid(grid, grid)
    points = np.vstack([xx.ravel(), yy.ravel()])
    output = forward(points, record["weights"], record["biases"])[-1]
    region = np.argmax(output, axis=0).reshape(xx.shape)

    figure, axis = plt.subplots(figsize=(5, 5))
    axis.contourf(xx, yy, region, levels=[-0.5, 0.5, 1.5], colors=["#f4e4c1", "#d6e4f0"], alpha=0.95)
    class_id = np.argmax(Y, axis=0)
    axis.scatter(X[0, class_id == 0], X[1, class_id == 0], c="black", marker="o", s=40, label="class 0", zorder=3)
    axis.scatter(X[0, class_id == 1], X[1, class_id == 1], c="black", marker="s", s=40, label="class 1", zorder=3)
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_xlabel("x1")
    axis.set_ylabel("x2")
    axis.set_title("Decision regions")
    axis.legend(loc="upper right")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Train on the Higham 10-point dataset.")
    parser.add_argument("--layers", type=parse_layers, default=[2, 2, 3, 2])
    parser.add_argument("--eta", type=float, default=0.05, help="fixed learning rate")
    parser.add_argument("--iterations", type=int, default=1_000_000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=5000)
    args = parser.parse_args()

    X, Y = higham_data()
    record = train(
        X,
        Y,
        args.layers,
        eta=args.eta,
        n_iter=args.iterations,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    RESULTS.mkdir(parents=True, exist_ok=True)
    save_cost(record, RESULTS / "higham_cost.png")
    save_boundary(X, Y, record, RESULTS / "higham_boundary.png")
    np.savez(
        RESULTS / "higham_run.npz",
        iterations=record["iterations"],
        cost=record["cost"],
        layers=np.array(args.layers),
        eta=args.eta,
        seconds=record["seconds"],
        accuracy=record["accuracy"],
    )

    print(f"layers:          {args.layers}")
    print(f"learning rate:   {args.eta}")
    print(f"iterations:      {args.iterations}")
    print(f"batch size:      {args.batch_size}")
    print(f"seed:            {args.seed}")
    correct = int(round(record["accuracy"] * X.shape[1]))
    print(f"training time:   {record['seconds']:.2f} s")
    print(f"initial cost:    {record['cost'][0]:.6f}")
    print(f"final cost:      {record['final_cost']:.6f}")
    print(f"accuracy:        {correct}/{X.shape[1]}")
    print(f"saved:           {RESULTS}")


if __name__ == "__main__":
    main()
