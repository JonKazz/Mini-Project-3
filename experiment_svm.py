"""Reproduce the Fashion-MNIST SVM comparison and save its two-panel figure.

Run pull_fashion_mnist.py first if the dataset arrays are missing. The figure
uses the saved neural-network sweep as the comparison point.
"""

from __future__ import annotations

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np
from sklearn.decomposition import PCA
from sklearn.svm import LinearSVC, SVC

from experiment_fashion import RESULTS, SEED, load
from pull_fashion_mnist import CLASS_NAMES


def plot_accuracy(axis, rows, neural_accuracy):
    labels = [f"{row['model']}, C={row['C']}" for row in rows] + ["Best network"]
    scores = [float(row["test_accuracy"]) for row in rows] + [neural_accuracy]
    colors = ["#3a6f94"] * len(rows) + ["#9c531f"]
    positions = np.arange(len(labels))
    axis.scatter(scores, positions, c=colors, s=32, zorder=3)
    for score, position in zip(scores, positions):
        axis.annotate(f"{score:.1%}", (score, position), xytext=(6, 0),
                      textcoords="offset points", va="center", fontsize=9)
    axis.set(yticks=positions, yticklabels=labels, title="(a) Test accuracy")
    axis.set_xlim(min(scores) - 0.018, max(scores) + 0.036)
    axis.set_ylim(len(labels) - 0.45, -0.55)
    axis.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    axis.tick_params(axis="y", length=0)
    axis.set_axisbelow(True)
    axis.grid(axis="x", color="#dddddd")
    axis.spines[["top", "right", "left"]].set_visible(False)


def plot_decision_slice(axis, model, train_x):
    pca = PCA(n_components=2, svd_solver="randomized", random_state=SEED)
    projected = pca.fit_transform(train_x)
    low, high = np.percentile(projected, [2, 98], axis=0)
    x_grid, y_grid = np.meshgrid(
        np.linspace(low[0], high[0], 120), np.linspace(low[1], high[1], 120)
    )
    coordinates = np.column_stack((x_grid.ravel(), y_grid.ravel()))
    # Inverse transformation holds the remaining PCA coordinates at zero.
    predictions = model.predict(pca.inverse_transform(coordinates))
    labels, region_ids = np.unique(predictions, return_inverse=True)
    palette = plt.get_cmap("tab10")(labels)
    axis.pcolormesh(x_grid, y_grid, region_ids.reshape(x_grid.shape),
                    cmap=ListedColormap(palette), shading="nearest", rasterized=True)
    axis.set(xlabel="First principal component", ylabel="Second principal component",
             title="(b) RBF SVM, C=10")
    return [Patch(facecolor=color, label=CLASS_NAMES[label])
            for label, color in zip(labels, palette)]


def main():
    X, Y, X_test, Y_test = load()
    train_x, test_x = X.T, X_test.T
    train_y, test_y = Y.argmax(axis=0), Y_test.argmax(axis=0)
    scale_gamma = 1 / (train_x.shape[1] * train_x.var())
    tuned_rbf = SVC(C=10, kernel="rbf", gamma="scale")
    models = [
        ("Linear SVM", LinearSVC(C=1, dual=False, random_state=SEED), ""),
        ("Linear SVM", LinearSVC(C=10, dual=False, random_state=SEED), ""),
        ("RBF SVM", SVC(C=1, kernel="rbf", gamma="scale"), scale_gamma),
        ("RBF SVM", tuned_rbf, scale_gamma),
    ]
    rows = []
    for name, model, gamma in models:
        model.fit(train_x, train_y)
        score = model.score(test_x, test_y)
        rows.append({"model": name, "C": model.C, "gamma": gamma, "test_accuracy": score})
        print(f"{name}, C={model.C}: {score:.1%}")

    with (RESULTS / "fashion_sweep.csv").open(newline="") as handle:
        neural_accuracy = max(float(row["test_accuracy"]) for row in csv.DictReader(handle))
    with (RESULTS / "svm_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    figure, (accuracy_axis, decision_axis) = plt.subplots(
        1, 2, figsize=(6.5, 2.85), gridspec_kw={"width_ratios": [1, 1.1]}
    )
    figure.subplots_adjust(left=0.22, right=0.98, bottom=0.29, top=0.87, wspace=0.49)
    plot_accuracy(accuracy_axis, rows, neural_accuracy)
    region_legend = plot_decision_slice(decision_axis, tuned_rbf, train_x)
    figure.legend(handles=region_legend, loc="lower center", ncols=5,
                  frameon=False, fontsize=8, handletextpad=0.45, columnspacing=0.9)
    figure.savefig(RESULTS / "svm_comparison.png", dpi=300)
    plt.close(figure)


if __name__ == "__main__":
    main()
