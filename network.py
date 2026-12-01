"""Fully connected network trained by backpropagation.

This follows the network in Higham and Higham, "Deep Learning: An Introduction
for Applied Mathematicians," SIAM Review 61 (2019), and the version that
accepts a layer-size list and a learning rate:

- https://github.com/jamesrynn/Basic_DNN (train_bp.m, netbp.m)
- https://github.com/alexhiles/NN

`layers` includes the input size. The paper's example is [2, 2, 3, 2]:
two inputs, hidden layers of 2 and 3, and two outputs. `eta` is either a
fixed learning rate or a function of the iteration index.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

Eta = float | Callable[[int], float]


def higham_data():
    """The 10 labeled points from Listing 6.1 of the paper.

    The first five points are class 0, encoded [1, 0]. The last five are
    class 1, encoded [0, 1]. Columns are samples.
    """
    x1 = np.array([0.1, 0.3, 0.1, 0.6, 0.4, 0.6, 0.5, 0.9, 0.4, 0.7])
    x2 = np.array([0.1, 0.4, 0.5, 0.9, 0.2, 0.3, 0.6, 0.2, 0.4, 0.6])
    X = np.vstack([x1, x2])
    Y = np.array(
        [
            [1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
        ],
        dtype=float,
    )
    return X, Y


def sigmoid(z):
    """Sigmoid used by activate.m, written so large |z| does not overflow."""
    out = np.empty_like(z, dtype=float)
    positive = z >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exp_z = np.exp(z[~positive])
    out[~positive] = exp_z / (1.0 + exp_z)
    return out


def _eta_at(eta: Eta, iteration: int) -> float:
    if callable(eta):
        return float(eta(iteration))
    return float(eta)


def initialize(layers, rng, scale="higham"):
    """Initial weights and biases.

    "higham" is 0.5 * randn, matching netbp.m. That scale saturates the
    sigmoid when the input has hundreds of features, so "fan_in" draws
    weights with standard deviation 1/sqrt(fan-in) instead.
    """
    if len(layers) < 2:
        raise ValueError("layers needs an input size and an output size")
    if scale not in {"higham", "fan_in"}:
        raise ValueError("scale must be 'higham' or 'fan_in'")
    weights = []
    biases = []
    for n_in, n_out in zip(layers[:-1], layers[1:]):
        raw = rng.standard_normal((n_out, n_in))
        if scale == "higham":
            weights.append(0.5 * raw)
            biases.append(0.5 * rng.standard_normal((n_out, 1)))
        else:
            weights.append(raw / np.sqrt(n_in))
            biases.append(np.zeros((n_out, 1)))
    return weights, biases


def forward(X, weights, biases):
    """Activations from the input through the output. X is (features, samples)."""
    activations = [X]
    for weight, bias in zip(weights, biases):
        activations.append(sigmoid(weight @ activations[-1] + bias))
    return activations


def cost(X, Y, weights, biases):
    """Sum of squared output errors, the cost in netbp.m."""
    prediction = forward(X, weights, biases)[-1]
    return float(np.sum((Y - prediction) ** 2))


def accuracy(X, Y, weights, biases):
    """Fraction of samples whose largest output matches the target class."""
    prediction = forward(X, weights, biases)[-1]
    return float(np.mean(np.argmax(prediction, axis=0) == np.argmax(Y, axis=0)))


def train(
    X,
    Y,
    layers,
    eta: Eta = 0.05,
    n_iter: int = 1_000_000,
    batch_size: int = 1,
    seed: int = 5000,
    cost_every: int = 10_000,
    target_accuracy: float | None = None,
    scale: str = "higham",
    X_test=None,
    Y_test=None,
):
    """Train with stochastic gradient descent and return the run record.

    batch_size 1 is the paper's update. A larger batch uses the mean gradient
    from train_bp.m. Cost is recorded every cost_every steps, plus the start
    and the end. If target_accuracy is set, training stops at the first check
    that reaches it. X_test and Y_test, when given, are scored at those same
    checks and do not affect the updates.
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    if X.ndim != 2 or Y.ndim != 2:
        raise ValueError("X and Y must be 2D arrays with one column per sample")
    if X.shape[1] != Y.shape[1]:
        raise ValueError("X and Y must have the same number of samples")
    if layers[0] != X.shape[0] or layers[-1] != Y.shape[0]:
        raise ValueError(
            f"layers {layers} do not match inputs {X.shape[0]} and outputs {Y.shape[0]}"
        )
    if batch_size < 1 or batch_size > X.shape[1]:
        raise ValueError("batch_size must be between 1 and the number of samples")

    if X_test is not None:
        X_test = np.asarray(X_test, dtype=float)
        Y_test = np.asarray(Y_test, dtype=float)
    rng = np.random.default_rng(seed)
    weights, biases = initialize(layers, rng, scale)
    n_samples = X.shape[1]
    logged_steps = [0]
    logged_cost = [cost(X, Y, weights, biases)]
    logged_test = [] if X_test is None else [accuracy(X_test, Y_test, weights, biases)]
    logged_seconds = [0.0]
    steps_run = 0
    start = time.perf_counter()

    for iteration in range(n_iter):
        step = _eta_at(eta, iteration)
        chosen = rng.choice(n_samples, size=batch_size, replace=False)
        activations = forward(X[:, chosen], weights, biases)
        target = Y[:, chosen]
        delta = activations[-1] * (1.0 - activations[-1]) * (activations[-1] - target)
        for layer in range(len(weights) - 1, -1, -1):
            grad_w = delta @ activations[layer].T / batch_size
            grad_b = delta.sum(axis=1, keepdims=True) / batch_size
            if layer > 0:
                activated = activations[layer]
                delta = activated * (1.0 - activated) * (weights[layer].T @ delta)
            weights[layer] -= step * grad_w
            biases[layer] -= step * grad_b
        steps_run = iteration + 1
        if steps_run % cost_every == 0 or steps_run == n_iter:
            logged_steps.append(steps_run)
            logged_cost.append(cost(X, Y, weights, biases))
            logged_seconds.append(time.perf_counter() - start)
            if X_test is not None:
                logged_test.append(accuracy(X_test, Y_test, weights, biases))
            if target_accuracy is not None and accuracy(X, Y, weights, biases) >= target_accuracy:
                break

    seconds = time.perf_counter() - start
    return {
        "weights": weights,
        "biases": biases,
        "iterations": np.array(logged_steps),
        "cost": np.array(logged_cost),
        "seconds_log": np.array(logged_seconds),
        "test_accuracy_log": np.array(logged_test) if X_test is not None else None,
        "steps": steps_run,
        "seconds": seconds,
        "final_cost": logged_cost[-1],
        "accuracy": accuracy(X, Y, weights, biases),
        "test_accuracy": None if X_test is None else float(logged_test[-1]),
    }
