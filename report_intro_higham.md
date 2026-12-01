# Training time and accuracy in a small neural network

## Introduction

A fully connected neural network is a composition of simple maps. Each layer multiplies its input by a weight matrix, adds a bias, and applies a scalar nonlinearity. Training chooses the weights and biases so that the output of the composition is close to a given label. Higham and Higham make this construction explicit for an applied-mathematics audience and give a short MATLAB implementation that trains one network by backpropagation and stochastic gradient descent [1]. The listing is small enough that the forward map, the cost, and the gradient step can be read in full, and the effect of changing the architecture or the step size can be measured directly.

The assignment asks for that measurement on the data used in the paper, and then for the same kind of measurement on a second classification set. The quantity of interest in both cases is the balance between performance and training time: a network that classifies well, obtained without a long run. This section treats the original problem. We record a baseline with the paper's layer sizes and learning rate, then compare five architectures and four learning-rate choices, one of which changes during training. The implementation is a Python form of `netbp.m` in which the layer sizes and the learning rate are arguments, following the modifiable versions of the algorithm in [2] and [3].

## The ten-point problem

### Data

The training set is the ten labeled points from Listing 6.1 of [1]. Each point is a pair \((x_1, x_2)\) in the unit square. The first five points are class 0 and the last five are class 1. The two classes are labels attached to these points. They are not categories of objects. The network has two outputs, and the target for a point is the corresponding standard basis vector: \([1, 0]^\top\) for class 0 and \([0, 1]^\top\) for class 1. There is no held-out test set. A run has succeeded when the largest output matches the label on all ten points. The cost then says how close those outputs are to the targets, rather than only which side of one half they fell on.

Class 0 is
\[
(0.1, 0.1),\ (0.3, 0.4),\ (0.1, 0.5),\ (0.6, 0.9),\ (0.4, 0.2).
\]
Class 1 is
\[
(0.6, 0.3),\ (0.5, 0.6),\ (0.9, 0.2),\ (0.4, 0.4),\ (0.7, 0.6).
\]

### The network and the update

A layer with weight matrix \(W\) and bias \(b\) acts by the sigmoid used in `activate.m`,
\[
a = \sigma(Wx + b), \qquad \sigma(z) = \frac{1}{1 + e^{-z}},
\]
applied entrywise. The output of one layer is the input of the next. We write a network by the list of widths, including the input. The paper's network is \([2, 2, 3, 2]\): two inputs, hidden layers of widths 2 and 3, and two outputs.

The cost monitored during training is the sum of squared output errors from `netbp.m`. If \(a^{(i)}\) is the output on sample \(i\) and \(y^{(i)}\) is its target, then
\[
C = \sum_{i=1}^{10} \bigl\| y^{(i)} - a^{(i)} \bigr\|_2^2.
\]
The predicted class is the index of the larger output.

One training step draws a sample, or a batch of samples, and takes a gradient step of length \(\eta\). At the output the backpropagated error is
\[
\delta = a(1 - a)\,(a - y),
\]
with the product entrywise. The factor \(a(1 - a)\) is \(\sigma'(z)\) written in terms of \(\sigma(z)\). On a hidden layer the error is that layer's sigmoid derivative times \(W_{\text{next}}^\top \delta_{\text{next}}\). The weights and biases then move downhill,
\[
W \leftarrow W - \eta\, \delta\, a_{\text{prev}}^\top, \qquad b \leftarrow b - \eta\, \delta.
\]
For a batch of size \(M\) the step uses the average of these gradients, as in `train_bp.m` [2]. The paper's own run uses \(M = 1\): one uniformly chosen training point per iteration. The learning rate \(\eta\) is either a constant or a function of the iteration number. Weights and biases are initialized as \(0.5\) times independent standard normal draws, matching `netbp.m`. Our generator is seeded with 5000. That seed makes the run repeatable in NumPy. It does not reproduce the MATLAB stream from `rng(5000)`, so the weights are not the same numbers as in a MATLAB run of the listing.

### Baseline run

The baseline is the setting in the paper: layers \([2, 2, 3, 2]\), constant learning rate \(0.05\), and \(10^6\) stochastic steps. The cost fell from \(5.07\) to \(6.7 \times 10^{-4}\) in \(45.6\) seconds, and all ten points were classified correctly. Figure 1 shows the cost. It stays of order one for the first part of the run, drops by about two orders of magnitude, and then decreases steadily. Driving the outputs close to the \(0\)-\(1\) targets takes many more steps than flipping the predicted labels.

Figure 2 shows the same trained network on a \(200 \times 200\) grid over the unit square. A location is colored by the class of its larger output. The curve is the level set on which the two outputs are equal. The circles are class 0 and the squares are class 1. Each training point lies in the region of its own label, which is the \(10/10\) result drawn in the plane. The boundary bends around the class-0 point near \((0.6, 0.9)\) and the class-1 points beneath it. Hidden layers with a sigmoid are what allow that curve. This figure is the boundary learned by this run. A different width, depth, learning rate, or seed produces a different curve.

### Varying depth, width, and the learning rate

The comparison asks how little training is needed to classify all ten points, and how small the cost is when that first happens. Each run used the same seed and stopped at the first check where the training accuracy was \(10/10\), or at \(5 \times 10^5\) steps if that never occurred. Accuracy and cost were computed every \(5{,}000\) steps, so the recorded times fall on that grid.

The five architectures were

- narrow, \([2, 2, 2]\),
- the paper's network, \([2, 2, 3, 2]\),
- medium, \([2, 8, 8, 2]\),
- wide, \([2, 20, 2]\),
- deep, \([2, 4, 4, 4, 2]\).

The four learning rates were the constants \(0.01\), \(0.05\), and \(0.5\), and a step schedule equal to \(0.2\) for the first \(50{,}000\) iterations and \(0.02\) afterward. That is twenty runs.

Every run reached \(10/10\). The learning rate set the training time. Across the five architectures, \(\eta = 0.5\) finished in \(0.30\) to \(1.12\) seconds, the step schedule in \(0.47\) to \(1.35\) seconds, \(\eta = 0.05\) in \(1.19\) to \(3.86\) seconds, and \(\eta = 0.01\) in \(6.22\) to \(18.03\) seconds. Figure 3 shows the same ordering. At \(\eta = 0.01\) the cost at the stopping time was still between \(1.15\) and \(1.74\). The labels were correct, and the outputs were still far from the target vectors. The paper's network at this rate ran for \(395{,}000\) steps and \(17.1\) seconds. The deep network ran for \(320{,}000\) steps and \(18.0\) seconds.

A large rate reaches a correct labeling quickly, and it also reaches a smaller cost at that moment, because each step moves the weights farther. The narrow network at \(\eta = 0.5\) was the fastest perfect fit: \(0.30\) seconds, \(10{,}000\) steps, and cost \(0.21\). The medium network at the same rate took \(0.41\) seconds and stopped at cost \(0.032\). The paper's network took \(0.42\) seconds and stopped at cost \(0.076\). The deep network reached the smallest cost in the table, \(0.031\), and took \(1.12\) seconds. Extra depth was not required to separate these ten points. The medium width is the better balance: the training time is within a tenth of a second of the fastest run, and the cost is about six times smaller than the cost of that fastest run.

The step schedule sat between the constant rates \(0.5\) and \(0.05\) on both time and cost. It was a reliable way to shorten the run relative to the paper's \(\eta = 0.05\), and the constant \(\eta = 0.5\) was shorter still on this problem.

### What mattered

On this dataset the learning rate was the factor that changed training time. Every architecture we tried could separate the two classes, including a single hidden layer of width 2. Once the labels were correct, further training time was spent shrinking the cost. A modest widening, to two hidden layers of width 8 with \(\eta = 0.5\), produced a small cost in essentially the same time as the smallest network. Making the network deeper than that added time and did not produce a meaningfully smaller cost.

## Figures

**Figure 1.** Cost on the ten-point data for layers \([2, 2, 3, 2]\) and \(\eta = 0.05\), over \(10^6\) steps. File: `results/higham_cost.png`.

**Figure 2.** Decision regions of that trained network on the unit square. Tan is class 0, blue is class 1, circles are the class-0 points, and squares are the class-1 points. File: `results/higham_boundary.png`.

**Figure 3.** Training time until all ten points are classified, for each architecture and learning rate. File: `results/higham_sweep.png`.

## References

[1] C. F. Higham and D. J. Higham, "Deep learning: An introduction for applied mathematicians," *SIAM Review*, vol. 61, no. 4, pp. 860–891, 2019.

[2] J. Rynn, Basic DNN, GitHub repository, https://github.com/jamesrynn/Basic_DNN.

[3] A. Hiles, NN, GitHub repository, https://github.com/alexhiles/NN.
