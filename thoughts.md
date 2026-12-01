# Thoughts

Notes from the work so far on the Deep Learning Mini Project. The code and figures live in this folder. The repo is [JonKazz/Mini-Project-3](https://github.com/JonKazz/Mini-Project-3).

## The assignment

The PDF is `Deep Learning Mini Project (1).pdf`. It is a group project of about 4 people. It points at the SIAM Review paper "Deep Learning: An Introduction for Applied Mathematicians" by Catherine F. Higham and Desmond J. Higham, and at two implementations of their network:

- MATLAB: https://github.com/jamesrynn/Basic_DNN
- Python: https://github.com/alexhiles/NN

The work has four parts.

1. Get familiar with those codes, especially the versions where the network can be changed.
2. Change the number of layers, the number of nodes, and the learning rate. Try fixed rates and a rate that changes during training. Look for a good balance between training time and performance. This is done on the paper's original data.
3. Download another classification dataset from Kaggle and do the same kind of search there.
4. Write a 5–7 page report on both datasets. The question the report has to answer is which factors mattered most for good performance with little training time.

The Higham half is required. The report asks for findings on the original dataset and on the additional dataset. The original dataset is the paper's 10 points. Fashion-MNIST is the additional dataset.

## What "Higham" means

Higham refers to the two authors and to their example, not to a clothing class.

Their paper trains a small fully connected network with backpropagation. The example data is 10 points in the unit square, split into two made-up classes. The network has layer sizes 2, 2, 3, and 2, a sigmoid activation, and a fixed learning rate of 0.05. The MATLAB file `netbp.m` is that example. This project's Python code follows that file, and the runs labeled "paper" or "higham" use those choices.

In `network.py`, the initialization named `higham` is also theirs: every weight and bias starts as `0.5` times a random normal number.

## Two datasets, not one

These are separate experiments. Mixing them up is easy because both get called "classes."

The Higham data is 10 dots in a square. Each dot has one of two labels, class 0 or class 1. Those labels are not kinds of objects. `higham_boundary.png` is only about this square.

Fashion-MNIST is Zalando clothing images from https://www.kaggle.com/datasets/zalando-research/fashionmnist. Each image is 28 by 28 grayscale pixels, and the label is one of 10 clothing types:

- T-shirt/top
- Trouser
- Pullover
- Dress
- Coat
- Sandal
- Shirt
- Sneaker
- Bag
- Ankle boot

The full set has 60,000 training images and 10,000 test images. A 784-pixel image cannot be drawn as a colored square the way the 10 points can, so there is no boundary picture for the clothes. The Fashion-MNIST results are the accuracy table and `fashion_curves.png`.

## How the network works

A layer is a matrix of weights, a vector of biases, and a sigmoid. If a layer receives a vector \(x\), it computes

\[
a = \frac{1}{1+e^{-(Wx+b)}}.
\]

Each entry of \(a\) is between 0 and 1. The next layer takes \(a\) as its input. The last layer's output is the prediction. The code accepts any list of layer sizes. The list includes the input size. The paper's example is `[2, 2, 3, 2]`: 2 inputs, hidden layers of 2 and 3, and 2 outputs.

Training uses squared error. For one sample the target is \(y\) and the output is \(a\), and the error is \(\|y-a\|^2\). The cost in the tables is that quantity summed over the training samples.

The update is backpropagation, the same step as `netbp.m` and the modifiable version in `train_bp.m`. At the output,

\[
\delta = a(1-a)(a-y).
\]

The factor \(a(1-a)\) is the derivative of the sigmoid. Each earlier layer multiplies by its own sigmoid derivative and by the next layer's weights. Then

\[
W \leftarrow W - \eta\,\delta a_{\text{prev}}^\top, \qquad b \leftarrow b - \eta\,\delta.
\]

\(\eta\) is the learning rate. It can be a fixed number or a function of the iteration. A batch larger than 1 uses the average gradient over the batch. The paper's original run uses a batch of 1, one random training point per step.

The predicted class is whichever output is largest.

## Files

- `pull_fashion_mnist.py` downloads the Kaggle set and saves NumPy arrays in `data/`.
- `network.py` is the network and the training loop.
- `run_higham.py` trains the paper's setup on the 10 points and saves the cost curve and the boundary.
- `experiment_higham.py` sweeps depth, width, and learning rate on the 10 points.
- `experiment_fashion.py` runs the same kind of sweep on a Fashion-MNIST subset.
- `results/` holds the tables and figures.
- `requirements.txt` lists `kagglehub`, `numpy`, and `matplotlib`.

`data/` and `.venv/` stay local. They are in `.gitignore`.

Git history on `main`:

- `fc4e5f6` adds the Fashion-MNIST download script.
- `eb93c19` adds the network, both experiments, the figures, and the assignment PDF.

## The 10-point experiment

The points and their targets are hard-coded in `higham_data()`.

Class 0, drawn as circles, target \([1, 0]\):

- \((0.1, 0.1)\)
- \((0.3, 0.4)\)
- \((0.1, 0.5)\)
- \((0.6, 0.9)\)
- \((0.4, 0.2)\)

Class 1, drawn as squares, target \([0, 1]\):

- \((0.6, 0.3)\)
- \((0.5, 0.6)\)
- \((0.9, 0.2)\)
- \((0.4, 0.4)\)
- \((0.7, 0.6)\)

There is no held-out test set. Performance means whether those 10 points are classified correctly, and how small the cost is.

### The paper's own setup

`run_higham.py` uses layers `[2, 2, 3, 2]`, learning rate `0.05`, one million steps, batch size 1, and seed 5000.

- Training time: 45.62 s
- Initial cost: 5.07
- Final cost: 0.00067
- Accuracy: 10/10

`results/higham_cost.png` is that drop. The cost stays high for a while, then falls sharply and keeps decreasing.

`results/higham_boundary.png` is that trained network applied to every point in the square, on a 200 by 200 grid. Tan is where the network predicts class 0. Blue is where it predicts class 1. The curve is where the two outputs are equal. Every circle sits in the tan region and every square sits in the blue region, which is the 10/10 result drawn out. The boundary bends because the hidden layers and the sigmoid can make a curved cut. A single straight line could not keep the top circle, near \((0.6, 0.9)\), in class 0 while putting the squares below it in class 1.

This figure is the result of this run, not a picture copied from the paper. A different depth, learning rate, or seed would move the curve.

### The sweep

`experiment_higham.py` stopped each run at the first check, every 5,000 steps, where all 10 points were correct, or at 500,000 steps. Same seed for every run.

Shapes:

- narrow `[2, 2, 2]`
- paper `[2, 2, 3, 2]`
- medium `[2, 8, 8, 2]`
- wide `[2, 20, 2]`
- deep `[2, 4, 4, 4, 2]`

Rates: fixed `0.01`, `0.05`, and `0.5`, plus a schedule that uses `0.2` for the first 50,000 steps and then `0.02`.

All 20 runs reached 10/10. The learning rate decided the time. The layer sizes mattered less.

| Learning rate | Time across the five networks | Cost when training stopped |
|---|---|---|
| 0.5 | 0.30–1.12 s | 0.031–0.36 |
| 0.2, then 0.02 | 0.47–1.35 s | 0.34–0.74 |
| 0.05 | 1.19–3.86 s | 0.88–1.84 |
| 0.01 | 6.22–18.03 s | 1.15–1.74 |

The fastest perfect fit was the narrow network at `0.5`, in 0.30 s, with cost 0.21. The labels were right, but the outputs were not yet close to 0 and 1.

The better balance was the medium network at the same rate: 0.41 s and a cost of 0.032. Almost the same time, and a much tighter fit. The deep network matched that cost (0.031) but took 1.12 s. The paper's shape at `0.5` took 0.42 s and reached a cost of 0.076.

At `0.01`, the deep and paper networks needed about 18 s and still stopped with a cost above 1.

The full table is `results/higham_sweep.csv`. The bar chart is `results/higham_sweep.png`.

## The Fashion-MNIST experiment

`experiment_fashion.py` uses a balanced subset: 200 training images and 100 test images from each class, so 2,000 training images and 1,000 test images. Each image is flattened to 784 numbers and divided by 255, so pixels lie in \([0, 1]\). The target is a length-10 vector with a 1 in the true class. Test accuracy is the fraction of the 1,000 held-out images that match.

Two practical changes were needed for this input size.

- Updates use batches of 64. One image at a time in Python would make the sweep very slow. The batch step is the same mean-gradient update as `train_bp.m`.
- The paper's `0.5 * randn` initialization is meant for 2 inputs. With 784 inputs that draw makes \(Wx\) huge, the sigmoid saturates near 0 or 1, and its derivative nearly vanishes. These runs draw each weight with standard deviation \(1/\sqrt{\text{fan-in}}\) and start the biases at 0. One comparison run keeps the paper's initialization.

Shapes:

- narrow `[784, 32, 10]`
- medium `[784, 64, 10]`
- wide `[784, 128, 10]`
- deep `[784, 64, 32, 10]`

Rates: fixed `0.5`, `1`, and `2`, plus a schedule that uses `2` for the first 1,000 steps and then `0.5`. Every run took 4,000 steps. Test accuracy was recorded every 100 steps.

Test accuracy for all of them ends up near 80%. Training accuracy finished at 90–97%, so the extra steps mostly fit the 2,000-image subset. The test score levels off around 80%. The curves rise quickly and then flatten. That plot is `results/fashion_curves.png`.

| Setup | Test accuracy | Time to 70% | Time to 80% |
|---|---|---|---|
| Medium `[784, 64, 10]`, learning rate 2 | 80.8% | 0.06 s | 0.36 s |
| Narrow `[784, 32, 10]`, 2 then 0.5 | 80.4% | 0.06 s | 0.45 s |
| Wide `[784, 128, 10]`, 2 then 0.5 | 80.7% | 0.26 s | 0.71 s |
| Deep `[784, 64, 32, 10]`, learning rate 2 | 79.5% | 0.23 s | 1.04 s |
| Medium, learning rate 2, paper's initialization | 80.1% | 0.10 s | 0.55 s |

The medium network at learning rate 2 is the best of the sweep: highest test accuracy, and the fastest time to 80%. A wider or deeper net did not raise the test score. It only took longer. The learning rate `0.5` was the slow setting. The deep net and the narrow net at that rate never held 80%. The paper's original initialization on the medium network reached 80.1% and got to 80% in 0.55 s, a little behind the fan-in run.

The full table is `results/fashion_sweep.csv`. The time chart is `results/fashion_time.png`. Green bars also reached 80% test accuracy. Gold bars reached 70% and stayed under 80%.

## Would an SVM do better?

Checked on this same 2,000 / 1,000 split, not on the full 60,000-image set.

| Classifier | Test accuracy |
|---|---|
| Linear SVM | 75.8% |
| RBF SVM, default settings | 78.8% |
| RBF SVM, penalty C = 10 | 82.2% |
| Best network, medium layers at learning rate 2 | 80.8% |

A linear SVM was less accurate. It draws one flat cut per class, and these images are not separated that way. An RBF SVM allows curved boundaries. At the default penalty it scored 78.8%, below the network. With C = 10 it scored 82.2%, about 1.4 points above the network.

Raising the linear SVM's penalty to C = 10 made it worse, 74.3%.

## What mattered on both datasets

The learning rate moved training time more than the number of layers or neurons did. A larger rate reached a correct classification sooner. Past a point, a bigger network only added time.

On the 10-point set, that point is any network large enough to separate the two classes. The medium network at learning rate 0.5 was the better balance of time and a small cost.

On Fashion-MNIST, that point is a single hidden layer of 64 units. More width and an extra hidden layer did not raise the test score. The test accuracy leveled off near 80% while the training accuracy kept climbing, so longer training was fitting the subset rather than improving the held-out score.

## What is left

The experiments are done. The remaining piece is the 5–7 page report covering both datasets and the factors that gave good performance with little training time.
