# Training Time and Accuracy in Small Neural Networks

Deep Learning Mini Project

Wazeen Hoq, Jonathan Kazmaier

## Introduction

This project follows the small neural network in Higham and Higham’s SIAM Review paper titeld: “Deep Learning: An Introduction for Applied Mathematicians” [1]. Their example is a fully connected network trained by backpropagation. We used a Python version of their MATLAB file netbp.m. The versions in [2] and [3] are the ones that let the layer sizes and the learning rate be changed, and that is what our code does.

We first vary the number of layers, the number of nodes, and the learning rate on the paper’s original data, ten points in a square split into two classes. We then run a similar comparison on Fashion-MNIST, a ten-class image dataset from Kaggle [4, 5]. In both experiments we look for the smallest training time that still gives good performance.

## The data and the network

Each point has coordinates (x1, x2). The first five points are class 0 and the last five are class 1. Those are the two labels from the paper. Class 0 is (0.1, 0.1), (0.3, 0.4), (0.1, 0.5), (0.6, 0.9), and (0.4, 0.2). Class 1 is (0.6, 0.3), (0.5, 0.6), (0.9, 0.2), (0.4, 0.4), and (0.7, 0.6). The network has two outputs. The target is [1, 0] for class 0 and [0, 1] for class 1. There is no separate test set. A run is correct when the larger output matches the label on all ten points.

Each layer multiplies its input by a weight matrix, adds a bias, and applies the sigmoid, 1/(1 + e^(−z)). The paper’s network has sizes [2, 2, 3, 2]: two inputs, hidden layers of 2 and 3 neurons, and two outputs. The cost is the sum of the squared errors between the outputs and the targets. Training picks one point at random and steps the weights and biases so that the error on that point goes down. The size of the step is the learning rate. The starting weights are 0.5 times a random normal number, the same setup as netbp.m. We used NumPy seed 5000 so the runs can be repeated.

## Baseline

We first ran the paper’s own settings: layers [2, 2, 3, 2], learning rate 0.05, and one million steps. The cost went from 5.07 down to about 0.00067 in 45.6 seconds, and all ten points were classified correctly. Figure 1 shows the cost. It stays high at the start, drops quickly, and then keeps falling slowly. The labels become correct before the outputs get very close to 0 and 1.

![Cost for the paper’s network, learning rate 0.05, over one million steps.](results/higham_cost.png)

**Figure 1.** Cost for the paper’s network, learning rate 0.05, over one million steps.

Figure 2 shows what that trained network does on the whole square. Tan means it predicts class 0, and blue means it predicts class 1. Circles are the class 0 points and squares are the class 1 points. Every point sits in the matching color, which is the 10/10 result drawn on the square. The boundary bends because of the hidden layers and the sigmoid. This curve is from this run. A different size or learning rate would move it.

![Decision regions for the baseline network. Tan is class 0 and blue is class 1.](results/higham_boundary.png)

**Figure 2.** Decision regions for the baseline network. Tan is class 0 and blue is class 1.

## Changing the size and the learning rate

We then tried five shapes: narrow [2, 2, 2], the paper’s [2, 2, 3, 2], medium [2, 8, 8, 2], wide [2, 20, 2], and deep [2, 4, 4, 4, 2]. For each shape we tried learning rates 0.01, 0.05, and 0.5, plus a schedule that uses 0.2 for the first 50,000 steps and 0.02 after that. That is 20 runs. Each run stopped at the first check where all ten points were correct, or at 500,000 steps. We checked every 5,000 steps, and every run used the same seed.

Every run got 10/10. The learning rate made the biggest difference in time. At 0.5, the five networks finished in 0.30 to 1.12 seconds. The schedule took 0.47 to 1.35 seconds. The rate 0.05 took 1.19 to 3.86 seconds, and 0.01 took 6.22 to 18.03 seconds. At 0.01 the cost was still above 1 when the labels became correct, so the class was right while the outputs were still far from the targets.

Table 1 is the learning rate 0.5 case, which was the fast setting. The narrow network was the quickest, at 0.30 seconds, with a cost of 0.21. The medium network took 0.41 seconds and reached a cost of 0.032. The paper’s network took 0.42 seconds, with a cost of 0.076. The deep network had the smallest cost, 0.031, and took 1.12 seconds. The ten points already separate with the smallest network. The medium one is the better balance: almost as fast as the narrow network, with a much smaller cost.

**Table 1.** The five networks at learning rate 0.5, ordered by training time.

| Network | Layers | Time (s) | Cost |
| --- | --- | ---: | ---: |
| Narrow | 2-2-2 | 0.30 | 0.21 |
| Wide | 2-20-2 | 0.31 | 0.36 |
| Medium | 2-8-8-2 | 0.41 | 0.032 |
| Paper | 2-2-3-2 | 0.42 | 0.076 |
| Deep | 2-4-4-4-2 | 1.12 | 0.031 |

All five runs with the step schedule stopped by 25,000 steps, before the planned drop at 50,000. These runs therefore used 0.2 throughout. They finished sooner than the runs at 0.05 and took longer than the runs at 0.5.

On this dataset, the learning rate mattered more than the number of layers or nodes. All five shapes classified the ten points, including one hidden layer of width 2. After the labels were correct, extra time mostly made the cost smaller. Two hidden layers of width 8, at learning rate 0.5, gave a small cost in about the same time as the narrow network. The deeper network took longer, and its cost stayed about the same as the medium network.

## The Fashion-MNIST networks

Fashion-MNIST contains 28 by 28 grayscale images of clothes, shoes, and bags. The full dataset has 60,000 training images and 10,000 test images [4, 5]. For the sweep we drew 200 training images and 100 test images per class from their respective splits, giving a balanced subset of 2,000 training and 1,000 test images. Each image was flattened to 784 pixel values, then divided by 255 to put the inputs between 0 and 1. The network has ten outputs, with a target of 1 for the correct class and 0 for the others. The largest output gives the prediction.

We kept the fully connected layers, sigmoid activations, and squared error from the ten-point experiment. Each update now averaged the backpropagation gradients over 64 randomly drawn images. With 784 inputs, large initial weights can push a sigmoid close to 0 or 1, where its derivative is small and the updates are weak. We drew weights from a normal distribution with standard deviation 1/√(fan-in), where fan-in is the number of inputs to the layer, and started the biases at zero. We also ran the medium network once with the paper’s initial weight and bias scale for comparison.

The narrow, medium, and wide networks each had one hidden layer, with 32, 64, and 128 units, respectively. The deep network had two hidden layers of 64 and 32 units. For each of the four shapes we used fixed learning rates of 0.5, 1, and 2, and a schedule that started at 2 and dropped to 0.5 after 1,000 steps. Every run used 4,000 updates and checked test accuracy every 100 steps. Time to 80% is the recorded time at the first check that reached that mark. Final accuracy is measured at the end of the run.

## Fashion-MNIST accuracy and training time

The medium network at a fixed rate of 2 gave the highest final test accuracy, 80.8%, and was the fastest network to reach 80%, at 0.363 seconds (Table 2). The same network at 0.5 took 1.274 seconds to reach 80%. The step schedule took 0.433 seconds and finished at 80.6%. These are single-run timings, which can vary even with a fixed seed. With the paper’s initialization, the medium network first reached 80% at 0.547 seconds and finished at 80.1%.

**Table 2.** Selected Fashion-MNIST runs. Each run used 4,000 updates.

| Network | Learning rate | Final test accuracy | First 80% (s) | Total (s) |
| --- | --- | ---: | ---: | ---: |
| Medium | 2 | 80.8% | 0.363 | 1.36 |
| Medium | 1 | 80.7% | 0.710 | 1.28 |
| Medium | 0.5 | 80.0% | 1.274 | 1.60 |
| Medium | 2 then 0.5 | 80.6% | 0.433 | 1.76 |
| Narrow | 2 then 0.5 | 80.4% | 0.450 | 1.21 |
| Wide | 2 then 0.5 | 80.7% | 0.714 | 2.37 |
| Deep | 2 | 79.5% | 1.040 | 2.08 |
| Medium (paper init.) | 2 | 80.1% | 0.547 | 1.32 |

The narrow network with the step schedule came close at 80.4% and took 0.450 seconds to reach 80%. The wide network had about twice as many parameters as the medium network. Its best run finished at 80.7% and took 0.714 seconds to reach 80%. The deep network at rate 2 first reached 80% at 1.040 seconds and ended at 79.5%. That run shows why a first crossing and a final score answer different questions.

The test curves in Figure 3 rise quickly and then cluster near 80%. The medium run at rate 2 finished at 96.85% on the training set and 80.8% on the test set. That gap suggests that more updates on the same images had limited value for classifying new images. We compared settings on a single test subset with a single seed. A difference such as 80.8% versus 80.7% amounts to one image on this split.

![Test accuracy over training time for selected Fashion-MNIST runs.](results/fashion_curves.png)

**Figure 3.** Test accuracy over training time for selected Fashion-MNIST runs.

## Support vector machine comparison

We had already studied support vector machines (SVMs) in class, so we used them as a familiar classification baseline for our Fashion-MNIST neural networks. We fit linear and radial basis function (RBF) SVMs [6] on the same 2,000 normalized training images as the network and evaluated them on the same 1,000 test images. We used scikit-learn’s LinearSVC and SVC at C = 1 and C = 10. A larger C penalizes margin violations more heavily. The RBF kernel used the default scale, γ ≈ 0.01027.

Raising C increased RBF accuracy by 3.4 percentage points and reduced linear accuracy by 1.5 points (Figure 4a). The best RBF SVM scored 82.2%, classifying 14 more test images correctly than the best network. Figure 4b shows the RBF model’s predictions along the first two principal components through the mean training image. The accuracy scores use all 784 pixels.

![Test accuracy for four SVM settings and the best neural network alongside the fitted RBF SVM’s decision regions in two principal components.](results/svm_comparison.png)

**Figure 4.** Fashion-MNIST test accuracy (a) and a two-dimensional slice of the fitted RBF SVM (b).

One possible explanation is how the RBF model uses the 200 training examples per class. Its kernel gives higher similarity to images that are closer in pixel space, which lets the classifier form nonlinear decision boundaries [6]. At the same kernel width, the larger C put more pressure on the model to classify the training examples correctly. On a small training set, this way of using pixel similarity may work better than learning a new representation with the 64-unit sigmoid network.

Fashion-MNIST uses centered, front-view grayscale thumbnails and labels the products by silhouette [4]. That puts features such as sleeves and hemlines in roughly comparable parts of the image. Both models correctly labeled 94 of the 100 bags and at least 96 of the 100 trousers. Shirts were harder. The RBF SVM correctly labeled 51 of the 100 shirts, compared with 38 for the network. It still labeled 19 shirts as T-shirts or tops and 18 as pullovers. Grayscale shape appears to carry enough information for many categories. Garments with similar outlines may depend on details such as necklines and seams that are harder to see at 28 × 28 pixels.

The models made different mistakes. The RBF SVM got 50 images right that the network missed, and the network got 36 right that the RBF SVM missed. The RBF result makes pixel similarity a useful baseline for standardized clothing images. Repeating the comparison on other splits would show whether the advantage holds, and testing less standardized photos would help show how much the models rely on consistent framing.

## Conclusion

The learning rate made the largest difference to how quickly the networks reached the performance targets we measured. On the ten points, all 20 configurations fit every label. The two-hidden-layer network with eight units per layer and a rate of 0.5 fit the labels in 0.41 seconds with a squared error of 0.032. On Fashion-MNIST, one hidden layer of 64 units at rate 2 gave the best balance in the sweep, reaching 80% in 0.363 seconds and finishing at 80.8%. The additional hidden layers we tested took longer and offered little benefit for these targets. The ten-point result measures fit to the training set, while the image result measures accuracy on held-out examples.

Future work could use multiple seeds, larger training samples, and a validation split for model selection before evaluation on the full test set. Timing the fully connected networks, a small convolutional network, and the RBF SVM on the same hardware would show how their speed and accuracy compare as the training set grows.

## References

[1] C. F. Higham and D. J. Higham, “Deep learning: An introduction for applied mathematicians,” SIAM Review, vol. 61, no. 4, pp. 860–891, 2019.

[2] J. Rynn, Basic DNN, https://github.com/jamesrynn/Basic_DNN.

[3] A. Hiles, NN, https://github.com/alexhiles/NN.

[4] H. Xiao, K. Rasul, and R. Vollgraf, “Fashion-MNIST: A novel image dataset for benchmarking machine learning algorithms,” arXiv:1708.07747, 2017. https://arxiv.org/abs/1708.07747

[5] Zalando Research, Fashion-MNIST, Kaggle dataset. https://www.kaggle.com/datasets/zalando-research/fashionmnist

[6] C. Cortes and V. Vapnik, “Support-vector networks,” Machine Learning, vol. 20, pp. 273–297, 1995. https://doi.org/10.1007/BF00994018
