# Machine Learning Exercises — Backpropagation from Scratch

Hands-on exercises for the *Introduction to Machine Learning* course at the University of Trento (UniTn). The repository has one core project: **build a multilayer perceptron, train it on MNIST, then take backpropagation apart** — verifying the gradients numerically and inspecting what the network actually learned.

---
![Poster](project_description_files/project_poster.png)

---
## Core project idea

Most courses teach backpropagation as a formula. This project treats it as something you can *measure*. The pipeline is deliberately split into four scripts, each answering one question:

| Stage | Script | Question it answers |
| --- | --- | --- |
| 1. Train | `training.py` | Can I build and train an MLP on MNIST from scratch, and what does the loss actually do batch by batch? |
| 2. Test | `testing.py` | Does the trained model generalise — to the MNIST test set *and* to digits I wrote myself? |
| 3. Inspect | `insight.py` | What is stored inside a single neuron's weight vector? |
| 4. Verify | `manual_partial_derivative.py` | Is the gradient TensorFlow computes the same one I get by nudging a weight by hand? |

The through-line is: **train it, break it open, and check the maths yourself.**

### 1. Training (`training.py`)

Loads MNIST through `tf.keras.datasets`, normalises the pixel values, and builds a small fully connected network:

```
Flatten(28, 28)
Dense(400, relu)
Dense(250, relu)
Dense(10,  softmax)
```

Compiled with `SGD(learning_rate=0.21, momentum=0.9)` and `SparseCategoricalCrossentropy`, trained for 5 epochs with a batch size of 200.

Two details make this more than a boilerplate `model.fit`:

- A custom `LossHistory` callback records the loss **after every batch**, not every epoch, so the plot shows the intra-epoch sawtooth as well as the epoch-to-epoch trend.
- The per-batch running mean is split into epochs with `np.array_split`, the epoch with the lowest mean loss is located with `np.argmin`, and epoch boundaries are drawn as vertical lines on the loss curve.
- Training is wrapped in `try/except KeyboardInterrupt`, so an interrupted run still saves the model and still evaluates it.
- The model is persisted to `my_handwritten_model/` (Keras SavedModel format) for the other three scripts to reuse.

### 2. Testing (`testing.py`)

Reloads the saved model and does two evaluations: the held-out MNIST test set, and then a loop over `my_images/image_0.png … image_9.png` — digits drawn by hand, read with OpenCV, converted to grayscale, inverted (MNIST is white-on-black, a pen is dark-on-light) and fed through `model.predict`. Each prediction is printed and the image is shown for two seconds.

This is the step where a model that scores well on MNIST either survives contact with real handwriting or does not.

### 3. Insight (`insight.py`)

Prints the TensorFlow version and CUDA build flag, dumps `model.summary()`, then pulls the weights of one chosen layer and one chosen neuron and renders that neuron's incoming weight vector as a 1D heatmap. It also prints a single weight by index, so a specific number can be traced from the plot back to the array.

Looking at a weight vector as an image is the cheapest possible form of interpretability: you can see which pixels a neuron is tuned to.

### 4. Manual partial derivative (`manual_partial_derivative.py`)

The heart of the exercise. It takes one weight, perturbs it by a series of step sizes

$$h \in \{0.1,\ 0.05,\ 0.025,\ 0.001,\ 10^{-5},\ 10^{-6}\}$$

and computes the finite-difference approximation of the loss derivative

$$\frac{\partial L}{\partial w} \approx \frac{L(w + h) - L(w)}{h}$$

then compares it against the analytic gradient obtained from `tf.GradientTape`. Two plots are produced: modified loss vs. `h` (log x-axis) and the finite-difference derivative vs. `h`, with the autodiff value drawn as a horizontal reference line.

The point is the disagreement. Large `h` truncates the Taylor expansion and the estimate is biased; very small `h` drowns in floating-point cancellation. Somewhere in between the two curves meet the true gradient — which is exactly why gradient checking is done in float64 and with a well-chosen step, and why nobody trains with finite differences.

The weight is restored to its original value at the end, so the saved model is left untouched.

---

## Repository structure

```
MachineLearningExercises/
├── CHANGELOG.md
├── README.md
├── conda_requirements.txt
└── BackPropagation/
    ├── training.py                     # build, train, save, plot per-batch loss
    ├── testing.py                      # evaluate on MNIST test set + own handwriting
    ├── insight.py                      # inspect weights of a chosen neuron
    ├── manual_partial_derivative.py    # finite-difference vs autodiff gradient
    ├── 3d_visualization.txt            # link to a 3D visualisation of the network
    ├── overtraining_many_nerons.png    # loss curve from the overtraining experiment
    ├── my_handwritten_model/           # saved Keras model (SavedModel)
    │   ├── saved_model.pb
    │   ├── keras_metadata.pb
    │   ├── fingerprint.pb
    │   └── variables/
    └── my_images/                      # image_0.png … image_9.png, my own digits
```

---

## Results

The scripts print test accuracy and test loss at runtime; the figures depend on the run and are not stored in the repository. Add your own last run here:

| Metric | Value |
| --- | --- |
| Test accuracy | _from `testing.py`_ |
| Test loss | _from `testing.py`_ |
| Epoch with lowest mean loss | _printed by `training.py`_ |

`overtraining_many_nerons.png` keeps the loss curve from the run with a much larger network, as a reference for what overtraining looks like on this task.

---

## What I learned

**Backpropagation is checkable, not magic.** Writing the finite-difference check by hand turned the chain rule from a formula I could recite into something I could falsify. If the two numbers disagree, one of them is wrong, and finding out which is the actual skill.

**Step size is a real numerical decision.** The `h` sweep makes the bias–variance tradeoff of numerical differentiation visible: too large and the estimate is systematically off, too small and rounding error dominates. The sweet spot is narrow, and it moves with the scale of the loss.

**Loss curves have structure below the epoch level.** Recording loss per batch instead of per epoch shows the sawtooth inside each epoch and makes the effect of batch size and learning rate legible. Averaging per-batch losses per epoch gives a much more stable "best epoch" signal than a single end-of-epoch number.

**Momentum and learning rate interact.** `lr=0.21` with `momentum=0.9` is an aggressive combination; it converges fast, and it is also how you get an unstable curve. Tuning them together rather than one at a time is what made the difference.

**Normalisation is not optional.** `tf.keras.utils.normalize` on the pixel axis before training, and the same transform applied to the test set, is the difference between a model that learns and one that stalls.

**A model that scores well on MNIST can still fail on my handwriting.** The `my_images` loop is a humbling test: distribution shift is real, and preprocessing (grayscale, inversion, shape) matters as much as the architecture. Getting the array shape right for `predict` was its own lesson.

**Weights are inspectable.** Plotting a neuron's weight vector as a heatmap is a cheap, honest window into what the network learned, and printing a single weight by index keeps the picture tied to the actual numbers.

**Saving and reloading is part of the pipeline.** Splitting training from testing and inspection forced me to treat the model artifact as a real interface — the SavedModel directory, the layer indices, and the input shapes all have to line up across four separate scripts.

**Overfitting is a capacity question.** The overtraining experiment with many more neurons shows the training loss continuing to fall while generalisation stops improving — the practical argument for regularisation and for watching validation metrics rather than training loss.



---

## Reproducing

```bash
conda env create --file conda_requirements.txt
conda activate <env-name>

cd BackPropagation
python training.py                    # trains and writes my_handwritten_model/
python testing.py                     # evaluates + predicts my_images/*.png
python insight.py                     # weight heatmap for a chosen neuron
python manual_partial_derivative.py   # gradient check
```

Run `training.py` first — the other three load `my_handwritten_model/`.

### Notes and limitations

- Layer and neuron indices in `insight.py` and `manual_partial_derivative.py` are hard-coded (`layer_index = 3`, `neuron_index = 9` / `0`). They assume the exact architecture in `training.py`; change the network and these need updating.
- `testing.py` reads `my_images/image_N.png` sequentially until the first missing index, so the numbering must be contiguous.
- The gradient check uses `MeanSquaredError` with one-hot labels, while training uses `SparseCategoricalCrossentropy`. The derivative being verified is therefore that of the MSE loss, not the training loss.

---

## Acknowledgements

MNIST: <http://yann.lecun.com/exdb/mnist/> — the dataset used to train this network. Exercises from the *Introduction to Machine Learning* course, University of Trento.

 `3d_visualization.txt` contains a link to a 3D visualisation of the network: <https://youtu.be/Tsvxx-GGlTg> very useful to see it in action.
