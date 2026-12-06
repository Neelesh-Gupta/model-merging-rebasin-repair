# Averaging two neural networks: permutation symmetry, Git Re-Basin and REPAIR

This experiment trains two identical neural networks on handwritten digits (MNIST). The only difference between them is the random seed. Both reach about 97% test accuracy, but a network made by averaging their weights scores only 67.9%. The code shows why: the two networks store the same hidden neurons in different orders, and averaging also shrinks the signal inside the network. It then fixes both problems, by reordering one network's neurons to match the other (Git Re-Basin weight matching) and by rescaling each neuron (REPAIR). Finally, it shows that two networks started from the same weights can be averaged without any fix.

## What the code does

1. Trains two MLPs (5 hidden layers of 256 units) on MNIST from different seeds and measures the loss along the straight line between them.
2. Shows that shuffling the hidden neurons of a network changes its weights almost completely but leaves its outputs unchanged.
3. Reorders model B's neurons to match model A's (weight matching), then measures the line again.
4. Measures how much the averaged network's hidden signals shrink, layer by layer, and corrects it with REPAIR.
5. Trains pairs of networks that share a starting point and measures the line between them, with no fix applied.

## Blog post

[Why Averaging Two Neural Networks Fails, and How Git Re-Basin and REPAIR Fix It](https://neelesh-gupta.github.io/neeleshgupta.github.io/blog/2026/model-merging-rebasin-repair/)

## Words used here

| Term | Meaning |
|---|---|
| MLP | Multilayer perceptron: a stack of fully connected layers with ReLU activations. |
| α (alpha) | The mixing weight. The averaged network is (1 − α)·A + α·B, so α = 0 is model A, α = 1 is model B and α = 0.5 is the plain average. |
| Loss barrier | The largest amount by which the loss along the straight line rises above the straight segment (the chord) joining the two end losses. 0 means no hill. |
| Error barrier | The same idea measured with test error (accuracy points) instead of loss. |
| Permutation | A reordering of the neurons in a hidden layer. Reordering the next layer's inputs to match leaves the network's function unchanged. |
| Weight matching | The Git Re-Basin method used here: choose the reordering of B's neurons that makes B's weights as close as possible to A's. |
| Linear assignment problem | Pairing each item of one set with exactly one item of another to maximise total similarity. Solved exactly with `scipy.optimize.linear_sum_assignment`. |
| Pre-activation | A neuron's value before the ReLU: weights times inputs plus bias. |
| ρ (rho) | The correlation between a neuron in A and its matched neuron in B, measured across input images. |
| Variance collapse | The shrinking of pre-activation spread when two imperfectly correlated networks are averaged. It compounds with depth. |
| REPAIR | A fix for variance collapse: rescale and shift each neuron of the averaged network so its mean and spread match the interpolated values of the two original networks. |

## How it works

![Two networks with the same hidden neurons in a different order](results/same-function-two-wirings.png)

*Diagram (not data). Both networks contain the same four hidden neurons, identified by colour; only their vertical order differs. Each neuron keeps the same incoming and outgoing connections, so both networks give the same output for every input. The orange equations show how the weight matrices change when the neurons are reordered.*

![Loss landscape cartoon: the straight line crosses a ridge, then stays in one valley after reordering](results/loss-mountain-vs-valley.gif)

*Illustration (not data). A two-dimensional cartoon of the loss surface, where darker means lower loss. The yellow line is what averaging does: it walks from network A to network B. First, B sits in a different copy of the valley and the walk climbs a hill (curve on the right). Then B's neurons are reordered so it lands in A's copy of the valley, and the walk stays low. The labels 2.03 and 0.21 are the measured barriers from parts 3 and 5; the landscape and curve shapes are drawn by hand.*

## What each part of the code does

### Part 1: setup

Pins package versions, fixes the random seeds and loads MNIST into memory as normalised tensors.

**Result:** `train (60000, 784) | test (10000, 784)` on `torch 2.13.0+cpu`.

### Part 2: train two networks from different seeds

Defines the MLP (784 inputs, five hidden layers of 256 ReLU units, 10 outputs, no normalisation layers) and trains two copies with Adam for 3 epochs each. The seeds set both the starting weights and the order of the batches.

**Result:**

| | Test loss | Test accuracy |
|---|---|---|
| Model A | 0.1030 | 96.87% |
| Model B | 0.0935 | 97.19% |

Each model has 466,698 parameters. The cosine similarity between the two flattened weight vectors is 0.0039, so the weights point in unrelated directions.

### Part 3: average along the straight line

Builds the averaged network at 21 values of α between 0 and 1 and measures test loss and accuracy at each.

![Test loss and accuracy along the straight line from model A to model B](results/naive_interpolation_loss_and_accuracy.png)

*Measured. Left: test loss along the line (blue) and the chord between the two end losses (dashed black). Right: test accuracy along the same line. Both ends are good, but every network in between is worse, and the worst is the plain average at α = 0.5.*

**Result:** at α = 0.5 the test loss is 2.1260 and the test accuracy is 67.92%. The loss barrier is 2.0277 and the error barrier is 29.11 accuracy points.

### Part 4: shuffling neurons changes the weights, not the function

Applies a random reordering to every hidden layer of model B and compares the shuffled copy with the original.

**Result:** 99.7% of hidden units moved to a new slot, and the cosine similarity between B and the shuffled B is 0.0069. The largest change in any output (logit) over the test set is 1.34e-05, which is float rounding, and test accuracy stays at 97.19%. With 5 hidden layers of 256 units there are (256!)^5, about 10^2535, such reorderings.

### Part 5: weight matching (Git Re-Basin)

For one layer at a time, scores every pair of neurons (one from A, one from B) by how similar their incoming weights, biases and outgoing weights are, and solves a linear assignment problem to pick the best pairing. It repeats over the layers until no pairing changes.

![Test loss along the line before and after weight matching](results/loss_path_naive_vs_weight_matched.png)

*Measured. Test loss along the straight line before matching (blue circles) and after matching (orange squares). The ends do not move, because reordering does not change either network, but most of the hill in the middle disappears.*

![Animation of one matching step: neurons slide into order and the loss hill shrinks](results/rebasin-neuron-swap.gif)

*Illustration (not data). A toy version of one matching step with six neurons per network, coloured by the feature each one detects. The grid is the similarity matrix; the solver picks one bright cell in each row and column, which pairs each neuron of A with its counterpart in B. B's neurons then slide into A's order and the crossing lines straighten. The barrier labels 2.03 and 0.21 are the measured values; the six-neuron network and the similarity values are made up for the picture.*

**Result:** the cosine similarity between A and the reordered B rises from 0.004 to 0.246 after 19 sweeps. The reordered B still scores 97.19%. At α = 0.5 the test accuracy rises from 67.92% to 95.80%, and the loss barrier falls from 2.0277 to 0.2145.

### Part 6: variance collapse

At α = 0.5, measures the spread (standard deviation) of every neuron's pre-activation over 5,000 training images, in the averaged network and in the two original networks. It also computes the shrink a single layer would cause on its own, sqrt(σA² + σB² + 2ρσAσB) / (σA + σB), from the measured correlations.

![Bar chart of the merged network's activation spread relative to the original networks, per layer](results/activation_std_ratio_by_layer.png)

*Measured. For each hidden layer, the bar shows the averaged network's spread divided by the original networks' spread; 1 (dashed line) means no shrinking. Blue: plain average. Orange: average after weight matching. Both shrink with depth, and matching slows the decline.*

![Animation of the activation distributions narrowing layer by layer, then restored by REPAIR](results/variance-collapse-depth.gif)

*Illustration with measured numbers. Grey curves stand for the original networks' spread and blue curves for the averaged network after matching. The blue curves get narrower from layer 1 to layer 5 (and taller, because each curve keeps the same area); the number under each panel is the measured ratio. REPAIR then brings every layer back to 1.000. The bell shapes are drawn, not measured.*

**Result:**

| Layer | Mean ρ (A vs matched B) | One-layer prediction | Measured, after matching | Measured, plain average |
|---|---|---|---|---|
| 1 | 0.619 | 0.900 | 0.900 | 0.735 |
| 2 | 0.503 | 0.868 | 0.766 | 0.355 |
| 3 | 0.511 | 0.871 | 0.680 | 0.169 |
| 4 | 0.441 | 0.852 | 0.580 | 0.085 |
| 5 | 0.457 | 0.857 | 0.486 | 0.043 |

At layer 1 the prediction is exact, because the averaged layer is exactly the average of the two original layers. Deeper layers shrink more than one layer alone would explain, because each one also receives an already-shrunken input.

### Part 7: REPAIR

For each layer in turn, rescales and shifts every neuron of the averaged network so its mean and spread match the interpolated values of the two original networks. The change is folded into the layer's weights and bias, so the repaired network runs at the same cost. It is applied at every α, both after matching and, as a comparison, without matching.

![Test loss along the line for four averaging methods, log scale](results/loss_path_naive_matched_and_repair.png)

*Measured, logarithmic scale. Blue: plain average. Orange: REPAIR without matching. Green: matching only. Red: matching followed by REPAIR. Only the red curve stays essentially flat.*

**Result:** after REPAIR, the spread ratio is 1.000 in all five layers.

| Method | Loss barrier | Test accuracy at α = 0.5 |
|---|---|---|
| Plain average | 2.0277 | 67.92% |
| REPAIR only | 0.4008 | 90.28% |
| Matching only | 0.2145 | 95.80% |
| Matching + REPAIR | 0.0168 | 96.60% |

Matching plus REPAIR leaves 0.0168 / 0.2145 ≈ 8% of the barrier that matching alone leaves (worked out from the table).

### Part 8: a shared starting point

Trains two more pairs of networks with no matching or REPAIR: one pair with the same starting weights but different batch orders (3 epochs each), and one pair split from a parent that was trained for 1 epoch (then 2 more epochs each).

![Test loss along the line for independent, same-start and shared-epoch pairs, log scale](results/loss_path_shared_start_vs_independent.png)

*Measured, logarithmic scale. Blue: the two independently trained networks from part 3. Orange: two networks that shared only their starting weights. Green: two networks split after one shared epoch. The orange curve has only a small bump, and the green curve has none.*

**Result:**

| Pair | Accuracy of the two networks | Cosine similarity | Loss barrier | Test accuracy at α = 0.5 |
|---|---|---|---|---|
| Independent (part 3) | 96.87% / 97.19% | 0.004 | 2.0277 | 67.92% |
| Same start, different batch order | 97.02% / 96.79% | 0.847 | 0.0143 | 96.93% |
| Split after 1 shared epoch | 97.67% / 97.37% | 0.962 | 0.0000 | 97.76% |

For the shared-epoch pair the whole loss curve lies below the chord, so the barrier is 0, and the averaged network beats both of its parents.

## Limits

- One architecture (a small MLP with no normalisation layers), one dataset (MNIST) and one pair of seeds, so the exact numbers are indicative, not averages over many runs.
- The MLP is narrow (256 units per layer). The Git Re-Basin paper finds that wider networks reach lower barriers after matching.
- Residual networks, attention layers and normalisation layers add constraints on which reorderings are allowed; none of them are tested here.
- Only weight matching is used. Git Re-Basin also describes activation matching and a straight-through estimator.
- REPAIR needs forward passes over some data (5,000 unlabelled training images here), so it needs no training but does need data.
- The animations and the diagram are illustrations; only the numbers printed on them come from the experiment.

## Files

| Path | What it is |
|---|---|
| `model_merging_rebasin_repair.py` | All the experiment code, as notebook cells (`# %%` markers). |
| `model_merging_rebasin_repair.ipynb` | The same code as an executed notebook, with its outputs. |
| `results/model_merging_rebasin_repair_outputs.txt` | The printed output of every part. |
| `results/*.png` | The plots from parts 3, 5, 6, 7 and 8, and the permutation diagram. |
| `results/*.gif` | The three animations. |
| `animations/loss_mountain_vs_valley.py` | Manim scene for the loss-landscape animation. |
| `animations/rebasin_neuron_swap.py` | Manim scene for the neuron-matching animation. |
| `animations/variance_collapse_depth.py` | Manim scene for the variance-collapse animation. |
| `animations/build_same_function_two_wirings_diagram.py` | Writes the diagram source below. |
| `animations/same-function-two-wirings.excalidraw` | Diagram source; open it at excalidraw.com to edit or export. |
| `requirements.txt` | Pinned package versions. |

## Run it

Tested with Python 3.11.9 on a laptop CPU, where all parts together take about 2.5 to 3.5 minutes. The first run downloads MNIST (about 11 MB) into `./data/`.

```bash
pip install -r requirements.txt
jupyter notebook model_merging_rebasin_repair.ipynb
```

Or run the script directly (plots open in windows):

```bash
python model_merging_rebasin_repair.py
```

To re-render an animation (needs Manim and a LaTeX installation):

```bash
manim render -qm animations/loss_mountain_vs_valley.py LossMountainVsValley
manim render -qm animations/rebasin_neuron_swap.py RebasinNeuronSwap
manim render -qm animations/variance_collapse_depth.py VarianceCollapseDepth
```
