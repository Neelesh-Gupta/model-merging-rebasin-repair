# Part 2: adding and subtracting fine-tuned networks (task arithmetic, TIES and DARE)

This experiment takes one base network and fine-tunes four copies of it, each on a different version of the MNIST digits: rotated, colour-inverted, blurred and shifted. The change each fine-tune made to the weights is treated as a vector (a "task vector"). The code adds these vectors to combine skills, subtracts one to remove a skill, and tries two methods built for merging many models, TIES-Merging and DARE. Everything is compared against one model trained on all four tasks at once. It continues [Part 1](../part1-git-rebasin-repair/), which showed that networks started from the same point can be averaged cleanly.

## What the code does

1. Builds the four task versions of MNIST and trains a base network, four fine-tunes and a multi-task model.
2. Checks with Part 1's loss barrier that all fine-tunes sit in one basin, then measures the task vectors' lengths and angles.
3. Adds the task vectors (task arithmetic), checks how much they interfere, and repeats everything from a base that has only seen plain digits.
4. Subtracts one task vector (task negation) and tries TIES-Merging and a DARE drop-rate sweep.
5. Compares every merge against the base, the four specialists and the multi-task model.

## Blog post

[When Fine-Tuned Networks Add Up, and When They Collide: Task Arithmetic, TIES and DARE](https://neelesh-gupta.github.io/neeleshgupta.github.io/blog/2026/task-arithmetic-ties-dare/)

## Words used here

| Term | Meaning |
|---|---|
| Base model (θ₀) | The starting network. Here: Part 1's MLP trained on plain MNIST plus 2,000 examples of each transformed version, a small stand-in for a broadly pretrained model. |
| Plain-only base | The same MLP trained on plain digits only, used as a contrast. |
| Fine-tune / specialist | A copy of the base trained for one epoch on one task version. |
| Task vector (τᵢ) | Fine-tuned weights minus base weights: τᵢ = θᵢ − θ₀. |
| Task arithmetic | Merging by θ₀ + λ · (sum of task vectors). With λ = 1/4 this is the plain average of the four fine-tunes. |
| λ (lambda) | The merge scale, chosen on 5,000 held-out validation images per set. |
| Task negation | Subtracting a task vector to remove that skill. |
| Loss barrier | Part 1's measure: how far the loss along the straight line between two networks rises above the line joining their end losses. 0 means no hill. |
| Cosine similarity | The cosine of the angle between two task vectors: 1 same direction, 0 perpendicular. |
| Share of gain kept | (merged − base) / (specialist − base) on a specialist's own task. |
| TIES-Merging | Keep each task vector's largest 20% of entries, pick the majority sign for every entry, and average only the values that agree with it. |
| DARE | Drop each entry with probability p and multiply the rest by 1/(1 − p), so the vector stays right on average. |
| Multi-task model | One copy of the base trained on all four task versions together, with the same data and steps as the four fine-tunes combined. |

## How it works

![Flowchart of the three merging recipes](results/merge-recipes.png)

*Diagram (not data). The four task vectors go either straight to a sum (task arithmetic) or through TIES-Merging's trim, sign-election and averaging steps. DARE can be applied first to either recipe. Every path ends with one scale λ chosen on validation data.*

![Animation of task vectors as arrows from the base model](results/task-vector-arithmetic.gif)

*Illustration (not data). Task vectors drawn as arrows from the base θ₀ inside one valley of the loss surface. Added at full length, their sum leaves the valley; scaled down to λ = 0.2 (the value the experiment chose), it stays inside and moves partway toward every task. The dashed arrow shows negation. The real vectors have 466,698 entries.*

## What each part of the code does

### Part 1: setup

Pins package versions, fixes the seeds, loads MNIST and builds the five versions of every image (55,000 training, 5,000 validation and 10,000 test images each).

![One MNIST digit in its five versions](results/mnist_digit_in_five_versions.png)

*Data. One test digit (a 7) shown plain, rotated by 90 degrees, colour-inverted, blurred and shifted four pixels down and right. The label stays the same; only the input changes.*

### Part 2: base, four fine-tunes and a multi-task model

Trains the base (3 epochs), one fine-tune per task (1 epoch each at learning rate 3e-4) and the multi-task model.

**Result:** test accuracy (%)

| Model | plain | rotated | inverted | blurred | shifted | mean |
|---|---|---|---|---|---|---|
| base | 97.3 | 80.0 | 83.0 | 93.7 | 87.1 | 88.2 |
| fine-tuned: rotated | 65.0 | 95.7 | 70.2 | 47.0 | 77.0 | 71.0 |
| fine-tuned: inverted | 93.3 | 70.9 | 95.6 | 83.3 | 84.0 | 85.4 |
| fine-tuned: blurred | 95.8 | 65.0 | 75.9 | 97.0 | 87.4 | 84.2 |
| fine-tuned: shifted | 95.4 | 67.7 | 43.3 | 89.2 | 96.2 | 78.4 |
| multi-task | 95.0 | 95.4 | 95.7 | 96.3 | 95.3 | 95.5 |

### Part 3: same-basin check

Measures Part 1's loss barrier (mean test loss over the five sets, first 2,000 images of each, 11 points along each line) between the base and every fine-tune and between every pair of fine-tunes.

**Result:** every barrier is 0.0000, against 2.0277 for Part 1's two independently trained networks.

### Part 4: task vectors

Computes τᵢ = θᵢ − θ₀ for each task, their lengths and the cosines between them.

**Result:** the task vectors are 8.5% to 12.8% as long as the base weights. Their cosines range from 0.013 to 0.099 (mean 0.056), so they are close to perpendicular.

### Part 5: task arithmetic and the interference check

Chooses λ on validation, merges, and scores each task with its own vector alone, with one other vector added (averaged over the three choices) and with all three others added.

**Result:** λ = 0.2. The merge reaches 91.0% on average (plain average of the fine-tunes: also 91.0%), against 88.2% for the base and 95.5% for the multi-task model. It keeps 31% (rotated), 35% (inverted), 22% (blurred) and 41% (shifted) of each specialist's gain over the base.

| Task | own vector alone | + one other | + all others |
|---|---|---|---|
| rotated | 95.7 | 87.8 | 45.9 |
| inverted | 95.6 | 53.0 | 30.5 |
| blurred | 97.0 | 77.7 | 23.6 |
| shifted | 96.2 | 91.6 | 59.7 |

### Part 6: the same recipe from a plain-only base

Repeats Parts 2 to 5 from a base trained on plain digits only.

**Result:** the plain-only base scores 39.4% on average (11.7%, 4.7% and 7.2% on rotated, inverted and shifted). Its task vectors are even closer to perpendicular (mean cosine 0.022), yet task arithmetic (λ = 0.4) reaches only 48.8%, and plain digits fall from 97.2% to 81.1%. Shares of gain kept: 37%, 4%, −32% and 40%.

### Part 7: task negation

Subtracts μ · τ_inverted from the merged model of Part 5.

**Result:** test accuracy (%)

| μ | plain | rotated | inverted | blurred | shifted |
|---|---|---|---|---|---|
| 0.00 | 97.2 | 84.9 | 87.4 | 94.4 | 90.9 |
| 0.20 | 97.4 | 85.2 | 85.3 | 94.6 | 90.6 |
| 0.40 | 97.2 | 85.5 | 82.0 | 94.3 | 90.1 |
| 0.60 | 97.0 | 84.7 | 77.5 | 93.6 | 89.2 |
| 1.00 | 95.7 | 81.1 | 60.5 | 90.3 | 85.0 |

The base model scores 83.0% on inverted digits, so from μ = 0.40 on, the inverted skill is below the base.

### Part 8: interference and TIES-Merging

Keeps each task vector's top 20% of entries, counts sign conflicts, and merges with TIES (λ chosen on validation).

![Animation of TIES-Merging on twenty entries](results/ties-sign-election.gif)

*Illustration (not data). Twenty entries of four task vectors, blue for positive changes and red for negative ones. A plain average lets opposite signs cancel. TIES keeps each task's largest changes, picks the majority sign for each entry and averages only the agreeing values, so the merged values stay at full size. The bar heights are made up for the picture.*

**Result:** 20.4% of entries are kept by two or more tasks, and 49.1% of those disagree in sign. Both are close to what independent tasks would give (about 18% and 54%, worked out from the 20% keep rate and coin-flip signs). TIES (λ = 0.5) scores 90.3% on average, against 91.0% for task arithmetic.

### Part 9: DARE drop-rate sweep

Checks DARE's maths on τ_rotated with 50 random masks, then merges with DARE followed by task arithmetic or TIES.

**Result:**

| p | length ratio (theory) | error of the mean (theory) | DARE + task arithmetic | DARE + TIES |
|---|---|---|---|---|
| 0.0 | | | 91.0 | 90.3 |
| 0.5 | 1.41 (1.41) | 0.141 (0.141) | 90.9 | 90.6 |
| 0.9 | 3.16 (3.16) | 0.424 (0.424) | 90.9 | 90.9 |
| 0.99 | 9.97 (10.00) | 1.406 (1.407) | 89.8 | 86.5 |

The last two columns are mean test accuracy (%) over the five sets.

### Part 10: final comparison

![Mean and worst-set accuracy of every model](results/accuracy_of_merges_vs_references.png)

*Measured. Bars are each model's mean test accuracy over the five sets; black dots are its accuracy on its weakest set. Grey: the base. Blue: the specialists (each fine-tune on its own task, the base on plain digits) and the multi-task model. Orange: the five merged models. The axis starts at 75%.*

**Result:**

| Model | plain | rotated | inverted | blurred | shifted | mean |
|---|---|---|---|---|---|---|
| base | 97.3 | 80.0 | 83.0 | 93.7 | 87.1 | 88.2 |
| specialists | 97.3 | 95.7 | 95.6 | 97.0 | 96.2 | 96.3 |
| multi-task model | 95.0 | 95.4 | 95.7 | 96.3 | 95.3 | 95.5 |
| naive average | 96.9 | 85.4 | 87.5 | 94.0 | 91.3 | 91.0 |
| task arithmetic | 97.2 | 84.9 | 87.4 | 94.4 | 90.9 | 91.0 |
| TIES | 96.6 | 84.1 | 85.7 | 93.4 | 91.6 | 90.3 |
| DARE (p = 0.9) + task arithmetic | 97.0 | 84.7 | 87.9 | 94.1 | 91.0 | 90.9 |
| DARE (p = 0.9) + TIES | 96.8 | 85.0 | 87.5 | 93.6 | 91.4 | 90.9 |

## Limits

- One small MLP (5 hidden layers of 256 units), four tasks made from one dataset with one shared label set, and one seed per training run. Differences under about a point (for example TIES against task arithmetic) should not be over-read.
- The fine-tunes change every weight. Large pretrained models fine-tuned with small learning rates or adapters give smaller, more redundant task vectors, which is where TIES and DARE were developed and reported to help.
- The broad base is a rough stand-in for pretraining (2,000 examples per task).
- Weight disentanglement is only probed cheaply (the interference check); linearised fine-tuning is not run.
- Part 1's REPAIR is not applied to these merges.
- The animations and the diagram are illustrations; only the numbers quoted on them come from the experiment.

## Files

| Path | What it is |
|---|---|
| `task_arithmetic_ties_dare.py` | All the experiment code, as notebook cells (`# %%` markers). |
| `task_arithmetic_ties_dare.ipynb` | The same code as an executed notebook, with its outputs. |
| `results/task_arithmetic_ties_dare_outputs.txt` | The printed output of every part. |
| `results/*.png` | The digit strip, the final comparison chart and the merge-recipes diagram. |
| `results/*.gif` | The two animations. |
| `animations/task_vector_arithmetic.py` | Manim scene for the task-vector animation. |
| `animations/ties_sign_election.py` | Manim scene for the TIES animation. |
| `animations/merge-recipes.mmd` | Mermaid source of the merge-recipes diagram. |
| `requirements.txt` | Pinned package versions. |

## Run it

Tested with Python 3.11.9 on a laptop CPU, where all parts together take roughly 1.5 to 5 minutes depending on load. The first run downloads MNIST (about 11 MB) into `./data/`.

```bash
pip install -r requirements.txt
jupyter notebook task_arithmetic_ties_dare.ipynb
```

Or run the script directly (plots open in windows):

```bash
python task_arithmetic_ties_dare.py
```

To re-render an animation (needs Manim and a LaTeX installation):

```bash
manim render -qm animations/task_vector_arithmetic.py TaskVectorArithmetic
manim render -qm animations/ties_sign_election.py TiesSignElection
```
