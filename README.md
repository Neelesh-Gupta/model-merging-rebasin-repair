# Model merging: when averaging neural networks works

Code, results and animations for a two-part blog series on merging neural networks by averaging or adding their weights. Both parts use the same small MLP (5 hidden layers of 256 ReLU units) on MNIST and run on a laptop CPU in a few minutes.

| Part | Question | Folder | Blog post |
|---|---|---|---|
| 1 | Why does averaging two independently trained networks fail, and how do neuron matching (Git Re-Basin) and REPAIR fix it? | [`part1-git-rebasin-repair/`](part1-git-rebasin-repair/) | [Why Averaging Two Neural Networks Fails, and How Git Re-Basin and REPAIR Fix It](https://neelesh-gupta.github.io/neeleshgupta.github.io/blog/2026/model-merging-rebasin-repair/) |
| 2 | When can fine-tunes of one base be added and subtracted as task vectors, and what do TIES-Merging and DARE change? | [`part2-task-arithmetic-ties-dare/`](part2-task-arithmetic-ties-dare/) | [When Fine-Tuned Networks Add Up, and When They Collide: Task Arithmetic, TIES and DARE](https://neelesh-gupta.github.io/neeleshgupta.github.io/blog/2026/task-arithmetic-ties-dare/) |

## How the two parts connect

Part 1 shows that two networks trained from different random seeds average badly (the midpoint scores 67.9% while both networks score about 97%), because their hidden neurons are stored in different orders and because averaging shrinks activations. Matching the neurons and rescaling them brings the midpoint back to 96.6%. Networks that start from the same weights need no fix at all.

Part 2 builds on that last result. Fine-tunes of one base share a basin, so the change each one made (its task vector) can be added or subtracted. Whether that works depends on the base: from a base that has seen a little of every task, adding the task vectors raises mean accuracy from 88.2% to 91.0% without meaningfully hurting any task, while from a base that only knows plain digits it damages what the base knew. A model trained on all tasks together still scores 95.5%.

Each folder has its own README with every result, plot and animation explained, its own `requirements.txt`, and instructions to run it.

## Run either part

```bash
cd part1-git-rebasin-repair        # or part2-task-arithmetic-ties-dare
pip install -r requirements.txt
jupyter notebook
```

Tested with Python 3.11.9. MNIST (about 11 MB) is downloaded into `./data/` on the first run.
