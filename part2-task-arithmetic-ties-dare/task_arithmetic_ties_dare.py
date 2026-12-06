# %% Setup: pinned installs, imports, seeds
# In a notebook: %pip install -q "torch==2.13.0" "torchvision==0.28.0" "numpy==2.3.3" "matplotlib==3.10.8"
# As a script: run `pip install -r requirements.txt` first.
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parameters_to_vector, vector_to_parameters
from torchvision import datasets

SEED = 0
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.set_num_threads(2)  # small matmuls: more threads only add overhead on a laptop CPU
device = "cpu"  # everything runs on CPU so every reader sees the same numbers


def load_images(train: bool) -> tuple[torch.Tensor, torch.Tensor]:
    ds = datasets.MNIST(root="./data", train=train, download=True)
    return ds.data.float().div(255.0).unsqueeze(1), ds.targets.clone()  # (N, 1, 28, 28) in [0, 1]


def gaussian_blur(x: torch.Tensor, sigma: float = 2.0, size: int = 9) -> torch.Tensor:
    r = torch.arange(size) - size // 2
    k = torch.exp(-r.float() ** 2 / (2 * sigma**2)); k = k / k.sum()
    return F.conv2d(x, (k[:, None] * k[None, :])[None, None], padding=size // 2)


def shift(x: torch.Tensor, pixels: int = 4) -> torch.Tensor:
    out = torch.zeros_like(x)
    out[..., pixels:, pixels:] = x[..., :-pixels, :-pixels]  # move down-right, fill with background
    return out


TRANSFORMS = {
    "plain": lambda x: x,
    "rotated": lambda x: torch.rot90(x, 1, dims=(-2, -1)),
    "inverted": lambda x: 1.0 - x,
    "blurred": gaussian_blur,
    "shifted": shift,
}
TASKS = ["rotated", "inverted", "blurred", "shifted"]  # the four skills the base model lacks
to_input = lambda x: ((x - 0.1307) / 0.3081).flatten(1)

train_img, train_lbl = load_images(train=True)
test_img, test_lbl = load_images(train=False)
TRAIN = {k: (to_input(f(train_img[:55000])), train_lbl[:55000]) for k, f in TRANSFORMS.items()}
VAL = {k: (to_input(f(train_img[55000:])), train_lbl[55000:]) for k, f in TRANSFORMS.items()}  # for choosing lambda
TEST = {k: (to_input(f(test_img)), test_lbl) for k, f in TRANSFORMS.items()}
print(f"torch {torch.__version__} | device={device}")
print(f"per set: train {tuple(TRAIN['plain'][0].shape)} | val {tuple(VAL['plain'][0].shape)} | test {tuple(TEST['plain'][0].shape)}")

fig, axes = plt.subplots(1, 5, figsize=(9, 2))
for ax, (name, f) in zip(axes, TRANSFORMS.items()):
    ax.imshow(f(test_img[:1])[0, 0], cmap="gray"); ax.set_title(name); ax.axis("off")
plt.tight_layout()
plt.show()

# %% Base, four fine-tunes and a multi-task model
WIDTH, DEPTH = 256, 5  # the same MLP as Part 1


class MLP(nn.Module):
    """784 -> 256 x 5 (ReLU) -> 10, as in Part 1."""

    def __init__(self) -> None:
        super().__init__()
        dims = [784] + [WIDTH] * DEPTH + [10]
        self.layers = nn.ModuleList(nn.Linear(i, o) for i, o in zip(dims[:-1], dims[1:]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers[:-1]:
            x = F.relu(layer(x))
        return self.layers[-1](x)


def train(model: MLP, X: torch.Tensor, y: torch.Tensor, epochs: int, lr: float, data_seed: int) -> MLP:
    gen = torch.Generator().manual_seed(data_seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(epochs):
        for idx in torch.randperm(len(X), generator=gen).split(256):
            loss = F.cross_entropy(model(X[idx]), y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    return model.eval()


@torch.no_grad()
def accuracy(model: MLP, data: dict) -> dict[str, float]:
    return {k: (model(X).argmax(1) == y).float().mean().item() for k, (X, y) in data.items()}


def from_vector(vec: torch.Tensor) -> MLP:
    """Build an MLP whose flattened parameters are `vec`."""
    model = MLP().eval()
    vector_to_parameters(vec, model.parameters())
    return model


def show(name: str, acc: dict[str, float]) -> None:
    cells = " ".join(f"{100 * acc[k]:6.1f}" for k in TRANSFORMS)
    print(f"{name:<22}{cells} | {100 * np.mean(list(acc.values())):5.1f}")


def train_base(extra_per_task: int) -> MLP:
    """Plain MNIST plus `extra_per_task` examples of each variant: a small stand-in for broad pretraining."""
    gen = torch.Generator().manual_seed(0)
    picks = {t: torch.randperm(55000, generator=gen)[:extra_per_task] for t in TASKS}
    X = torch.cat([TRAIN["plain"][0]] + [TRAIN[t][0][picks[t]] for t in TASKS])
    y = torch.cat([TRAIN["plain"][1]] + [TRAIN[t][1][picks[t]] for t in TASKS])
    torch.manual_seed(0)
    return train(MLP(), X, y, epochs=3, lr=1e-3, data_seed=0)


def finetune_all(start: torch.Tensor) -> dict[str, MLP]:
    """One fine-tune per task: 1 epoch at lr 3e-4 on that variant only, all from the same start."""
    return {t: train(from_vector(start.clone()), *TRAIN[t], epochs=1, lr=3e-4, data_seed=i + 1)
            for i, t in enumerate(TASKS)}


base = train_base(extra_per_task=2000)
theta_0 = parameters_to_vector(base.parameters()).detach()
finetuned = finetune_all(theta_0)
X_all = torch.cat([TRAIN[t][0] for t in TASKS]); y_all = torch.cat([TRAIN[t][1] for t in TASKS])
multitask = train(from_vector(theta_0.clone()), X_all, y_all, epochs=1, lr=3e-4, data_seed=9)  # same data and steps as all four fine-tunes together

print(f"{'test accuracy (%)':<22}" + " ".join(f"{k:>6}" for k in TRANSFORMS) + " |  mean")
show("base", accuracy(base, TEST))
for t, m in finetuned.items():
    show(f"fine-tuned: {t}", accuracy(m, TEST))
show("multi-task (all four)", accuracy(multitask, TEST))

# %% Same-basin check with Part 1's barrier
ALPHAS = np.linspace(0.0, 1.0, 11)


@torch.no_grad()
def mean_loss(model: MLP) -> float:
    """Test cross-entropy averaged over the five test sets (first 2,000 images of each, to save time)."""
    return float(np.mean([F.cross_entropy(model(X[:2000]), y[:2000]).item() for X, y in TEST.values()]))


def barrier(vec_1: torch.Tensor, vec_2: torch.Tensor) -> float:
    """Part 1's loss barrier: the largest rise of the loss above the chord along the straight line."""
    losses = np.array([mean_loss(from_vector((1 - a) * vec_1 + a * vec_2)) for a in ALPHAS])
    chord = (1 - ALPHAS) * losses[0] + ALPHAS * losses[-1]
    return float(np.max(losses - chord))


theta = {t: parameters_to_vector(m.parameters()).detach() for t, m in finetuned.items()}
print("loss barrier (mean test loss over the five sets)")
for t in TASKS:
    print(f"  base       <-> {t:<9}: {barrier(theta_0, theta[t]):.4f}")
for i, a in enumerate(TASKS):
    for b in TASKS[i + 1:]:
        print(f"  {a:<10} <-> {b:<9}: {barrier(theta[a], theta[b]):.4f}")
print("  Part 1, two independently trained networks: 2.0277")

# %% Task vectors and their geometry
tau = {t: theta[t] - theta_0 for t in TASKS}  # task vector: where fine-tuning moved the weights
print(f"parameters: {theta_0.numel():,} | ||theta_0|| = {theta_0.norm():.2f}")
for t in TASKS:
    print(f"  ||tau_{t:<8}|| = {tau[t].norm():.3f}  ({100 * tau[t].norm() / theta_0.norm():.1f}% of ||theta_0||)")

cos = torch.tensor([[F.cosine_similarity(tau[a], tau[b], dim=0).item() for b in TASKS] for a in TASKS])
print("\ncosine similarity between task vectors")
print(" " * 10 + "".join(f"{t:>10}" for t in TASKS))
for t, row in zip(TASKS, cos):
    print(f"{t:<10}" + "".join(f"{v:>10.3f}" for v in row))
off = cos[~torch.eye(len(TASKS), dtype=bool)]
print(f"off-diagonal: mean {off.mean():.3f}, max {off.max():.3f}")

# %% Task addition and the interference check
LAMBDAS = np.round(np.arange(0.1, 1.01, 0.1), 2)


def val_score(vec: torch.Tensor) -> float:
    return float(np.mean(list(accuracy(from_vector(vec), VAL).values())))


def best_lambda(direction: torch.Tensor, grid=LAMBDAS, start: torch.Tensor | None = None) -> float:
    """Pick the scale lambda for start + lambda * direction on held-out training images."""
    start = theta_0 if start is None else start
    return float(max(grid, key=lambda lam: val_score(start + lam * direction)))


@torch.no_grad()
def interference(start: torch.Tensor, vectors: dict[str, torch.Tensor]) -> None:
    """Accuracy on task t with its own vector alone, plus one other task's vector, plus all others."""
    print(f"{'task':<10}{'tau_t alone':>12}{'+ one other':>13}{'+ all others':>14}")
    for t in TASKS:
        X, y = TEST[t]
        acc_t = lambda vec: 100 * (from_vector(vec)(X).argmax(1) == y).float().mean().item()
        alone = acc_t(start + vectors[t])
        one = np.mean([acc_t(start + vectors[t] + vectors[o]) for o in TASKS if o != t])
        everything = acc_t(start + sum(vectors.values()))
        print(f"{t:<10}{alone:>12.1f}{one:>13.1f}{everything:>14.1f}")


def gain_kept(start: torch.Tensor, vectors: dict[str, torch.Tensor], merged_vec: torch.Tensor) -> None:
    """Share of each specialist's accuracy gain over the base that the merged model keeps."""
    base_acc, merged_acc = accuracy(from_vector(start), TEST), accuracy(from_vector(merged_vec), TEST)
    parts = []
    for t in TASKS:
        spec = accuracy(from_vector(start + vectors[t]), {t: TEST[t]})[t]
        parts.append(f"{t} {100 * (merged_acc[t] - base_acc[t]) / (spec - base_acc[t]):.0f}%")
    print("share of each specialist's gain kept by the merge: " + ", ".join(parts))


tau_sum = sum(tau.values())
lam_ta = best_lambda(tau_sum)
task_arith = from_vector(theta_0 + lam_ta * tau_sum)
print(f"lambda chosen on validation: {lam_ta}")
print(f"{'test accuracy (%)':<22}" + " ".join(f"{k:>6}" for k in TRANSFORMS) + " |  mean")
show("base", accuracy(base, TEST))
show("task arithmetic", accuracy(task_arith, TEST))
show("naive average", accuracy(from_vector(theta_0 + 0.25 * tau_sum), TEST))  # = mean of the four fine-tunes
show("multi-task model", accuracy(multitask, TEST))
gain_kept(theta_0, tau, theta_0 + lam_ta * tau_sum)

print("\ninterference check: accuracy on task t (%)")
interference(theta_0, tau)

# %% The same recipe from a base that lacks the features
plain_base = train_base(extra_per_task=0)  # plain digits only: no feature yet for rotated, inverted or shifted
plain_theta_0 = parameters_to_vector(plain_base.parameters()).detach()
plain_tau = {t: parameters_to_vector(m.parameters()).detach() - plain_theta_0 for t, m in finetune_all(plain_theta_0).items()}
plain_sum = sum(plain_tau.values())
lam_plain = best_lambda(plain_sum, start=plain_theta_0)
plain_cos = [F.cosine_similarity(plain_tau[a], plain_tau[b], dim=0).item() for i, a in enumerate(TASKS) for b in TASKS[i + 1:]]

print(f"mean cosine between task vectors: plain-only base {np.mean(plain_cos):.3f} | broad base {off.mean():.3f}")
print(f"{'test accuracy (%)':<22}" + " ".join(f"{k:>6}" for k in TRANSFORMS) + " |  mean")
show("plain-only base", accuracy(plain_base, TEST))
show(f"task arithmetic", accuracy(from_vector(plain_theta_0 + lam_plain * plain_sum), TEST))
print(f"(lambda = {lam_plain}; broad-base task arithmetic for comparison: "
      f"{100 * np.mean(list(accuracy(task_arith, TEST).values())):.1f} mean)")
gain_kept(plain_theta_0, plain_tau, plain_theta_0 + lam_plain * plain_sum)
print("\ninterference check from the plain-only base: accuracy on task t (%)")
interference(plain_theta_0, plain_tau)

# %% Task negation
lam_neg = [m * lam_ta for m in (0, 1, 2, 3, 5)]  # mu = lam_ta exactly removes what the merge added
merged = theta_0 + lam_ta * tau_sum
print(f"start: task-arithmetic model (lambda = {lam_ta}); subtract mu * tau_inverted")
print(f"{'mu':<8}" + " ".join(f"{k:>9}" for k in TRANSFORMS))
for mu in lam_neg:
    acc = accuracy(from_vector(merged - mu * tau["inverted"]), TEST)
    print(f"{mu:<8.2f}" + " ".join(f"{100 * acc[k]:>9.1f}" for k in TRANSFORMS))
print(f"base model, for reference: inverted {100 * accuracy(base, TEST)['inverted']:.1f}%")

# %% Interference and TIES-Merging
def trim(vec: torch.Tensor, keep: float = 0.2) -> torch.Tensor:
    """TIES step 1: keep the largest `keep` fraction of entries by magnitude, zero the rest."""
    k = int(keep * vec.numel())
    cutoff = vec.abs().kthvalue(vec.numel() - k).values
    return torch.where(vec.abs() > cutoff, vec, torch.zeros_like(vec))


def ties_merge(vectors: list[torch.Tensor], keep: float = 0.2) -> torch.Tensor:
    T = torch.stack([trim(v, keep) for v in vectors])               # (tasks, params)
    elected = torch.sign(T.sum(0))                                  # step 2: sign with the most total mass
    agree = (torch.sign(T) == elected) & (T != 0)                   # step 3: only entries that agree
    return (T * agree).sum(0) / agree.sum(0).clamp(min=1)           # disjoint mean


T = torch.stack([trim(tau[t]) for t in TASKS])
active = (T != 0).sum(0)
conflict = ((T > 0).any(0) & (T < 0).any(0))
print(f"entries kept per task: 20% | entries kept by 2+ tasks: {100 * (active >= 2).float().mean():.1f}% of all")
print(f"of those, tasks disagree in sign: {100 * conflict[active >= 2].float().mean():.1f}%")

tau_ties = ties_merge([tau[t] for t in TASKS])
idx = torch.nonzero(conflict).flatten()
idx = idx[T[:, idx].abs().sum(0).argsort(descending=True)[:4]]  # the four most contested entries
print("\nexample entries  " + " ".join(f"{t:>9}" for t in TASKS) + "    mean      TIES")
for j in idx:
    print(f"  #{j.item():<14}" + " ".join(f"{T[i, j]:>9.4f}" for i in range(len(TASKS)))
          + f" {T[:, j].mean():>8.4f}  {tau_ties[j]:>8.4f}")

LAMBDAS_TIES = np.round(np.arange(0.25, 3.01, 0.25), 2)  # TIES averages, so it needs a larger scale than a sum
lam_ties = best_lambda(tau_ties, LAMBDAS_TIES)
ties = from_vector(theta_0 + lam_ties * tau_ties)
print(f"\nlambda chosen on validation: {lam_ties}")
print(f"{'test accuracy (%)':<22}" + " ".join(f"{k:>6}" for k in TRANSFORMS) + " |  mean")
show("task arithmetic", accuracy(task_arith, TEST))
show("TIES", accuracy(ties, TEST))

# %% DARE drop-rate sweep
def dare(vec: torch.Tensor, p: float, gen: torch.Generator) -> torch.Tensor:
    """Drop each entry with probability p and rescale survivors by 1 / (1 - p), so E[result] = vec."""
    keep = torch.rand(vec.shape, generator=gen) >= p
    return vec * keep / (1 - p)


gen = torch.Generator().manual_seed(0)
t0 = tau["rotated"]
print("unbiasedness, on tau_rotated (50 random masks per p)")
print(f"{'p':<6}{'||dare|| / ||tau||':>20}{'theory':>9}{'rel. error of mean':>20}{'theory':>9}")
for p in [0.5, 0.9, 0.99]:
    draws = torch.stack([dare(t0, p, gen) for _ in range(50)])
    ratio = (draws.norm(dim=1) / t0.norm()).mean()
    err = (draws.mean(0) - t0).norm() / t0.norm()
    print(f"{p:<6}{ratio:>20.2f}{1 / np.sqrt(1 - p):>9.2f}{err:>20.3f}{np.sqrt(p / ((1 - p) * 50)):>9.3f}")

print("\nmean test accuracy over the five sets (%)")
print(f"{'p':<6}{'DARE + task arith.':>20}{'DARE + TIES':>14}")
dare_results = {}
for p in [0.0, 0.5, 0.9, 0.99]:
    gen = torch.Generator().manual_seed(1)
    dropped = [dare(tau[t], p, gen) for t in TASKS]
    s = sum(dropped); v = ties_merge(dropped)
    m_ta = from_vector(theta_0 + best_lambda(s) * s)
    m_ties = from_vector(theta_0 + best_lambda(v, LAMBDAS_TIES) * v)
    dare_results[p] = (accuracy(m_ta, TEST), accuracy(m_ties, TEST))
    print(f"{p:<6}{100 * np.mean(list(dare_results[p][0].values())):>20.1f}{100 * np.mean(list(dare_results[p][1].values())):>14.1f}")

# %% Final comparison
specialists = {"plain": accuracy(base, TEST)["plain"]} | {t: accuracy(finetuned[t], TEST)[t] for t in TASKS}
rows = {
    "base": accuracy(base, TEST),
    "specialists*": specialists,
    "multi-task model": accuracy(multitask, TEST),
    "naive average": accuracy(from_vector(theta_0 + 0.25 * tau_sum), TEST),
    "task arithmetic": accuracy(task_arith, TEST),
    "TIES": accuracy(ties, TEST),
    "DARE(0.9) + TA": dare_results[0.9][0],
    "DARE(0.9) + TIES": dare_results[0.9][1],
}
print(f"{'test accuracy (%)':<22}" + " ".join(f"{k:>6}" for k in TRANSFORMS) + " |  mean")
for name, acc in rows.items():
    show(name, acc)
print("* each fine-tune on its own task; the base model on plain digits")

means = [100 * np.mean(list(a.values())) for a in rows.values()]
worst = [100 * min(a.values()) for a in rows.values()]
fig, ax = plt.subplots(figsize=(9, 3.8))
y = np.arange(len(rows))[::-1]
ax.barh(y, means, color=["#9e9e9e", "#4c72b0", "#4c72b0"] + ["#dd8452"] * 5, label="mean over five test sets")
ax.scatter(worst, y, color="black", zorder=3, s=18, label="worst test set")
for yi, m in zip(y, means):
    ax.text(m + 0.3, yi, f"{m:.1f}", va="center", fontsize=8)
ax.set_yticks(y, list(rows)); ax.set_xlim(75, 100); ax.set_xlabel("test accuracy (%)")
ax.set_title("Merged models (orange) against the references (grey, blue)")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
plt.tight_layout()
plt.show()
