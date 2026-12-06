# %% Setup: pinned installs, imports, seeds
# In a notebook: %pip install -q "torch==2.13.0" "torchvision==0.28.0" "numpy==2.3.3" "scipy==1.16.2" "matplotlib==3.10.8"
# As a script: run `pip install -r requirements.txt` first.
import copy
import math
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torchvision import datasets

SEED = 0
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.set_num_threads(2)  # small matmuls: more threads only add overhead on a laptop CPU
device = "cpu"  # everything runs on CPU so every reader sees the same numbers
torch.set_printoptions(precision=4, sci_mode=False)


def load_mnist(train: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Whole MNIST split as one normalised (N, 784) float tensor plus its labels."""
    ds = datasets.MNIST(root="./data", train=train, download=True)
    x = ds.data.float().div(255.0).view(-1, 784)
    return (x - 0.1307) / 0.3081, ds.targets.clone()


X_train, y_train = load_mnist(train=True)
X_test, y_test = load_mnist(train=False)
print(f"torch {torch.__version__} | device={device}")
print(f"train {tuple(X_train.shape)} | test {tuple(X_test.shape)}")

# %% Train two 5x256 MLPs on MNIST from different seeds
WIDTH, DEPTH = 256, 5  # 5 hidden ReLU layers of 256 units, no normalisation layers


class MLP(nn.Module):
    """784 -> 256 x 5 (ReLU) -> 10, built from plain Linear layers so permutations are easy."""

    def __init__(self, width: int = WIDTH, depth: int = DEPTH) -> None:
        super().__init__()
        dims = [784] + [width] * depth + [10]
        self.layers = nn.ModuleList(nn.Linear(i, o) for i, o in zip(dims[:-1], dims[1:]))

    def forward(self, x: torch.Tensor, return_preacts: bool = False):
        preacts = []
        for layer in self.layers[:-1]:
            x = layer(x)
            preacts.append(x)  # pre-activations: what REPAIR will measure later
            x = F.relu(x)
        logits = self.layers[-1](x)
        return (logits, preacts) if return_preacts else logits


def make_model(init_seed: int) -> MLP:
    torch.manual_seed(init_seed)  # the seed fixes the random initialisation
    return MLP()


def train(model: MLP, data_seed: int, epochs: int = 3, lr: float = 1e-3, batch_size: int = 256) -> MLP:
    """Plain Adam on cross-entropy; data_seed controls the order the batches arrive in."""
    gen = torch.Generator().manual_seed(data_seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(epochs):
        for idx in torch.randperm(len(X_train), generator=gen).split(batch_size):
            loss = F.cross_entropy(model(X_train[idx]), y_train[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


@torch.no_grad()
def evaluate(model: MLP) -> tuple[float, float]:
    """Test cross-entropy and test accuracy."""
    logits = model(X_test)
    return F.cross_entropy(logits, y_test).item(), (logits.argmax(1) == y_test).float().mean().item()


def flat(model: MLP) -> torch.Tensor:
    return torch.cat([p.detach().flatten() for p in model.parameters()])


model_a = train(make_model(init_seed=1), data_seed=1)
model_b = train(make_model(init_seed=2), data_seed=2)
for name, m in [("model A", model_a), ("model B", model_b)]:
    loss, acc = evaluate(m)
    print(f"{name}: test loss {loss:.4f} | test acc {acc:.2%}")
print(f"parameters per model: {flat(model_a).numel():,}")
print(f"cosine(theta_A, theta_B) = {F.cosine_similarity(flat(model_a), flat(model_b), dim=0):.4f}")

# %% Naive linear interpolation
ALPHAS = np.linspace(0.0, 1.0, 21)


def interpolate(sd_a: dict, sd_b: dict, alpha: float) -> MLP:
    """theta(alpha) = (1 - alpha) theta_A + alpha theta_B, so alpha=0 is A and alpha=1 is B."""
    model = MLP()
    model.load_state_dict({k: (1 - alpha) * sd_a[k] + alpha * sd_b[k] for k in sd_a})
    return model.eval()


def interp_curve(model_1: MLP, model_2: MLP, fix=None) -> tuple[np.ndarray, np.ndarray]:
    """Test loss and accuracy along the straight line; `fix` optionally post-processes each midpoint."""
    sd_1, sd_2 = model_1.state_dict(), model_2.state_dict()
    losses, accs = [], []
    for alpha in ALPHAS:
        model = interpolate(sd_1, sd_2, alpha)
        if fix is not None:
            model = fix(model, alpha)
        loss, acc = evaluate(model)
        losses.append(loss)
        accs.append(acc)
    return np.array(losses), np.array(accs)


def barrier(values: np.ndarray) -> float:
    """Largest height of the curve above the straight chord joining its two endpoints."""
    chord = (1 - ALPHAS) * values[0] + ALPHAS * values[-1]
    return float(np.max(values - chord))


naive_loss, naive_acc = interp_curve(model_a, model_b)
mid = len(ALPHAS) // 2
print(f"midpoint (alpha=0.5): test loss {naive_loss[mid]:.4f} | test acc {naive_acc[mid]:.2%}")
print(f"loss barrier  B = {barrier(naive_loss):.4f}")
print(f"error barrier   = {barrier(1 - naive_acc):.2%} (accuracy points lost above the chord)")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
ax1.plot(ALPHAS, naive_loss, "o-", label="interpolated model")
ax1.plot(ALPHAS, (1 - ALPHAS) * naive_loss[0] + ALPHAS * naive_loss[-1], "k--", label="chord")
ax1.set(xlabel=r"$\alpha$  (0 = model A, 1 = model B)", ylabel="test loss", title="Loss along the straight line")
ax1.legend()
ax2.plot(ALPHAS, 100 * naive_acc, "o-", color="C3")
ax2.set(xlabel=r"$\alpha$", ylabel="test accuracy (%)", title="Accuracy along the straight line")
plt.tight_layout()
plt.show()

# %% Permutation symmetry check
def permute(model: MLP, perms: list[torch.Tensor]) -> MLP:
    """Apply W_l -> P_l W_l P_{l-1}^T and b_l -> P_l b_l; perms[l] reorders hidden layer l."""
    out = copy.deepcopy(model)
    with torch.no_grad():
        for l, perm in enumerate(perms):
            out.layers[l].weight.copy_(out.layers[l].weight[perm])  # rows: P_l W_l
            out.layers[l].bias.copy_(out.layers[l].bias[perm])
            out.layers[l + 1].weight.copy_(out.layers[l + 1].weight[:, perm])  # next layer's columns: P_l^T
    return out


gen = torch.Generator().manual_seed(0)
random_perms = [torch.randperm(WIDTH, generator=gen) for _ in range(DEPTH)]
model_b_shuffled = permute(model_b, random_perms)

with torch.no_grad():
    max_diff = (model_b(X_test) - model_b_shuffled(X_test)).abs().max().item()
moved = torch.cat([p != torch.arange(WIDTH) for p in random_perms]).float().mean().item()
print(f"hidden units moved to a new slot:   {moved:.1%}")
print(f"cosine(theta_B, shuffled theta_B):  {F.cosine_similarity(flat(model_b), flat(model_b_shuffled), dim=0):.4f}")
print(f"max |logit difference| on test set: {max_diff:.2e}")
print(f"test acc original / shuffled:       {evaluate(model_b)[1]:.2%} / {evaluate(model_b_shuffled)[1]:.2%}")
log10_copies = DEPTH * math.lgamma(WIDTH + 1) / math.log(10)
print(f"functionally identical copies of one net: ({WIDTH}!)^{DEPTH} ~ 10^{log10_copies:.0f}")

# %% Git Re-Basin weight matching
def weight_matching(model_a: MLP, model_b: MLP, max_sweeps: int = 30, seed: int = 0):
    """Coordinate ascent: solve one layer's linear assignment problem at a time (exact LAP solver)."""
    wa = [l.weight.detach() for l in model_a.layers]
    wb = [l.weight.detach() for l in model_b.layers]
    ba = [l.bias.detach() for l in model_a.layers]
    bb = [l.bias.detach() for l in model_b.layers]
    perms = [torch.arange(WIDTH) for _ in range(DEPTH)]
    gen = torch.Generator().manual_seed(seed)
    history = [F.cosine_similarity(flat(model_a), flat(model_b), dim=0).item()]
    for _ in range(max_sweeps):
        changed = False
        for l in torch.randperm(DEPTH, generator=gen).tolist():
            w_in_b = wb[l] if l == 0 else wb[l][:, perms[l - 1]]  # B's incoming weights, previous layer already aligned
            w_out_b = wb[l + 1] if l == DEPTH - 1 else wb[l + 1][perms[l + 1]]  # B's outgoing weights, next layer aligned
            # similarity[i, j]: how well A's unit i matches B's unit j (incoming + bias + outgoing weights)
            similarity = wa[l] @ w_in_b.T + torch.outer(ba[l], bb[l]) + wa[l + 1].T @ w_out_b
            _, cols = linear_sum_assignment(similarity.numpy(), maximize=True)
            cols = torch.as_tensor(cols)
            if not torch.equal(cols, perms[l]):
                perms[l], changed = cols, True
        history.append(F.cosine_similarity(flat(model_a), flat(permute(model_b, perms)), dim=0).item())
        if not changed:
            break
    return perms, history


matched_perms, cos_history = weight_matching(model_a, model_b)
model_b_aligned = permute(model_b, matched_perms)
print("cosine(theta_A, P theta_B) per sweep:", " -> ".join(f"{c:.3f}" for c in cos_history))
print(f"aligned B still computes the same function: test acc {evaluate(model_b_aligned)[1]:.2%}")

aligned_loss, aligned_acc = interp_curve(model_a, model_b_aligned)
print(f"midpoint test acc: naive {naive_acc[mid]:.2%} -> aligned {aligned_acc[mid]:.2%}")
print(f"loss barrier:      naive {barrier(naive_loss):.4f} -> aligned {barrier(aligned_loss):.4f}")

fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.plot(ALPHAS, naive_loss, "o-", label="naive (A, B)")
ax.plot(ALPHAS, aligned_loss, "s-", label="weight-matched (A, P·B)")
ax.set(xlabel=r"$\alpha$", ylabel="test loss", title="Aligning neurons before averaging")
ax.legend()
plt.tight_layout()
plt.show()

# %% Variance-collapse diagnosis at alpha = 0.5
X_stats = X_train[:5000]  # a few thousand training images are enough for per-neuron statistics


@torch.no_grad()
def preacts(model: MLP, x: torch.Tensor = X_stats) -> list[torch.Tensor]:
    return model(x, return_preacts=True)[1]


def std_ratio(merged: MLP, model_1: MLP, model_2: MLP) -> list[float]:
    """Per layer: mean over neurons of std(merged) / average std of the two endpoints."""
    ratios = []
    for zm, z1, z2 in zip(preacts(merged), preacts(model_1), preacts(model_2)):
        endpoint_std = (z1.std(0) + z2.std(0)) / 2
        alive = endpoint_std > 1e-6  # skip neurons that never vary
        ratios.append((zm.std(0)[alive] / endpoint_std[alive]).mean().item())
    return ratios


merged_naive = interpolate(model_a.state_dict(), model_b.state_dict(), 0.5)
merged_aligned = interpolate(model_a.state_dict(), model_b_aligned.state_dict(), 0.5)
naive_ratio = std_ratio(merged_naive, model_a, model_b)
aligned_ratio = std_ratio(merged_aligned, model_a, model_b_aligned)

print("layer | mean rho (A vs P·B) | one-layer prediction | measured (aligned) | measured (naive)")
for l, (za, zb) in enumerate(zip(preacts(model_a), preacts(model_b_aligned))):
    sa, sb = za.std(0), zb.std(0)
    alive = (sa > 1e-6) & (sb > 1e-6)
    za_c, zb_c = za - za.mean(0), zb - zb.mean(0)
    rho = (za_c * zb_c).mean(0) / (za_c.pow(2).mean(0).sqrt() * zb_c.pow(2).mean(0).sqrt() + 1e-12)
    # std of (z_A + z_B)/2 if the inputs were the endpoints' own inputs: sqrt(sa^2 + sb^2 + 2 rho sa sb) / 2
    predicted = (torch.sqrt(sa**2 + sb**2 + 2 * rho * sa * sb) / 2 / ((sa + sb) / 2))[alive].mean().item()
    print(f"  {l + 1}   |       {rho[alive].mean():.3f}         |        {predicted:.3f}         |"
          f"       {aligned_ratio[l]:.3f}        |      {naive_ratio[l]:.3f}")

fig, ax = plt.subplots(figsize=(6.5, 3.6))
layers = np.arange(1, DEPTH + 1)
ax.bar(layers - 0.18, naive_ratio, width=0.36, label="naive midpoint")
ax.bar(layers + 0.18, aligned_ratio, width=0.36, label="aligned midpoint")
ax.axhline(1.0, color="k", ls="--", lw=1, label="no collapse")
ax.set(xlabel="hidden layer", ylabel="std(merged) / std(endpoints)", title="Activation std shrinks with depth", ylim=(0, 1.1))
ax.legend()
plt.tight_layout()
plt.show()

# %% REPAIR
@torch.no_grad()
def repair(merged: MLP, model_1: MLP, model_2: MLP, alpha: float, x: torch.Tensor = X_stats) -> MLP:
    """Per neuron, rescale and shift pre-activations so mean/std match the interpolated endpoint statistics."""
    z1, z2 = preacts(model_1, x), preacts(model_2, x)
    fixed = copy.deepcopy(merged)
    for l in range(DEPTH):
        zm = preacts(fixed, x)[l]  # re-measure: fixing earlier layers changes this layer's input
        mu_goal = (1 - alpha) * z1[l].mean(0) + alpha * z2[l].mean(0)
        std_goal = (1 - alpha) * z1[l].std(0) + alpha * z2[l].std(0)
        scale = std_goal / (zm.std(0) + 1e-8)
        layer = fixed.layers[l]
        layer.weight.mul_(scale[:, None])  # folded into W and b: no extra cost at inference
        layer.bias.copy_((layer.bias - zm.mean(0)) * scale + mu_goal)
    return fixed


merged_repaired = repair(merged_aligned, model_a, model_b_aligned, 0.5)
print("std ratio per layer after REPAIR:", " ".join(f"{r:.3f}" for r in std_ratio(merged_repaired, model_a, model_b_aligned)))

repaired_loss, repaired_acc = interp_curve(model_a, model_b_aligned, fix=lambda m, a: repair(m, model_a, model_b_aligned, a))
naive_rep_loss, naive_rep_acc = interp_curve(model_a, model_b, fix=lambda m, a: repair(m, model_a, model_b, a))

rows = [("naive", naive_loss, naive_acc), ("naive + REPAIR", naive_rep_loss, naive_rep_acc),
        ("aligned", aligned_loss, aligned_acc), ("aligned + REPAIR", repaired_loss, repaired_acc)]
print(f"\n{'method':<18}| loss barrier | midpoint acc")
for name, loss, acc in rows:
    print(f"{name:<18}|    {barrier(loss):.4f}    |   {acc[mid]:.2%}")

fig, ax = plt.subplots(figsize=(6.5, 3.8))
for (name, loss, _), marker in zip(rows, "o^sD"):
    ax.plot(ALPHAS, loss, marker + "-", label=name, ms=4)
ax.set(xlabel=r"$\alpha$", ylabel="test loss", title="Alignment + REPAIR flattens the path", yscale="log")
ax.legend()
plt.tight_layout()
plt.show()

# %% Shared-checkpoint bridge
parent = train(make_model(init_seed=3), data_seed=3, epochs=1)  # one shared epoch, then split
child_1 = train(copy.deepcopy(parent), data_seed=10, epochs=2)
child_2 = train(copy.deepcopy(parent), data_seed=11, epochs=2)
twin_1 = train(make_model(init_seed=4), data_seed=20)  # same initialisation, different data order
twin_2 = train(make_model(init_seed=4), data_seed=21)

pairs = [("independent (cell 3)", model_a, model_b), ("same init, different data order", twin_1, twin_2),
         ("spawned after 1 shared epoch", child_1, child_2)]
print(f"{'pair':<33}| acc 1 / acc 2   | cosine | loss barrier | midpoint acc")
curves = []
for name, m1, m2 in pairs:
    loss, acc = (naive_loss, naive_acc) if m1 is model_a else interp_curve(m1, m2)
    curves.append((name, loss))
    cos = F.cosine_similarity(flat(m1), flat(m2), dim=0)
    print(f"{name:<33}| {acc[0]:.2%} / {acc[-1]:.2%} | {cos:.3f}  |    {barrier(loss):.4f}    |   {acc[mid]:.2%}")

fig, ax = plt.subplots(figsize=(6.5, 3.8))
for (name, loss), marker in zip(curves, "o^s"):
    ax.plot(ALPHAS, loss, marker + "-", label=name, ms=4)
ax.set(xlabel=r"$\alpha$", ylabel="test loss", title="A shared start needs no alignment", yscale="log")
ax.legend()
plt.tight_layout()
plt.show()
