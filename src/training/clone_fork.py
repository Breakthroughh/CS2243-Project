"""Diagnostic, no training: where along the reverse process is the action chunk decided? (Biroli et al. 2024, cloning.)
Dims: B batch, P action horizon, A action (7), K noise steps, M samples per observation, L context tokens, D width."""
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from src import checkpoint
from src.training.baseline import to_device


def reverse(policy, x_BPA, ctx_BLD, start, stop=0):
    """Ancestral sampling through noise steps start-1, ..., stop -> the state entering step stop-1 (stop=0: clean)."""
    for k in range(start - 1, stop - 1, -1):
        x_BPA = policy.reverse_step(x_BPA, ctx_BLD, k, k - 1 if k else None)
    return x_BPA


def spaced(data, n):
    return Subset(data, torch.linspace(0, len(data) - 1, min(n, len(data))).long().tolist())


@torch.no_grad()
def train(cfg, policy, train_set, test_set, logger, evaluate):
    """-> the checkpoint's step. Uses every noise step (n_inference_steps is ignored). Writes to run_dir:
    clone_fork.csv, one row per fork step f: two clones share one trajectory from pure noise down to the state entering
      step f-1, then finish with independent noise (f = K: nothing shared; f = 0: identical). dist = mean squared
      difference of their final chunks per coordinate, gripper_agree = share of the P gripper commands with equal sign.
    sample_spectrum.csv, one row per observation: trace and top eigenvalues of the covariance of M sampled chunks.
    Launch with eval.n_train=0 eval.n_test=0 to skip the rollouts."""
    state = checkpoint.load(cfg.train.checkpoint)
    policy.load_state_dict(state["policy"])
    policy.eval()
    device, K = policy.alpha_bar_K.device, len(policy.alpha_bar_K)
    forks = list(range(0, K + 1, cfg.train.fork_every))
    n, stats_F3 = 0, torch.zeros(len(forks), 3, device=device)  # sums of dist, dist^2, gripper_agree
    for batch in DataLoader(spaced(test_set, cfg.train.n_obs), cfg.train.batch_size, num_workers=cfg.train.num_workers):
        batch = to_device(batch, device)
        ctx_BLD, shape = policy.encode(batch), batch["action"].shape
        n += shape[0]
        x_BPA, level, shared = torch.randn(shape, device=device), K, {}
        for f in forks[::-1]:  # one shared trajectory, saved at every fork step below K
            if f < K:
                x_BPA, level = reverse(policy, x_BPA, ctx_BLD, level, f), f
                shared[f] = x_BPA
        final_BPA = x_BPA.clamp(-1, 1)
        for i, f in enumerate(forks):
            start_BPA = shared[f] if f < K else torch.randn(shape, device=device)
            clone_BPA = reverse(policy, start_BPA, ctx_BLD, f).clamp(-1, 1)
            dist_B = (clone_BPA - final_BPA).square().mean((1, 2))
            agree_B = ((clone_BPA[..., -1] > 0) == (final_BPA[..., -1] > 0)).float().mean(1)
            stats_F3[i] += torch.stack([dist_B.sum(), dist_B.square().sum(), agree_B.sum()])
    mean_F3 = stats_F3 / n
    se_F = ((mean_F3[:, 1] - mean_F3[:, 0].square()).clamp(min=0) / n).sqrt()
    with open(Path(cfg.run_dir) / "clone_fork.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["fork", "n", "dist", "dist_se", "gripper_agree"])
        for fork, mean_3, se in zip(forks, mean_F3.tolist(), se_F.tolist()):
            writer.writerow([fork, n, mean_3[0], se, mean_3[2]])

    M = cfg.train.cov_samples
    with open(Path(cfg.run_dir) / "sample_spectrum.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["obs", "lang", "trace", *(f"eig_{i}" for i in range(1, 9))])
        for batch in DataLoader(spaced(test_set, cfg.train.n_cov_obs), cfg.train.n_cov_obs):
            ctx_BLD, shape = policy.encode(to_device(batch, device)), batch["action"].shape
            for b in range(shape[0]):
                noise_MPA = torch.randn(M, *shape[1:], device=device)
                sample_MPA = reverse(policy, noise_MPA, ctx_BLD[b:b + 1].expand(M, -1, -1), K).clamp(-1, 1)
                eig = torch.linalg.eigvalsh(torch.cov(sample_MPA.flatten(1).T.double())).flip(0)  # descending
                writer.writerow([b, batch["lang"][b], eig.sum().item(), *eig[:8].tolist()])
    return state["step"]
