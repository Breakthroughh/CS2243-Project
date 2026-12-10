"""Diagnostic, no training: noise-prediction error of a trained looped checkpoint, per noise step and loop, on the
held-out demos (train.split=test) or the training demos (train.split=train).
Dims: B batch, P action horizon, A action (7), R loops, K noise steps, L context tokens, D model width."""
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src import checkpoint
from src.training.baseline import to_device


@torch.no_grad()
def train(cfg, policy, train_set, test_set, logger, evaluate):
    """-> the checkpoint's step. Writes run_dir/step_error.csv, one row per noise step k (k = 0 is the cleanest):
    n examples, snr = a_bar/(1-a_bar), weight = beta/(2(1-a_bar)), mse_loop_r, and gain_se = standard error of the
    per-example (loop-1 minus loop-R) error. Launch with eval.n_train=0 eval.n_test=0 to skip the rollouts."""
    state = checkpoint.load(cfg.train.checkpoint)
    policy.load_state_dict(state["policy"])
    policy.eval()
    a_bar_K = policy.alpha_bar_K
    K, R = len(a_bar_K), policy.n_loops
    n_K = torch.zeros(K, device=a_bar_K.device)
    mse_KR = torch.zeros(K, R, device=a_bar_K.device)   # sum over examples of per-example error
    gain_sq_K = torch.zeros(K, device=a_bar_K.device)   # sum of squared per-example (loop 1 - loop R) error
    data = train_set if cfg.train.get("split", "test") == "train" else test_set
    for batch in DataLoader(data, cfg.train.batch_size, num_workers=cfg.train.num_workers):
        batch = to_device(batch, a_bar_K.device)
        action_BPA, ctx_BLD = batch["action"], policy.encode(batch)
        for _ in range(cfg.train.draws):
            k_B = torch.randint(0, K, (action_BPA.shape[0],), device=a_bar_K.device)
            a_B11 = a_bar_K[k_B][:, None, None]
            noise_BPA = torch.randn_like(action_BPA)
            x_BPA = a_B11.sqrt() * action_BPA + (1 - a_B11).sqrt() * noise_BPA
            err_RB = (policy.denoise_loops(x_BPA, k_B, ctx_BLD) - noise_BPA).square().mean((2, 3))
            n_K.index_add_(0, k_B, torch.ones_like(k_B, dtype=n_K.dtype))
            mse_KR.index_add_(0, k_B, err_RB.T)
            gain_sq_K.index_add_(0, k_B, (err_RB[0] - err_RB[-1]).square())
    mse_KR = mse_KR / n_K[:, None]
    gain_K = mse_KR[:, 0] - mse_KR[:, -1]
    gain_se_K = ((gain_sq_K / n_K - gain_K.square()).clamp(min=0) / n_K).sqrt()
    beta_K = 1 - a_bar_K / torch.cat([torch.ones_like(a_bar_K[:1]), a_bar_K[:-1]])
    with open(Path(cfg.run_dir) / "step_error.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["k", "n", "snr", "weight", *(f"mse_loop_{r}" for r in range(1, R + 1)), "gain_se"])
        for k in range(K):
            a = a_bar_K[k].item()
            writer.writerow([k, int(n_K[k]), a / (1 - a), beta_K[k].item() / (2 * (1 - a)), *mse_KR[k].tolist(),
                             gain_se_K[k].item()])
    return state["step"]
