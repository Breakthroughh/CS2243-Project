"""Cloning diagnostic (Biroli et al. 2024). Dims: B batch, P action horizon, A action, K noise steps, M samples."""
import csv
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from src import checkpoint
from src.config import compose
from src.policies.dit import DiTPolicy, squaredcos_alpha_bar
from src.training.clone_fork import train
from tests.test_dit_looped import TINY, activate, batch, mock_encoders  # noqa: F401

K, S = 8, 0.02


class Stub(nn.Module):
    """Random walk: every reverse step except the last adds unit noise; the last scales by S to stay inside the
    action clamp. The final chunk is S * (initial noise + K - 1 draws), so two clones forked at f differ in f - 1
    draws (and in the initial noise when f = K)."""

    def __init__(self):
        super().__init__()
        self.register_buffer("alpha_bar_K", squaredcos_alpha_bar(K))
        self.w = nn.Parameter(torch.zeros(1))
        self.encodes = 0

    def encode(self, batch):
        self.encodes += 1
        return torch.zeros(len(batch["lang"]), 1, 1)

    def reverse_step(self, x_BPA, ctx_BLD, k, k_prev=None):
        assert ctx_BLD.shape[0] == x_BPA.shape[0]
        return S * x_BPA if k_prev is None else x_BPA + torch.randn_like(x_BPA)


def test_config_selects_the_loop():
    cfg = compose(["train=clone_fork", "train.checkpoint=/x/latest.pt"])
    assert cfg.train.loop == "src.training.clone_fork.train" and cfg.train.fork_every >= 1


def test_reverse_step_reproduces_predict_action(mock_encoders):
    policy = DiTPolicy(**TINY, n_layers=2).eval()
    activate(policy)
    b = batch()
    torch.manual_seed(3)
    expected = policy.predict_action(b)
    torch.manual_seed(3)
    ctx = policy.encode(b)
    x = torch.randn(ctx.shape[0], policy.P, 7)
    K = len(policy.alpha_bar_K)
    steps = list(range(0, K, K // policy.n_inference_steps))[::-1]
    for k, k_prev in zip(steps, steps[1:] + [None]):
        x = policy.reverse_step(x, ctx, k, k_prev)
    torch.testing.assert_close(x.clamp(-1, 1), expected)


def test_clone_distance_and_sample_spectrum(cfg, tmp_path):
    test_set = [dict(state=torch.zeros(2, 8), image=torch.zeros(2, 2, 8, 8, 3, dtype=torch.uint8), lang="pick",
                     action=torch.zeros(4, 7)) for _ in range(500)]
    path = tmp_path / "source.pt"
    checkpoint.save(path, policy=Stub().state_dict(), epoch=1, step=77)
    cfg.train = {"loop": "src.training.clone_fork.train", "checkpoint": str(path), "batch_size": 100,
                 "num_workers": 0, "n_obs": 300, "fork_every": 2, "n_cov_obs": 3, "cov_samples": 400}
    Path(cfg.run_dir).mkdir(parents=True)
    policy, logger, evaluate = Stub(), Mock(), Mock()
    torch.manual_seed(0)
    assert train(cfg, policy, None, test_set, logger, evaluate) == 77
    logger.log.assert_not_called()
    evaluate.assert_not_called()
    assert policy.encodes == 3 + 1  # once per batch of observations, once for the spectrum observations

    rows = list(csv.DictReader((Path(cfg.run_dir) / "clone_fork.csv").open()))
    assert [int(r["fork"]) for r in rows] == [0, 2, 4, 6, 8]
    assert all(int(r["n"]) == 300 for r in rows)
    assert float(rows[0]["dist"]) == 0 and float(rows[0]["gripper_agree"]) == 1
    for r, expected in zip(rows[1:], [2, 6, 10, 16]):  # 2 * (f - 1) differing unit draws; f = K adds the initial noise
        assert float(r["dist"]) == pytest.approx(S * S * expected, rel=0.05)
        assert 0 < float(r["dist_se"]) < 0.05 * S * S * expected
    agree = [float(r["gripper_agree"]) for r in rows]
    assert agree == sorted(agree, reverse=True) and agree[-1] == pytest.approx(0.5, abs=0.05)  # f = K: independent

    spectrum = list(csv.DictReader((Path(cfg.run_dir) / "sample_spectrum.csv").open()))
    assert len(spectrum) == 3 and spectrum[0]["lang"] == "pick"
    for r in spectrum:
        eigs = [float(r[f"eig_{i}"]) for i in range(1, 9)]
        assert eigs == sorted(eigs, reverse=True)
        assert float(r["trace"]) == pytest.approx(S * S * K * 4 * 7, rel=0.05)  # each coordinate: variance S^2 K
        assert S * S * K < eigs[0] < 2 * S * S * K  # top sample eigenvalue of an isotropic covariance: biased up, not wildly
