"""Per-noise-step loop error diagnostic. Dims: B batch, P action horizon, A action, R loops, K noise steps."""
import csv
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from src import checkpoint
from src.config import compose
from src.policies.dit import squaredcos_alpha_bar
from src.training.loop_step_error import train

K = 10


class Stub(nn.Module):
    """Two 'loops': loop 1 predicts zero noise; loop 2 inverts the forward process for a zero action (exact)."""
    n_loops = 2

    def __init__(self):
        super().__init__()
        self.register_buffer("alpha_bar_K", squaredcos_alpha_bar(K))
        self.w = nn.Parameter(torch.zeros(1))
        self.encodes = 0

    def encode(self, batch):
        self.encodes += 1
        return None

    def denoise_loops(self, x_BPA, k_B, ctx_BLD):
        return torch.stack([torch.zeros_like(x_BPA), x_BPA / (1 - self.alpha_bar_K[k_B]).sqrt()[:, None, None]])


def test_config_selects_the_loop():
    cfg = compose(["train=loop_step_error", "train.checkpoint=/x/latest.pt"])
    assert cfg.train.loop == "src.training.loop_step_error.train" and cfg.train.draws >= 1


def test_writes_error_per_noise_step_and_loop_without_training(cfg, tmp_path):
    test_set = [dict(state=torch.zeros(2, 8), image=torch.zeros(2, 2, 8, 8, 3, dtype=torch.uint8), lang="pick",
                     action=torch.zeros(4, 7)) for _ in range(40)]
    path = tmp_path / "source.pt"
    checkpoint.save(path, policy=Stub().state_dict(), epoch=1, step=77)
    cfg.train = {"loop": "src.training.loop_step_error.train", "checkpoint": str(path), "batch_size": 16,
                 "num_workers": 0, "draws": 50}
    Path(cfg.run_dir).mkdir(parents=True)
    policy, logger, evaluate = Stub(), Mock(), Mock()
    torch.manual_seed(0)
    assert train(cfg, policy, None, test_set, logger, evaluate) == 77
    logger.log.assert_not_called()
    evaluate.assert_not_called()
    assert policy.encodes == 3  # observations are encoded once per batch, not once per draw

    rows = list(csv.DictReader((Path(cfg.run_dir) / "step_error.csv").open()))
    assert [int(r["k"]) for r in rows] == list(range(K))
    assert sum(int(r["n"]) for r in rows) == 40 * 50
    a_bar = squaredcos_alpha_bar(K)
    beta = 1 - a_bar / torch.cat([torch.ones(1), a_bar[:-1]])
    for r, a, b in zip(rows, a_bar.tolist(), beta.tolist()):
        assert float(r["snr"]) == pytest.approx(a / (1 - a), rel=1e-4)
        assert float(r["weight"]) == pytest.approx(b / (2 * (1 - a)), rel=1e-4)
        assert float(r["mse_loop_1"]) == pytest.approx(1.0, abs=0.15)  # mean of noise^2
        assert float(r["mse_loop_2"]) == pytest.approx(0.0, abs=1e-8)
        assert 0 < float(r["gain_se"]) < 0.1  # standard error of the per-example loop-1 minus loop-R error


def test_split_selects_training_examples(cfg, tmp_path):
    example = dict(state=torch.zeros(2, 8), image=torch.zeros(2, 2, 8, 8, 3, dtype=torch.uint8), lang="pick",
                   action=torch.zeros(4, 7))
    path = tmp_path / "source.pt"
    checkpoint.save(path, policy=Stub().state_dict(), epoch=1, step=77)
    cfg.train = {"loop": "src.training.loop_step_error.train", "checkpoint": str(path), "batch_size": 16,
                 "num_workers": 0, "draws": 2, "split": "train"}
    Path(cfg.run_dir).mkdir(parents=True)
    train(cfg, Stub(), [example] * 30, [example] * 40, Mock(), Mock())
    rows = list(csv.DictReader((Path(cfg.run_dir) / "step_error.csv").open()))
    assert sum(int(r["n"]) for r in rows) == 30 * 2
    assert compose(["train=loop_step_error", "train.checkpoint=/x"]).train.split == "test"
