"""Keep the weights behind rollout evaluations, including interrupted evaluations."""
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from src import checkpoint
from src.data import build_datasets
from src.training.baseline import train
from tests.test_train import Linear


def assert_snapshot(folder, step, policy):
    latest = checkpoint.load(folder / "latest.pt")
    saved = checkpoint.load(folder / f"step_{step}.pt")
    assert saved["step"] == latest["step"] == step
    assert saved["epoch"] == latest["epoch"]
    assert saved["optimizer"] and saved["policy_config"] == latest["policy_config"]
    for name, weight in policy.state_dict().items():
        torch.testing.assert_close(saved["policy"][name], weight)
        torch.testing.assert_close(latest["policy"][name], weight)


def test_snapshot_exists_before_rollout_and_survives_resume(cfg, libero_root):
    folder = Path(cfg.run_dir)
    folder.mkdir()
    cfg.train.epochs, cfg.train.eval_every = 2, 1
    datasets = build_datasets(cfg, libero_root)
    policy = Linear()

    def interrupted_rollout(model):
        step = checkpoint.load(folder / "latest.pt")["step"]
        assert_snapshot(folder, step, model)
        raise RuntimeError("interrupted rollout")

    with pytest.raises(RuntimeError, match="interrupted rollout"):
        train(cfg, policy, *datasets, Mock(), interrupted_rollout)
    first = checkpoint.load(folder / "latest.pt")["step"]
    original = (folder / f"step_{first}.pt").read_bytes()
    step = train(cfg, policy, *datasets, Mock(), lambda model: {})
    assert step == first * 2
    assert_snapshot(folder, step, policy)
    assert (folder / f"step_{first}.pt").read_bytes() == original


@pytest.mark.parametrize("max_steps", [None, 1])
def test_final_checkpoint_retained_without_periodic_rollout(cfg, libero_root, max_steps):
    folder = Path(cfg.run_dir)
    folder.mkdir()
    cfg.train.epochs, cfg.train.eval_every, cfg.train.max_steps = 1, 10, max_steps
    policy, evaluate = Linear(), Mock()
    step = train(cfg, policy, *build_datasets(cfg, libero_root), Mock(), evaluate)
    assert_snapshot(folder, step, policy)
    evaluate.assert_not_called()  # src.run performs the final rollout.


def test_completed_legacy_run_gets_snapshot_without_training(cfg, libero_root):
    folder = Path(cfg.run_dir)
    folder.mkdir()
    cfg.train.epochs, cfg.train.max_steps = 1, 1
    datasets = build_datasets(cfg, libero_root)
    policy = Linear()
    train(cfg, policy, *datasets, Mock(), Mock())
    (folder / "step_1.pt").unlink()  # Simulate a checkpoint from before retention was enabled.
    assert train(cfg, policy, *datasets, Mock(), Mock()) == 1
    assert_snapshot(folder, 1, policy)
