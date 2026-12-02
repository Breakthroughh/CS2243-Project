"""CPU-only interruption recovery, including interruption during a rollout evaluation."""
import random
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from src import checkpoint
from src.data import build_datasets
from src.training.baseline import train
from tests.test_train import Linear
from tests.test_dit_looped import mock_encoders  # noqa: F401


class StochasticLinear(Linear):
    def compute_loss(self, batch):
        out = super().compute_loss(batch)
        return {"loss": out["loss"] * (0.5 + torch.rand(()))}


def seed():
    random.seed(12)
    np.random.seed(12)
    torch.manual_seed(12)


def test_interrupted_evaluation_preserves_training_and_retries(cfg, libero_root, monkeypatch):
    Path(cfg.run_dir).mkdir(parents=True)
    cfg.train.epochs = 2
    data = build_datasets(cfg, libero_root)
    commits = []
    def commit():
        commits.append(checkpoint.load(Path(cfg.run_dir) / "latest.pt")["step"])
    monkeypatch.setattr(checkpoint, "on_save", [commit])
    seed()
    policy = StochasticLinear()
    def interrupted(policy):
        assert commits, "training checkpoint must be committed before rollout"
        raise RuntimeError("container stopped")
    with pytest.raises(RuntimeError, match="container stopped"):
        train(cfg, policy, *data, Mock(), interrupted)
    saved = checkpoint.load(Path(cfg.run_dir) / "latest.pt")
    assert saved["epoch"] == 1 and saved["eval_pending"]
    assert "rng" in saved
    pending_step = saved["step"]
    eval_steps = []
    def evaluate(policy):
        eval_steps.append(checkpoint.load(Path(cfg.run_dir) / "latest.pt")["step"])
        torch.rand(9)
        return {"test/mean_score": 0.5}
    resumed = StochasticLinear()
    train(cfg, resumed, *data, Mock(), evaluate)
    assert eval_steps[0] == pending_step
    assert checkpoint.load(Path(cfg.run_dir) / "latest.pt")["last_eval_step"] == 2 * pending_step
    resumed_weights = {k: v.clone() for k, v in resumed.state_dict().items()}
    cfg.run_dir += "-uninterrupted"
    Path(cfg.run_dir).mkdir()
    seed()
    baseline = StochasticLinear()
    train(cfg, baseline, *data, Mock(), evaluate)
    for k, v in baseline.state_dict().items():
        torch.testing.assert_close(v, resumed_weights[k], rtol=0, atol=0)


def test_stop_mid_epoch_replays_only_unsaved_epoch(cfg, libero_root):
    Path(cfg.run_dir).mkdir(parents=True)
    cfg.train.epochs = 3
    data = build_datasets(cfg, libero_root)
    seed()
    baseline = StochasticLinear()
    train(cfg, baseline, *data, Mock(), lambda p: {})
    cfg.run_dir += "-interrupted"
    Path(cfg.run_dir).mkdir()
    seed()
    interrupted = StochasticLinear()
    logger = Mock()
    def log(metrics, step):
        path = Path(cfg.run_dir) / "latest.pt"
        if path.exists() and "train/loss" in metrics:
            raise RuntimeError("hard stop")
    logger.log.side_effect = log
    with pytest.raises(RuntimeError, match="hard stop"):
        train(cfg, interrupted, *data, logger, lambda p: {})
    saved = checkpoint.load(Path(cfg.run_dir) / "latest.pt")
    assert saved["epoch"] == 1
    resumed = StochasticLinear()
    train(cfg, resumed, *data, Mock(), lambda p: {})
    for k, v in baseline.state_dict().items():
        torch.testing.assert_close(v, resumed.state_dict()[k], rtol=0, atol=0)


def test_final_scheduled_evaluation_is_not_repeated(cfg, fake_tasks, wandb_mock, monkeypatch):
    from src.run import main
    cfg.train.epochs = 1
    evaluate = Mock(return_value={"test/mean_score": 0.5})
    monkeypatch.setattr("src.run.evaluate", evaluate)
    main(cfg)
    evaluate.assert_called_once()
    main(cfg)
    evaluate.assert_called_once()


@pytest.mark.parametrize("target", ["src.policies.dit_looped.LoopedDiTPolicy",
                                    "src.policies.dit_looped_deepsup.DeepSupervisedLoopedDiTPolicy",
                                    "src.policies.dit_looped_xsa.LoopedDiTXSAPolicy"])
def test_looped_weights_match_after_interrupted_rollout(cfg, libero_root, monkeypatch, target):
    from hydra.utils import instantiate
    from tests.test_dit_looped import TINY, SPLIT
    # The fixture below supplies local encoders; the real looped blocks and losses run unchanged.
    Path(cfg.run_dir).mkdir()
    cfg.policy = {"_target_": target, **TINY, **SPLIT, "n_loops": 4}
    cfg.train.epochs = 2
    data = build_datasets(cfg, libero_root)
    seed()
    baseline = instantiate(cfg.policy)
    train(cfg, baseline, *data, Mock(), lambda p: {})
    cfg.run_dir += "-stopped"
    Path(cfg.run_dir).mkdir()
    seed()
    policy = instantiate(cfg.policy)
    def stop(policy):
        torch.rand(20)
        raise RuntimeError("evaluation stopped")
    with pytest.raises(RuntimeError, match="evaluation stopped"):
        train(cfg, policy, *data, Mock(), stop)
    resumed = instantiate(cfg.policy)
    train(cfg, resumed, *data, Mock(), lambda p: {})
    for key, value in baseline.state_dict().items():
        torch.testing.assert_close(value, resumed.state_dict()[key], rtol=0, atol=0)

