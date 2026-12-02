"""Publish completed checkpoints before an interruptible rollout."""
from pathlib import Path
import ast
from unittest.mock import Mock

import pytest

from src import checkpoint
from src.data import build_datasets
from src.training.baseline import train
from tests.test_train import Linear


def test_commit_observes_atomic_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "latest.pt"
    committed = []

    def commit():
        assert not path.with_suffix(".pt.tmp").exists()
        committed.append(checkpoint.load(path)["step"])

    monkeypatch.setattr(checkpoint, "on_save", [commit], raising=False)
    checkpoint.save(path, step=7)
    assert committed == [7]


def test_rollout_timeout_keeps_committed_final_step(cfg, libero_root, monkeypatch):
    folder = Path(cfg.run_dir)
    folder.mkdir()
    cfg.train.epochs, cfg.train.max_steps, cfg.train.eval_every = 2, 1, 1
    committed = []
    monkeypatch.setattr(checkpoint, "on_save", [
        lambda: committed.append(checkpoint.load(folder / "latest.pt")["step"])
    ], raising=False)

    def timeout(policy):
        assert committed == [1, 1]  # latest and retained snapshot both published
        assert checkpoint.load(folder / "step_1.pt")["step"] == 1
        raise TimeoutError("rollout timeout")

    datasets = build_datasets(cfg, libero_root)
    with pytest.raises(TimeoutError, match="rollout timeout"):
        train(cfg, Linear(), *datasets, Mock(), timeout)
    # A relaunch at the same cap skips optimizer updates; src.run performs final evaluation.
    evaluate = Mock()
    assert train(cfg, Linear(), *datasets, Mock(), evaluate) == 1
    evaluate.assert_not_called()


def test_modal_entrypoint_registers_commit_before_run(tmp_path, monkeypatch):
    # Execute only the remote function body with a mocked Volume, without building an image.
    source = Path(__file__).parents[1] / "compute/app.py"
    function = next(node for node in ast.parse(source.read_text()).body
                    if isinstance(node, ast.FunctionDef) and node.name == "run")
    function.decorator_list = []
    namespace = {"Path": Path, "volume": Mock(), "check_environment": lambda: None}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
    monkeypatch.setattr(checkpoint, "on_save", [])
    monkeypatch.setattr("importlib.metadata.distributions", lambda: [])

    def interrupted_run(cfg):
        checkpoint.save(Path(cfg.run_dir) / "latest.pt", step=7)
        namespace["volume"].commit.assert_called_once()
        raise TimeoutError("rollout timeout")

    monkeypatch.setattr("src.run.main", interrupted_run)
    with pytest.raises(TimeoutError, match="rollout timeout"):
        namespace["run"]({"run_dir": str(tmp_path)})
    assert namespace["volume"].commit.call_count == 2  # checkpoint plus finally
