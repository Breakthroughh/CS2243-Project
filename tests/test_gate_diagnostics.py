"""Diagnostic records must preserve noise steps, loop depths, and executed action positions."""
import gzip
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.gate_diagnostics import DiagnosticLogger, GateDiagnostics
from src.policies.dit_hard_exit import HardExitDiTPolicy
from src.policies.dit_looped_xsa import LoopedDiTXSAPolicy
from src.rollout import evaluate
from src.training.hard_exit import train
from tests.test_dit_hard_exit import TINY, activate, batch, inputs, make_cfg, mock_encoders


def test_training_records_every_loop_error_and_both_oracles(tmp_path):
    policy = HardExitDiTPolicy(**TINY, oracle_cost=0.1)
    activate(policy)
    policy.gate_diagnostics = GateDiagnostics(tmp_path)
    b = batch()
    torch.manual_seed(9)
    k = torch.randint(10, (2,))
    noise = torch.randn_like(b["action"])
    a = policy.alpha_bar_K[k][:, None, None]
    with torch.no_grad():
        predictions = policy.denoise_loops(a.sqrt() * b["action"] + (1-a).sqrt() * noise, k, policy.encode(b))
        errors = (predictions - noise).square().mean((2, 3)).T
    torch.manual_seed(9)
    metrics = policy.compute_loss(b)
    calls = []
    logger = DiagnosticLogger(SimpleNamespace(log=lambda m, s: calls.append((m, s))), policy.gate_diagnostics)
    logger.log({f"train/{k}": v.item() for k, v in metrics.items()}, 7)
    with gzip.open(tmp_path / "gate_diagnostics/train.jsonl.gz", "rt") as f:
        row = json.loads(f.readline())
    assert row["optimizer_step"] == 7 and row["batch_index"] == 0
    assert row["denoising_step"] == k.tolist()
    np.testing.assert_allclose(row["noise_mse"], errors.numpy(), rtol=1e-6)
    raw = errors.argmin(-1) + 1
    oracle = (errors + 0.1 * torch.tensor([4, 6, 8, 10])).argmin(-1) + 1
    assert row["noise_optimal_depth"] == raw.tolist()
    assert row["oracle_depth"] == oracle.tolist()
    assert np.asarray(row["stop_probability"]).shape == (2, 3)
    assert all(1 <= r <= 4 for r in row["predicted_depth"])
    assert calls and not policy.gate_diagnostics.pending["train"]
    for r in range(1, 5):
        torch.testing.assert_close(metrics[f"noise_mse_loop_{r}"], errors[:, r-1].mean())
        assert metrics[f"oracle_fraction_{r}"].item() == (oracle == r).float().mean().item()
        assert metrics[f"noise_optimal_fraction_{r}"].item() == (raw == r).float().mean().item()


def test_trace_keeps_batch_identity_and_unvisited_probabilities(monkeypatch):
    policy = HardExitDiTPolicy(**TINY).eval()
    activate(policy)
    x, k, ctx = inputs()
    monkeypatch.setattr(policy, "halt_logits", lambda h, k, r:
                        torch.tensor([20., -20.]) if r == 1 else
                        torch.full((h.shape[0],), 20. if r == 3 else -20.))
    with torch.no_grad():
        expected = policy.denoise(x, k, ctx)
        policy.begin_gate_trace()
        actual = policy.denoise(x, k, ctx)
    torch.testing.assert_close(actual, expected)
    trace = policy.pop_gate_trace()
    np.testing.assert_array_equal(trace["denoising_step"], [[2, 7]])
    np.testing.assert_array_equal(trace["loop_count"], [[1, 3]])
    assert np.isnan(trace["stop_probability"][0, 0, 1:]).all()
    assert trace["stop_probability"][0, 1, 2] > 0.99
    assert policy._gate_trace is None
    assert not any("trace" in key for key in policy.state_dict())


def test_diagnostics_do_not_change_loss_gradients_or_rng(tmp_path):
    plain = HardExitDiTPolicy(**TINY)
    activate(plain)
    observed = HardExitDiTPolicy(**TINY)
    observed.load_state_dict(plain.state_dict())
    observed.gate_diagnostics = GateDiagnostics(tmp_path)
    b = batch()
    torch.manual_seed(4)
    loss = plain.compute_loss(b)["loss"]
    loss.backward()
    rng = torch.get_rng_state()
    torch.manual_seed(4)
    recorded_loss = observed.compute_loss(b)["loss"]
    recorded_loss.backward()
    torch.testing.assert_close(recorded_loss, loss, rtol=0, atol=0)
    assert torch.equal(torch.get_rng_state(), rng)
    for a, b in zip(plain.halt.parameters(), observed.halt.parameters()):
        torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)


def test_rollout_records_joint_distribution_and_partial_chunks(cfg, libero_root, fake_tasks, tmp_path):
    policy = HardExitDiTPolicy(**TINY, forced_loops=2).eval()
    policy.gate_diagnostics = GateDiagnostics(tmp_path)
    evaluate(policy, cfg, libero_root)
    root = tmp_path / "gate_diagnostics/eval_0000"
    paths = sorted(root.glob("test/libero_spatial/*/episode_*.npz"))
    assert len(paths) == 4
    with np.load(root / "test/libero_spatial/task_a/episode_0000.npz", allow_pickle=False) as data:
        # Success on the fourth sim step: after settling, exactly three actions execute.
        np.testing.assert_array_equal(data["action_start"], [0, 2])
        np.testing.assert_array_equal(data["action_end"], [2, 3])
        np.testing.assert_array_equal(data["denoising_step"], [[8, 6, 4, 2, 0]] * 2)
        assert data["loop_count"].shape == (2, 5) and (data["loop_count"] == 2).all()
        assert data["stop_probability"].shape == (2, 5, 3)
        assert np.isnan(data["stop_probability"]).all()  # fixed depth evaluates no gate
        assert data["episode_steps"] == 3 and data["score"] == 1
    with np.load(root / "test/libero_spatial/distributions.npz", allow_pickle=False) as counts:
        # Two task_a episodes (3 actions), two task_b episodes (6 actions), five denoising steps.
        assert counts["action_counts"].sum() == 18 * 5
        assert counts["decision_counts"].sum() == 10 * 5
        assert counts["action_counts"][:, :, 0].sum() == 0
        assert counts["action_counts"][3, :, 1].sum() == 10
        assert counts["action_counts"][:, [1, 3, 5, 7, 9]].sum() == 0
    assert (root / "test/libero_spatial/distributions.png").exists()
    # Repeated evals/resumes must not overwrite earlier episode traces.
    evaluate(policy, cfg, libero_root)
    assert (tmp_path / "gate_diagnostics/eval_0001/test/libero_spatial/distributions.npz").exists()


def test_training_and_validation_buffers_are_separate_and_append(tmp_path):
    diagnostics = GateDiagnostics(tmp_path)
    logger = DiagnosticLogger(SimpleNamespace(log=lambda *a: None), diagnostics)
    diagnostics.record_batch("train", {"oracle_depth": torch.tensor([1])})
    diagnostics.record_batch("test", {"oracle_depth": torch.tensor([4])})
    logger.log({"train/loss": 1}, 2)
    assert diagnostics.pending["test"]
    logger.log({"test/loss": 1}, 2)
    diagnostics.record_batch("train", {"oracle_depth": torch.tensor([2])})
    logger.log({"train/loss": 1}, 3)
    with gzip.open(tmp_path / "gate_diagnostics/train.jsonl.gz", "rt") as f:
        rows = [json.loads(line) for line in f]
    assert [r["optimizer_step"] for r in rows] == [2, 3]
    assert [r["oracle_depth"] for r in rows] == [[1], [2]]


def test_oracle_records_follow_optimizer_steps_across_resume(tmp_path):
    cfg = make_cfg(tmp_path)
    source_cfg = dict(cfg.policy)
    source_cfg["_target_"] = "src.policies.dit_looped_xsa.LoopedDiTXSAPolicy"
    for key in ("oracle_cost", "exit_threshold", "forced_loops"):
        source_cfg.pop(key)
    source = LoopedDiTXSAPolicy(**TINY)
    activate(source)
    torch.save(dict(policy=source.state_dict(), policy_config=source_cfg), cfg.train.checkpoint)
    b = batch()
    examples = [{k: v[i] for k, v in b.items()} for i in range(2)]
    logger = SimpleNamespace(log=lambda *a: None)
    for epochs in (1, 2):
        cfg.train.epochs = epochs
        policy = HardExitDiTPolicy(**TINY)
        assert train(cfg, policy, examples, examples, logger, lambda p: {}) == epochs
        assert policy.gate_diagnostics.optimizer_step == epochs
    for split in ("train", "test"):
        with gzip.open(tmp_path / f"gate_diagnostics/{split}.jsonl.gz", "rt") as f:
            rows = [json.loads(line) for line in f]
        assert [r["optimizer_step"] for r in rows] == [1, 2]
        assert rows[0]["session_id"] != rows[1]["session_id"]
        assert all(np.asarray(r["noise_mse"]).shape == (2, 4) for r in rows)


def test_joint_counts_preserve_different_depths_at_each_action_and_noise_step(tmp_path):
    diagnostics = GateDiagnostics(tmp_path)
    diagnostics.begin_evaluation(10, 4)
    trace = lambda start, end, loops: dict(action_start=start, action_end=end,
        denoising_step=np.array([[9], [0]]), loop_count=np.array(loops)[:, None],
        stop_probability=np.full((2, 1, 3), np.nan))
    diagnostics.record_episode("suite", "task", "test", 0,
        dict(steps=3, score=1, gate_trace=[trace(0, 2, [1, 4]), trace(2, 3, [2, 3])]))
    counts = diagnostics.counts[("test", "suite")]
    assert counts["action_counts"].sum() == 6
    assert counts["decision_counts"].sum() == 4
    assert counts["action_counts"][0, 9, 0] == counts["action_counts"][1, 9, 0] == 1
    assert counts["action_counts"][1, 0, 3] == 1
    assert counts["action_counts"][2, 9, 1] == counts["action_counts"][2, 0, 2] == 1
    assert counts["decision_counts"][1].sum() == 0
