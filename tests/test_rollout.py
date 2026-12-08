"""Dims: B batch, O obs horizon, V views (agentview, wrist), H height, W width, C rgb, S state (8),
X sim state, F video frames."""
import time

import numpy as np
import torch

from src.policies.baseline import NoOpPolicy
from src.rollout import evaluate, obs_from_sim


def test_obs_from_sim():
    raw = {"robot0_eef_pos": np.ones(3),
           "robot0_eef_quat": np.array([0, 0, np.sin(np.pi / 4), np.cos(np.pi / 4)]),  # xyzw, 90deg about z
           "robot0_gripper_qpos": np.zeros(2),
           "agentview_image": np.zeros((8, 8, 3), np.uint8),  # [H, W, C]
           "robot0_eye_in_hand_image": np.ones((8, 8, 3), np.uint8)}  # [H, W, C]
    o = obs_from_sim(raw)
    state_S, image_VHWC = o["state"], o["image"]
    np.testing.assert_allclose(state_S, [1, 1, 1, 0, 0, np.pi / 2, 0, 0], atol=1e-6)
    assert state_S.dtype == np.float32
    assert image_VHWC.shape == (2, 8, 8, 3) and (image_VHWC[1] == 1).all()


def test_evaluate_metrics(cfg, libero_root, fake_tasks):
    seen = []

    class Spy(NoOpPolicy):
        def predict_action(self, obs):
            seen.append(obs)
            return super().predict_action(obs)

    m = evaluate(Spy(action_horizon=4), cfg, libero_root)
    for split in ("train", "test"):
        assert m[f"{split}/libero_spatial/mean_score"] == 0.5
        assert m[f"{split}/mean_score"] == 0.5
        assert m[f"{split}/mean_reward"] > 0
        assert m[f"{split}/control_hz"] > 0
        video_FHWC = m[f"{split}/libero_spatial/video"]
        assert video_FHWC.dtype == np.uint8 and video_FHWC.ndim == 4 and video_FHWC.shape[-1] == 3
    state_BOS, image_BOVHWC = seen[0]["state"], seen[0]["image"]
    assert state_BOS.shape == (1, 2, 8) and image_BOVHWC.shape == (1, 2, 2, 8, 8, 3)
    assert isinstance(state_BOS, torch.Tensor) and seen[0]["lang"] == ["instr a"]
    env_b = fake_tasks["task_b"]
    assert len(env_b.init_states_X) == cfg.eval.n_train + cfg.eval.n_test and env_b.closed
    assert env_b.init_states_X[0][0] == 0  # train split starts from demo_0 states[0]
    assert env_b.steps == 3 * (cfg.eval.settle_steps + cfg.eval.max_steps.libero_spatial)

def test_evaluate_returns_per_episode_scores(cfg, libero_root, fake_tasks):
    # E episodes, ordered task then init state, so runs on the same init states can be compared episode by episode
    m = evaluate(NoOpPolicy(action_horizon=4), cfg, libero_root)
    for split, n in (("train", cfg.eval.n_train), ("test", cfg.eval.n_test)):
        score_E = m[f"{split}/libero_spatial/episode_scores"]
        assert isinstance(score_E, np.ndarray) and score_E.shape == (len(fake_tasks) * n,)
        assert score_E.mean() == m[f"{split}/libero_spatial/mean_score"]
        per_task = score_E.reshape(len(fake_tasks), n)
        assert (per_task == per_task[:, :1]).all() and len(set(per_task[:, 0])) == 2  # fake tasks score 0 or 1


def test_evaluate_reports_time_per_policy_call(cfg, libero_root, fake_tasks):
    # ms per predict_action call, however many episodes share it; control_hz stays the throughput number
    calls = []

    class Spy(NoOpPolicy):
        def predict_action(self, obs):
            calls.append(len(obs["lang"]))
            time.sleep(0.02)
            return super().predict_action(obs)

    cfg.eval.batch_size = 2
    m = evaluate(Spy(action_horizon=4), cfg, libero_root)
    assert max(calls) == 2
    for split in ("train", "test"):
        assert 20 <= m[f"{split}/policy_inference_ms"] < 35  # a shared call is counted once, not per episode
        assert "mean_loops" not in "".join(m)  # only policies exposing inference_metrics report compute


def test_evaluate_with_no_episodes_or_no_train_split(cfg, libero_root, fake_tasks):
    cfg.eval.n_train = 0
    m = evaluate(NoOpPolicy(action_horizon=4), cfg, libero_root)
    assert m["test/mean_score"] == 0.5 and not any(k.startswith("train/") for k in m)
    cfg.eval.n_test = 0
    assert evaluate(NoOpPolicy(action_horizon=4), cfg, libero_root) == {}  # diagnostics-only runs skip rollouts
