"""Behavior contracts for text caching, worker-local data access, and batched rollouts.
Dims: B batch, O obs horizon, S state, P action horizon, A action, L context, D width.
"""
import multiprocessing
import pickle
from unittest.mock import Mock

import h5py
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from src.data import build_datasets
from src.policies.baseline import NoOpPolicy
from src.policies.dit import DiTPolicy
from src.rollout import evaluate
from tests.conftest import FakeEnv
from tests.test_dit_looped import TINY, activate, batch, mock_encoders  # noqa: F401


@pytest.mark.parametrize("training", [False, True])
def test_cached_features_loss_actions_and_gradients_match_uncached(monkeypatch, training):
    policy = DiTPolicy(**TINY, n_layers=2).train(training)
    # Different strings must have different embeddings, including after batch reordering.
    monkeypatch.setattr(policy, "tokenizer", lambda texts, **kw: type("Tokens", (dict,), {
        "to": lambda self, device: {k: v.to(device) for k, v in self.items()}
    })(input_ids=torch.tensor([[len(t) % 2] for t in texts])))
    forward = Mock(wraps=policy.lang.forward)
    monkeypatch.setattr(policy.lang, "forward", forward)
    activate(policy)
    b = batch()
    b["lang"] = ["a", "bb"]
    cached_ctx = policy.encode(b)
    policy.encode({**b, "lang": ["bb", "a"]})
    policy.encode(b)
    assert forward.call_count == 1
    torch.manual_seed(5)
    cached_loss = policy.compute_loss(b)["loss"]
    cached_loss.backward()
    grads = {n: p.grad.clone() for n, p in policy.named_parameters() if p.grad is not None}
    torch.manual_seed(7)
    actions = policy.predict_action(b)

    def uncached(texts):
        tokens = policy.tokenizer(texts, padding=True, truncation=True, return_tensors="pt").to(policy.device)
        with torch.no_grad():
            return policy.lang(**tokens).pooler_output

    monkeypatch.setattr(policy, "_language_features", uncached)
    torch.testing.assert_close(policy.encode(b), cached_ctx)
    policy.zero_grad(set_to_none=True)
    torch.manual_seed(5)
    loss = policy.compute_loss(b)["loss"]
    torch.testing.assert_close(loss, cached_loss)
    loss.backward()
    for name, parameter in policy.named_parameters():
        if name in grads:
            torch.testing.assert_close(parameter.grad, grads[name])
    torch.manual_seed(7)
    torch.testing.assert_close(policy.predict_action(b), actions)


def test_text_cache_invalidated_on_load_and_dtype_change():
    policy = DiTPolicy(**TINY, n_layers=2).eval()
    original = policy._language_features(["a"]).clone()
    state = {k: v.clone() for k, v in policy.state_dict().items()}
    state["lang.embedding.weight"] += 1
    policy.load_state_dict(state)
    torch.testing.assert_close(policy._language_features(["a"]), original + 1)
    policy.double()
    assert policy._language_features(["a"]).dtype == torch.float64
    assert not any("cache" in key for key in policy.state_dict())


def test_training_dropout_bypasses_text_cache(monkeypatch):
    policy = DiTPolicy(**TINY, n_layers=2).train()
    policy.lang.config.attention_dropout = 0.5
    forward = Mock(wraps=policy.lang.forward)
    monkeypatch.setattr(policy.lang, "forward", forward)
    policy._language_features(["a"])
    policy._language_features(["a"])
    assert forward.call_count == 2


@pytest.mark.parametrize("training", [False, True])
def test_real_clip_features_match_across_padding_and_cache_hits(monkeypatch, training):
    from transformers import CLIPTextConfig, CLIPTextModel

    policy = DiTPolicy(**TINY, n_layers=2)
    policy.lang = CLIPTextModel(CLIPTextConfig(vocab_size=10, hidden_size=8, intermediate_size=16,
                                              num_hidden_layers=2, num_attention_heads=2,
                                              max_position_embeddings=16, eos_token_id=2,
                                              pad_token_id=1, attention_dropout=0)).requires_grad_(False)
    policy.train(training)

    class Tokens(dict):
        def to(self, device):
            return {k: v.to(device) for k, v in self.items()}

    def tokenize(texts, **kwargs):
        ids = [[0] + [3] * len(text) + [2] for text in texts]
        width = max(map(len, ids))
        return Tokens(input_ids=torch.tensor([row + [1] * (width - len(row)) for row in ids]),
                      attention_mask=torch.tensor([[1] * len(row) + [0] * (width - len(row)) for row in ids]))

    monkeypatch.setattr(policy, "tokenizer", tokenize)
    texts = ["a", "longer", "a"]
    with torch.no_grad():
        expected = policy.lang(**tokenize(texts)).pooler_output
    policy._language_features(["a"])  # Cache the short string with a different padding length.
    actual = policy._language_features(texts)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(policy._language_features(list(reversed(texts))), expected.flip(0))


def test_hdf5_reuses_handle_and_pickles_without_it(cfg, libero_root, monkeypatch):
    dataset = build_datasets(cfg, libero_root)[0].datasets[0]
    open_file = Mock(wraps=h5py.File)
    monkeypatch.setattr("src.data.h5py.File", open_file)
    first, last = dataset[0], dataset[9]
    assert open_file.call_count == 1
    restored = pickle.loads(pickle.dumps(dataset))
    for key in ("state", "image", "action"):
        np.testing.assert_array_equal(restored[0][key], first[key])
        np.testing.assert_array_equal(restored[9][key], last[key])
    assert open_file.call_count == 2
    dataset.close()
    np.testing.assert_array_equal(dataset[0]["image"], first["image"])
    assert open_file.call_count == 3


@pytest.mark.parametrize("context", [x for x in ("spawn", "fork") if x in multiprocessing.get_all_start_methods()])
def test_worker_samples_equal_single_process(cfg, libero_root, context):
    dataset = build_datasets(cfg, libero_root)[0].datasets[0]
    expected = next(iter(DataLoader(dataset, batch_size=len(dataset))))  # Open in parent first.
    actual = next(iter(DataLoader(dataset, batch_size=len(dataset), num_workers=2,
                                  multiprocessing_context=context)))
    for key in ("state", "image", "action"):
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    assert actual["lang"] == expected["lang"]


def test_batched_rollouts_match_serial_and_close_environments(cfg, libero_root, monkeypatch):
    envs, batch_sizes = [], []

    class ActionEnv(FakeEnv):
        def raw(self):
            obs = super().raw()
            obs["robot0_eef_pos"][:] = getattr(self, "identity", 0)
            return obs

        def set_init_state(self, state):
            self.identity = state[0]
            self.success_step = 3 if state[0] % 2 == 0 else None
            return super().set_init_state(state)

        def step(self, action):
            if self.t >= cfg.eval.settle_steps:
                np.testing.assert_array_equal(action[:3], self.identity + np.array([1, 2, 3]))
            return super().step(action)

    class DeterministicPolicy(NoOpPolicy):
        def predict_action(self, obs):
            batch_sizes.append(len(obs["lang"]))
            actions = super().predict_action(obs).clone()
            actions[..., :3] = obs["state"][:, -1, :3][:, None] + torch.tensor([1, 2, 3])
            return actions

    def make_env():
        env = ActionEnv()
        envs.append(env)
        return env

    monkeypatch.setattr("src.rollout.libero_tasks", lambda suite: [dict(
        name="task_a", instruction="instr a", init_states=[np.full(5, i) for i in range(5)], make_env=make_env)])
    cfg.eval.n_train, cfg.eval.n_test = 2, 5
    cfg.eval.batch_size = 1
    serial = evaluate(DeterministicPolicy(4), cfg, libero_root)
    assert all(env.closed for env in envs)
    envs.clear()
    batch_sizes.clear()
    cfg.eval.batch_size = 3
    batched = evaluate(DeterministicPolicy(4), cfg, libero_root)
    assert max(batch_sizes) == 3 and 1 in batch_sizes
    assert len(envs) == 3  # Reuse a bounded pool, rather than rebuilding a simulator per episode.
    assert all(env.closed for env in envs)
    for key in serial:
        if not key.endswith(("control_hz", "policy_inference_ms")):  # wall-clock metrics
            np.testing.assert_array_equal(serial[key], batched[key])
    assert batched["test/control_hz"] > 0


def test_batched_rollouts_cleanup_on_failure(cfg, libero_root, monkeypatch):
    envs = []

    def make_env():
        envs.append(FakeEnv())
        return envs[-1]

    class Broken(NoOpPolicy):
        def predict_action(self, obs):
            raise RuntimeError("failed prediction")

    monkeypatch.setattr("src.rollout.libero_tasks", lambda suite: [dict(
        name="task_a", instruction="instr a", init_states=[np.zeros(5)] * 5, make_env=make_env)])
    cfg.eval.batch_size = 3
    policy = Broken(4).train()
    with pytest.raises(RuntimeError, match="failed prediction"):
        evaluate(policy, cfg, libero_root)
    assert envs and all(env.closed for env in envs) and policy.training


def test_stateful_policy_requires_serial_rollouts(cfg, libero_root):
    class Stateful(NoOpPolicy):
        supports_batched_rollouts = False

    cfg.eval.batch_size = 2
    with pytest.raises(ValueError, match="eval.batch_size=1"):
        evaluate(Stateful(4), cfg, libero_root)
