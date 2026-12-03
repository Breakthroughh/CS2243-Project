"""Hard-exit contract. Dims: B batch, P action tokens, A action, R loops, D width."""
from types import SimpleNamespace

import pytest
import torch
from hydra.utils import instantiate
from torch import nn

from src.config import compose
from src.policies.dit_hard_exit import HardExitDiTPolicy, oracle_depth
from src.policies.dit_looped_xsa import LoopedDiTXSAPolicy
from src.training.hard_exit import eval_only, load_initial, train

TINY = dict(action_horizon=4, obs_horizon=2, d_model=16, n_heads=2, n_pre_layers=1,
            n_loop_layers=2, n_post_layers=1, n_loops=4, n_train_steps=10,
            n_inference_steps=5, pretrained_vision=False, lang_model="mock")


@pytest.fixture(autouse=True)
def mock_encoders(monkeypatch):
    class Tokens(dict):
        def to(self, device):
            return {k: v.to(device) for k, v in self.items()}

    class Language(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(hidden_size=8)
            self.embedding = nn.Embedding(2, 8)

        def forward(self, input_ids):
            return SimpleNamespace(pooler_output=self.embedding(input_ids).mean(1))

    monkeypatch.setattr("src.policies.dit.torchvision.models.resnet18",
                        lambda **kw: nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 512)))
    monkeypatch.setattr("src.policies.dit.CLIPTokenizer.from_pretrained",
                        lambda *a: lambda texts, **kw: Tokens(input_ids=torch.zeros(len(texts), 2, dtype=torch.long)))
    monkeypatch.setattr("src.policies.dit.CLIPTextModel.from_pretrained", lambda *a: Language())
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def batch():
    return dict(state=torch.randn(2, 2, 8), image=torch.zeros(2, 2, 2, 8, 8, 3, dtype=torch.uint8),
                lang=["pick", "place"], action=torch.rand(2, 4, 7) * 2 - 1)


def inputs():
    return torch.randn(2, 4, 7), torch.tensor([2, 7]), torch.randn(2, 5, 16)


def activate(policy):
    with torch.no_grad():
        for block in policy.blocks:
            nn.init.normal_(block.ada[1].weight, std=0.05)
        nn.init.normal_(policy.action_out.weight, std=0.05)


@pytest.mark.parametrize("depth", [1, 2, 3, 4])
def test_fixed_exit_matches_reference_and_skips_work(depth):
    reference = LoopedDiTXSAPolicy(**TINY).eval()
    activate(reference)
    policy = HardExitDiTPolicy(**TINY, forced_loops=depth).eval()
    policy.load_state_dict(reference.state_dict(), strict=False)
    calls = []
    handles = [block.register_forward_hook(lambda m, a, o, i=i: calls.append(i))
               for i, block in enumerate(policy.blocks)]
    x, k, ctx = inputs()
    with torch.no_grad():
        expected = reference.denoise_loops(x, k, ctx)[depth - 1]
        actual = policy.denoise(x, k, ctx)
    torch.testing.assert_close(actual, expected)
    assert calls == [0] + [1, 2] * depth + [3]
    assert policy.inference_metrics()["mean_loops"] == depth
    assert policy.inference_metrics()["mean_blocks"] == 2 + 2 * depth
    for handle in handles:
        handle.remove()


@pytest.mark.parametrize("stop,depth", [(True, 1), (False, 4)])
def test_hard_gate_exits_or_forces_final_loop(stop, depth):
    policy = HardExitDiTPolicy(**TINY).eval()
    with torch.no_grad():
        policy.halt[-1].weight.zero_()
        policy.halt[-1].bias.fill_(20 if stop else -20)
    calls = []
    policy.blocks[1].register_forward_hook(lambda *a: calls.append(1))
    policy.blocks[-1].register_forward_hook(lambda *a: calls.append("decode"))
    with torch.no_grad():
        assert policy.denoise(*inputs()).shape == (2, 4, 7)
    assert calls == [1] * depth + ["decode"]
    metrics = policy.inference_metrics(reset=True)
    assert metrics["mean_loops"] == depth and metrics[f"exit_fraction_{depth}"] == 1
    assert policy.inference_metrics() == {}


def test_batch_compaction_only_refines_survivors(monkeypatch):
    policy = HardExitDiTPolicy(**TINY).eval()
    activate(policy)
    x, k, ctx = inputs()
    reference = policy.denoise_loops(x, k, ctx)
    # First example exits immediately; second exits after three loops.
    monkeypatch.setattr(policy, "halt_logits", lambda h, k, r:
                        torch.tensor([20., -20.], device=h.device) if r == 1 else
                        torch.full((h.shape[0],), 20. if r == 3 else -20., device=h.device))
    sizes, decoded = [], []
    policy.blocks[1].register_forward_hook(lambda m, a, o: sizes.append(a[0].shape[0]))
    policy.action_out.register_forward_hook(lambda m, a, o: decoded.append(o.shape[0]))
    with torch.no_grad():
        result = policy.denoise(x, k, ctx)
    torch.testing.assert_close(result, torch.stack([reference[0, 0], reference[2, 1]]))
    assert sizes == [2, 1, 1] and decoded == [1, 1]
    assert policy.inference_metrics()["mean_loops"] == 2


def test_oracle_tradeoff_and_earliest_tie():
    losses = torch.tensor([[0.3, 0.2, 0.1, 0.0], [0.1, 0.1, 0.1, 0.1]])
    costs = torch.tensor([6., 8., 10., 12.])
    assert oracle_depth(losses, costs, 0).tolist() == [4, 1]
    assert oracle_depth(losses, costs, 1).tolist() == [1, 1]


def test_only_gate_trains_and_backbone_buffers_stay_frozen():
    policy = HardExitDiTPolicy(**TINY)
    activate(policy)
    policy.train()
    assert not policy.vision.training and not policy.blocks.training and policy.halt.training
    assert all(p.requires_grad == name.startswith("halt.") for name, p in policy.named_parameters())
    before = {k: v.clone() for k, v in policy.state_dict().items()}
    optimizer = torch.optim.AdamW(policy.parameters(), lr=0.01)
    out = policy.compute_loss(batch())
    assert {"loss", "oracle_loops", "gate_accuracy"} <= out.keys()
    assert all(v.ndim == 0 and torch.isfinite(v) for v in out.values())
    out["loss"].backward()
    optimizer.step()
    assert any(not torch.equal(before[k], v) for k, v in policy.state_dict().items() if k.startswith("halt."))
    assert all(torch.equal(before[k], v) for k, v in policy.state_dict().items() if not k.startswith("halt."))


def make_cfg(tmp_path):
    cfg = compose(["policy=dit_hard_exit", "train=hard_exit", "device=cpu", "train.num_workers=0",
                   "train.batch_size=2", "train.epochs=1", "train.eval_every=100",
                   "data.action_horizon=4", "policy.d_model=16", "policy.n_heads=2",
                   "policy.n_pre_layers=1", "policy.n_post_layers=1", "policy.n_train_steps=10",
                   "policy.n_inference_steps=5", "policy.pretrained_vision=false", "policy.lang_model=mock"])
    cfg.run_dir = str(tmp_path)
    cfg.train.checkpoint = str(tmp_path / "source.pt")
    return cfg


def test_checkpoint_initialization_and_resume_without_source(tmp_path):
    cfg = make_cfg(tmp_path)
    source = LoopedDiTXSAPolicy(**TINY)
    activate(source)
    source_cfg = dict(cfg.policy)
    source_cfg["_target_"] = "src.policies.dit_looped_xsa.LoopedDiTXSAPolicy"
    for key in ("oracle_cost", "exit_threshold", "forced_loops"):
        source_cfg.pop(key)
    torch.save(dict(policy=source.state_dict(), policy_config=source_cfg, step=100), cfg.train.checkpoint)
    policy = instantiate(cfg.policy)
    load_initial(policy, cfg.train.checkpoint)
    assert all(torch.equal(policy.state_dict()[k], v) for k, v in source.state_dict().items())
    logger = SimpleNamespace(log=lambda *a: None)
    examples = [{k: v[i] for k, v in batch().items()} for i in range(2)]
    assert train(cfg, policy, examples, examples, logger, lambda p: {}) == 1
    first = torch.load(tmp_path / "latest.pt", weights_only=False)
    assert {"optimizer", "scheduler", "rng", "policy_config"} <= first.keys()
    (tmp_path / "source.pt").unlink()
    cfg.train.epochs = 2
    assert train(cfg, instantiate(cfg.policy), examples, examples, logger, lambda p: {}) == 2


def test_source_config_mismatch_and_missing_backbone_rejected(tmp_path):
    cfg = make_cfg(tmp_path)
    policy = instantiate(cfg.policy)
    source = LoopedDiTXSAPolicy(**TINY)
    torch.save(dict(policy=source.state_dict(), policy_config={"n_loops": 6}), cfg.train.checkpoint)
    with pytest.raises(ValueError):
        load_initial(policy, cfg.train.checkpoint)
    torch.save(dict(policy={}), cfg.train.checkpoint)
    with pytest.raises(ValueError):
        load_initial(policy, cfg.train.checkpoint)


def test_hub_roundtrip_and_sampler_stats(tmp_path):
    policy = HardExitDiTPolicy(**TINY, forced_loops=2).eval()
    activate(policy)
    policy.save_pretrained(tmp_path)
    loaded = HardExitDiTPolicy.from_pretrained(tmp_path).eval()
    b = batch()
    with torch.no_grad():
        torch.manual_seed(1)
        expected = policy.predict_action(b)
        torch.manual_seed(1)
        torch.testing.assert_close(loaded.predict_action(b), expected)
    assert loaded.inference_metrics()["mean_loops"] == 2
    assert loaded.inference_metrics()["denoise_examples"] == 10


def test_rollout_logs_executed_compute_and_clears_old_counts(cfg, libero_root, fake_tasks):
    from src.rollout import evaluate
    policy = HardExitDiTPolicy(**TINY, forced_loops=2).eval()
    # Existing counts must not leak into rollout metrics.
    with torch.no_grad():
        policy.denoise(*inputs())
    metrics = evaluate(policy, cfg, libero_root)
    for split in ("train", "test"):
        assert metrics[f"{split}/mean_loops"] == 2
        assert metrics[f"{split}/mean_blocks"] == 6
        assert metrics[f"{split}/exit_fraction_2"] == 1
        assert metrics[f"{split}/denoise_examples"] > 0
        assert metrics[f"{split}/policy_inference_ms"] > 0
        assert metrics[f"{split}/noise_quartile_0/mean_loops"] == 2
    assert policy.inference_metrics() == {}


def test_gate_loss_matches_masked_oracle_targets(monkeypatch):
    policy = HardExitDiTPolicy(**TINY, oracle_cost=0.03)
    activate(policy)
    b = batch()
    torch.manual_seed(12)
    k = torch.randint(10, (2,))
    noise = torch.randn_like(b["action"])
    a = policy.alpha_bar_K[k][:, None, None]
    with torch.no_grad():
        ctx = policy.encode(b)
        predictions = policy.denoise_loops(a.sqrt() * b["action"] + (1-a).sqrt() * noise, k, ctx)
        errors = (predictions - noise).square().mean((2, 3)).T
        targets = oracle_depth(errors, torch.tensor([4., 6., 8., 10.]), policy.oracle_cost)
    # Constant logit makes expected BCE independent of the gate's feature implementation.
    logits = policy.halt[-1].bias[0].expand(2, 3)
    depths = torch.arange(1, 4)[None]
    mask = depths <= targets[:, None]
    bce = nn.functional.binary_cross_entropy_with_logits(logits, (depths == targets[:, None]).float(), reduction="none")
    expected = ((bce * mask).sum(-1) / mask.sum(-1)).mean()
    torch.manual_seed(12)
    out = policy.compute_loss(b)
    torch.testing.assert_close(out["loss"], expected)
    torch.testing.assert_close(out["oracle_loops"], targets.float().mean())


def test_eval_loads_controller_and_allows_fixed_depth_and_threshold_changes(tmp_path):
    cfg = make_cfg(tmp_path)
    original = instantiate(cfg.policy)
    activate(original)
    torch.save(dict(policy=original.state_dict(), policy_config=dict(cfg.policy), step=20), cfg.train.checkpoint)
    cfg.policy.exit_threshold = 0.8
    cfg.policy.forced_loops = 2
    policy = instantiate(cfg.policy)
    assert eval_only(cfg, policy, None, None, None, None) == 20
    assert all(torch.equal(policy.state_dict()[k], v) for k, v in original.state_dict().items())
    with torch.no_grad():
        policy.denoise(*inputs())
    assert policy.inference_metrics()["mean_loops"] == 2


def test_adaptive_eval_rejects_untrained_gate(tmp_path):
    cfg = make_cfg(tmp_path)
    source = LoopedDiTXSAPolicy(**TINY)
    torch.save(dict(policy=source.state_dict()), cfg.train.checkpoint)
    with pytest.raises(ValueError, match="trained"):
        eval_only(cfg, instantiate(cfg.policy), None, None, None, None)


def test_compute_summary_weights_by_examples_in_each_noise_bin():
    from src.rollout import compute_summary
    episodes = [dict(compute={"denoise_examples": 2, "mean_loops": 1,
                              "noise_quartile_0/denoise_examples": 1, "noise_quartile_0/mean_loops": 1}),
                dict(compute={"denoise_examples": 6, "mean_loops": 3,
                              "noise_quartile_0/denoise_examples": 3, "noise_quartile_0/mean_loops": 3})]
    metrics = compute_summary(episodes)
    assert metrics["denoise_examples"] == 8 and metrics["mean_loops"] == 2.5
    assert metrics["noise_quartile_0/mean_loops"] == 2.5


@pytest.mark.parametrize("kwargs", [{"oracle_cost": -1}, {"exit_threshold": 0},
                                   {"exit_threshold": 1.1}, {"forced_loops": 5}, {"n_loops": 1}])
def test_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        HardExitDiTPolicy(**(TINY | kwargs))
