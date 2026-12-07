"""Loop-schedule contract. Dims: B batch, P action tokens, A action, R loops, K noise steps."""
import pytest
import torch
from hydra.utils import instantiate

from src.config import compose
from src.policies.dit_loop_schedule import LoopScheduleDiTPolicy
from src.policies.dit_looped_xsa import LoopedDiTXSAPolicy
from src.run import main
from src.training.loop_schedule import eval_only
from tests.conftest import logged
from tests.test_dit_hard_exit import TINY, activate, batch, inputs, mock_encoders  # noqa: F401

# TINY: 1 pre + 2 looped + 1 post blocks, n_loops=4, K=10 noise steps, 5 sampling steps (k = 8, 6, 4, 2, 0).


def pair(**kwargs):
    """Fixed-depth reference and a schedule policy sharing its weights."""
    reference = LoopedDiTXSAPolicy(**TINY).eval()
    activate(reference)
    policy = LoopScheduleDiTPolicy(**TINY, **kwargs).eval()
    policy.load_state_dict(reference.state_dict())
    return reference, policy


def test_adds_no_parameters_or_checkpoint_keys():
    reference, policy = pair()
    assert policy.state_dict().keys() == reference.state_dict().keys()


def test_low_noise_steps_get_all_loops_and_the_boundary_is_exclusive():
    _, policy = pair(shallow_loops=2, deep_below=3)
    assert policy.loops_at(torch.tensor([0, 2, 3, 9])).tolist() == [4, 4, 2, 2]
    _, always_shallow = pair(deep_below=0)
    assert always_shallow.loops_at(torch.arange(10)).tolist() == [1] * 10
    _, always_deep = pair(deep_below=10)
    assert always_deep.loops_at(torch.arange(10)).tolist() == [4] * 10


@pytest.mark.parametrize("shallow_loops", [1, 2, 3, 4])
def test_mixed_batch_matches_fixed_depth_reference_per_example(shallow_loops):
    reference, policy = pair(shallow_loops=shallow_loops, deep_below=5)
    x, k, ctx = inputs()  # k = [2, 7]: first example is low-noise (4 loops), second is not
    with torch.no_grad():
        expected_RBPA = reference.denoise_loops(x, k, ctx)
        actual = policy.denoise(x, k, ctx)
    torch.testing.assert_close(actual, torch.stack([expected_RBPA[3, 0], expected_RBPA[shallow_loops - 1, 1]]))


def test_results_return_to_their_own_rows_when_shallow_examples_come_first():
    reference, policy = pair(shallow_loops=2, deep_below=5)
    torch.manual_seed(0)
    x, k, ctx = torch.randn(4, 4, 7), torch.tensor([7, 2, 9, 0]), torch.randn(4, 5, 16)  # depths [2, 4, 2, 4]
    with torch.no_grad():
        expected_RBPA = reference.denoise_loops(x, k, ctx)
        actual = policy.denoise(x, k, ctx)
    torch.testing.assert_close(actual, torch.stack([expected_RBPA[1, 0], expected_RBPA[3, 1],
                                                    expected_RBPA[1, 2], expected_RBPA[3, 3]]))
    assert policy.inference_metrics()["mean_loops"] == 3


def test_always_deep_equals_the_trained_model_and_always_shallow_equals_one_loop():
    reference, deep = pair(deep_below=10)
    _, shallow = pair(deep_below=0)
    shallow.load_state_dict(reference.state_dict())
    x, k, ctx = inputs()
    with torch.no_grad():
        torch.testing.assert_close(deep.denoise(x, k, ctx), reference.denoise(x, k, ctx))
        torch.testing.assert_close(shallow.denoise(x, k, ctx), reference.denoise_loops(x, k, ctx)[0])


def test_skipped_loops_and_decoders_are_never_executed():
    _, policy = pair(shallow_loops=1, deep_below=5)
    x, k, ctx = inputs()  # depths [4, 1]
    sizes, decoded = [], []
    policy.blocks[1].register_forward_hook(lambda m, a, o: sizes.append(a[0].shape[0]))
    policy.action_out.register_forward_hook(lambda m, a, o: decoded.append(o.shape[0]))
    with torch.no_grad():
        policy.denoise(x, k, ctx)
    assert sizes == [2, 1, 1, 1] and decoded == [1, 1]
    calls = []
    for i, block in enumerate(policy.blocks):
        block.register_forward_hook(lambda m, a, o, i=i: calls.append(i))
    with torch.no_grad():
        policy.denoise(x[1:], k[1:], ctx[1:])  # a high-noise step alone: one loop, six-block-equivalent pass
    assert calls == [0, 1, 2, 3]


def test_inference_metrics_count_executed_loops_and_reset():
    _, policy = pair(shallow_loops=1, deep_below=5)
    assert policy.inference_metrics() == {}
    with torch.no_grad():
        policy.denoise(*inputs())  # depths [4, 1]
    metrics = policy.inference_metrics(reset=True)
    assert metrics == {"mean_loops": 2.5, "mean_blocks": 1 + 2.5 * 2 + 1, "denoise_examples": 2,
                       "exit_fraction_1": 0.5, "exit_fraction_2": 0, "exit_fraction_3": 0, "exit_fraction_4": 0.5}
    assert policy.inference_metrics() == {}


def test_sampler_follows_the_schedule_and_matches_the_reference_at_full_depth():
    reference, policy = pair(shallow_loops=1, deep_below=3)  # sampled k = 8, 6, 4, 2, 0 -> two low-noise steps
    b = batch()
    with torch.no_grad():
        assert policy.predict_action(b).shape == (2, 4, 7)
    metrics = policy.inference_metrics(reset=True)
    assert metrics["denoise_examples"] == 10
    assert metrics["mean_loops"] == pytest.approx((3 * 1 + 2 * 4) / 5)
    assert metrics["exit_fraction_1"] == pytest.approx(0.6) and metrics["exit_fraction_4"] == pytest.approx(0.4)
    _, deep = pair(deep_below=10)
    deep.load_state_dict(reference.state_dict())
    with torch.no_grad():
        torch.manual_seed(3)
        expected = reference.predict_action(b)
        torch.manual_seed(3)
        torch.testing.assert_close(deep.predict_action(b), expected)


def test_training_loss_is_the_deep_supervised_loss_unchanged():
    reference, policy = pair()
    b = batch()
    torch.manual_seed(5)
    expected = reference.compute_loss(b)
    torch.manual_seed(5)
    actual = policy.compute_loss(b)
    assert actual.keys() == expected.keys()
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key])
    assert policy.inference_metrics() == {}  # training never touches the rollout counters


def test_hub_roundtrip_keeps_the_schedule(tmp_path):
    _, policy = pair(shallow_loops=2, deep_below=3)
    policy.save_pretrained(tmp_path)
    loaded = LoopScheduleDiTPolicy.from_pretrained(tmp_path).eval()
    assert (loaded.shallow_loops, loaded.deep_below, loaded.n_loops) == (2, 3, 4)
    x, k, ctx = inputs()
    with torch.no_grad():
        torch.testing.assert_close(loaded.denoise(x, k, ctx), policy.denoise(x, k, ctx))


@pytest.mark.parametrize("kwargs", [{"shallow_loops": 0}, {"shallow_loops": 5}, {"shallow_loops": 1.5},
                                   {"deep_below": -1}, {"deep_below": 11}, {"deep_below": 2.0}])
def test_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        LoopScheduleDiTPolicy(**(TINY | kwargs))


def make_cfg(tmp_path, *overrides):
    cfg = compose(["policy=dit_loop_schedule", "train=loop_schedule_eval", "device=cpu", "data.action_horizon=4",
                   "policy.d_model=16", "policy.n_heads=2", "policy.n_pre_layers=1", "policy.n_post_layers=1",
                   "policy.n_train_steps=10", "policy.n_inference_steps=5", "policy.pretrained_vision=false",
                   "policy.lang_model=mock", *overrides])
    cfg.run_dir = str(tmp_path)
    cfg.train.checkpoint = str(tmp_path / "source.pt")
    return cfg


def save_source(cfg, **changes):
    """A trained deep-supervised XSA checkpoint as src.checkpoint.save writes it."""
    source = LoopedDiTXSAPolicy(**TINY)
    activate(source)
    source_cfg = dict(cfg.policy) | {"_target_": "src.policies.dit_looped_xsa.LoopedDiTXSAPolicy"} | changes
    for key in ("shallow_loops", "deep_below"):
        source_cfg.pop(key)
    torch.save(dict(policy=source.state_dict(), policy_config=source_cfg, step=50), cfg.train.checkpoint)
    return source


def test_config_defaults_are_one_loop_then_all_loops_on_the_last_ten_steps():
    cfg = compose(["policy=dit_loop_schedule", "train=loop_schedule_eval"])
    assert (cfg.policy.n_loops, cfg.policy.shallow_loops, cfg.policy.deep_below) == (4, 1, 10)
    assert cfg.policy._target_ == "src.policies.dit_loop_schedule.LoopScheduleDiTPolicy"
    assert cfg.train.loop == "src.training.loop_schedule.eval_only" and cfg.train.epochs == 0


def test_eval_only_loads_the_trained_backbone_exactly(tmp_path):
    cfg = make_cfg(tmp_path, "policy.deep_below=3")
    source = save_source(cfg)
    policy = instantiate(cfg.policy)
    assert eval_only(cfg, policy, None, None, None, None) == 50
    assert policy.state_dict().keys() == source.state_dict().keys()
    assert all(torch.equal(policy.state_dict()[k], v) for k, v in source.state_dict().items())
    x, k, ctx = inputs()
    with torch.no_grad():
        expected_RBPA = source.eval().denoise_loops(x, k, ctx)
        actual = policy.eval().denoise(x, k, ctx)  # k = [2, 7] with deep_below=3 -> depths [4, 1]
    torch.testing.assert_close(actual, torch.stack([expected_RBPA[3, 0], expected_RBPA[0, 1]]))


def test_eval_only_rejects_a_checkpoint_with_a_different_loop_count_or_no_backbone(tmp_path):
    cfg = make_cfg(tmp_path)
    save_source(cfg, n_loops=6)
    with pytest.raises(ValueError, match="architecture"):
        eval_only(cfg, instantiate(cfg.policy), None, None, None, None)
    save_source(cfg)
    state = torch.load(cfg.train.checkpoint, weights_only=False)
    torch.save(state | {"policy": {}}, cfg.train.checkpoint)
    with pytest.raises(ValueError, match="backbone"):
        eval_only(cfg, instantiate(cfg.policy), None, None, None, None)


def test_rollout_reports_executed_compute(cfg, libero_root, fake_tasks):
    from src.rollout import evaluate
    _, policy = pair(shallow_loops=1, deep_below=3)
    with torch.no_grad():
        policy.denoise(*inputs())  # stale counts must not leak into rollout metrics
    metrics = evaluate(policy, cfg, libero_root)
    for split in ("train", "test"):
        assert metrics[f"{split}/mean_loops"] == pytest.approx(2.2)
        assert metrics[f"{split}/mean_blocks"] == pytest.approx(1 + 2.2 * 2 + 1)
        assert metrics[f"{split}/exit_fraction_1"] == pytest.approx(0.6)
        assert metrics[f"{split}/exit_fraction_4"] == pytest.approx(0.4)
        assert metrics[f"{split}/denoise_examples"] > 0 and metrics[f"{split}/policy_inference_ms"] > 0
    assert policy.inference_metrics() == {}


def test_end_to_end_eval_run_logs_success_and_compute(tmp_path, libero_root, fake_tasks, wandb_mock):
    cfg = make_cfg(tmp_path, "policy.deep_below=3", "wandb.mode=disabled", "data.obs_horizon=2",
                   "data.val_ratio=0.25", "eval.n_train=1", "eval.n_test=2", "eval.n_action_steps=2",
                   "eval.settle_steps=1", "eval.max_steps.libero_spatial=6", "train.num_workers=0")
    cfg.name, cfg.run_dir, cfg.data.root = "test", str(tmp_path / "run"), str(libero_root)
    cfg.git.branch, cfg.git.commit, cfg.git.dirty = "exp/test", "abc123", False
    save_source(cfg)
    for _ in range(2):  # a rerun under the same name re-evaluates the same schedule
        main(cfg)
        metrics, step = logged(wandb_mock)[-1]
        assert step == 50 and metrics["test/mean_score"] == 0.5
        assert metrics["test/mean_loops"] == pytest.approx(2.2) and metrics["test/mean_blocks"] == pytest.approx(6.4)
    cfg.policy.deep_below = 10
    with pytest.raises(ValueError, match="new run name"):  # a different schedule needs its own run name
        main(cfg)
