"""Gated loop-mixing contract. Dims: R refinement loops, B batch, P action horizon, A action, L context, D width."""
import pytest
import torch
import torch.nn.functional as F
from einops import einsum
from hydra.utils import instantiate
from torch import nn

from src.config import compose
from src.policies.dit_looped_gated import GatedLoopedDiTPolicy
from src.policies.dit_looped_xsa import LoopedDiTXSAPolicy
from src.training.baseline import update
from tests.test_dit_looped import SPLIT, TINY, activate, batch, mock_encoders


def inputs():
    return torch.randn(2, 4, 7), torch.tensor([2, 7]), torch.randn(2, 5, 16)


def open_gate(policy):
    # The gate's last layer is zero-initialized (uniform weights); randomize it to exercise input dependence.
    with torch.no_grad():
        nn.init.normal_(policy.gate[-1].weight, std=1.0)


@pytest.mark.parametrize("n_loops", [1, 2, 4])
def test_loop_predictions_match_xsa_arm_and_gate_starts_uniform(n_loops):
    reference = LoopedDiTXSAPolicy(**TINY, **SPLIT, n_loops=n_loops).eval()
    activate(reference)
    policy = GatedLoopedDiTPolicy(**TINY, **SPLIT, n_loops=n_loops).eval()
    missing, unexpected = policy.load_state_dict(reference.state_dict(), strict=False)
    assert not unexpected and all(key.startswith("gate.") for key in missing)
    x_BPA, k_B, ctx_BLD = inputs()
    eps_RBPA, weight_BPR = policy.denoise_gated(x_BPA, k_B, ctx_BLD)
    torch.testing.assert_close(eps_RBPA, reference.denoise_loops(x_BPA, k_B, ctx_BLD))
    torch.testing.assert_close(weight_BPR, torch.full((2, 4, n_loops), 1 / n_loops))
    torch.testing.assert_close(policy.denoise(x_BPA, k_B, ctx_BLD), eps_RBPA.mean(0), atol=1e-6, rtol=1e-5)


def test_gate_is_a_distribution_that_depends_on_action_token_and_diffusion_step():
    policy = GatedLoopedDiTPolicy(**TINY, **SPLIT, n_loops=3).eval()
    activate(policy), open_gate(policy)
    x_BPA, k_B, ctx_BLD = inputs()
    eps_RBPA, weight_BPR = policy.denoise_gated(x_BPA, k_B, ctx_BLD)
    assert weight_BPR.shape == (2, 4, 3) and (weight_BPR >= 0).all()
    torch.testing.assert_close(weight_BPR.sum(-1), torch.ones(2, 4))
    assert not torch.allclose(weight_BPR[:, 0], weight_BPR[:, 1])  # differs across action tokens
    other_BPR = policy.denoise_gated(x_BPA, torch.tensor([9, 0]), ctx_BLD)[1]
    assert not torch.allclose(weight_BPR, other_BPR)  # differs across diffusion steps
    torch.testing.assert_close(policy.denoise(x_BPA, k_B, ctx_BLD),
                               einsum(eps_RBPA, weight_BPR, "r b p a, b p r -> b p a"))


@pytest.mark.parametrize("ponder_cost", [0.0, 0.1])
def test_loss_is_mix_plus_mean_loop_losses_plus_ponder_cost(ponder_cost):
    policy = GatedLoopedDiTPolicy(**TINY, **SPLIT, n_loops=3, ponder_cost=ponder_cost)
    activate(policy), open_gate(policy)
    b = batch()
    torch.manual_seed(5)
    k_B = torch.randint(0, 10, (2,))
    noise_BPA = torch.randn_like(b["action"])
    a_B11 = policy.alpha_bar_K[k_B][:, None, None]
    eps_RBPA, weight_BPR = policy.denoise_gated(a_B11.sqrt() * b["action"] + (1 - a_B11).sqrt() * noise_BPA, k_B,
                                                policy.encode(b))
    losses_R = torch.stack([F.mse_loss(eps_BPA, noise_BPA) for eps_BPA in eps_RBPA])
    loss_mix = F.mse_loss(einsum(eps_RBPA, weight_BPR, "r b p a, b p r -> b p a"), noise_BPA)
    expected_loops = (weight_BPR * torch.arange(1, 4)).sum(-1).mean()
    torch.manual_seed(5)
    out = policy.compute_loss(b)
    assert set(out) == {"loss", "loss_mix", "expected_loops", "loss_loop_1", "loss_loop_2", "loss_loop_3"}
    torch.testing.assert_close(out["loss"], loss_mix + losses_R.mean() + ponder_cost * expected_loops)
    torch.testing.assert_close(out["loss_mix"], loss_mix)
    torch.testing.assert_close(out["expected_loops"], expected_loops)
    assert 1 <= out["expected_loops"] <= 3
    assert all(not value.requires_grad for key, value in out.items() if key != "loss")
    out["loss"].backward()  # gate and denoiser are optimized jointly
    assert policy.gate[-1].weight.grad.abs().sum() > 0
    assert policy.blocks[1].attn.in_proj_weight.grad.abs().sum() > 0


def test_ponder_cost_pushes_the_gate_toward_fewer_loops():
    policy = GatedLoopedDiTPolicy(**TINY, **SPLIT, n_loops=3, ponder_cost=1.0)
    _, weight_BPR = policy.denoise_gated(*inputs())
    expected_loops = (weight_BPR * torch.arange(1, 4)).sum(-1).mean()
    grad_R, = torch.autograd.grad(expected_loops, policy.gate[-1].bias)
    assert grad_R[0] < 0 < grad_R[-1]  # descent raises the first loop's logit and lowers the last's


def test_config_and_optimizer_update():
    cfg = compose(["policy=dit_looped_gated", "device=cpu", "data.action_horizon=4", "policy.d_model=16",
                   "policy.n_heads=2", "policy.n_train_steps=10", "policy.n_inference_steps=5",
                   "policy.pretrained_vision=false", "policy.lang_model=mock"])
    assert cfg.policy.n_loops == 4 and cfg.policy.ponder_cost >= 0
    policy = instantiate(cfg.policy)
    assert isinstance(policy, GatedLoopedDiTPolicy)
    activate(policy)
    before = policy.gate[-1].weight.detach().clone()
    optimizer = torch.optim.AdamW(policy.parameters(), lr=cfg.train.lr)
    out = update(cfg, policy, optimizer, batch())
    assert all(v.ndim == 0 and torch.isfinite(v) for v in out.values())
    assert not torch.equal(policy.gate[-1].weight, before)
    with torch.no_grad():
        assert policy.predict_action(batch()).shape == (2, 4, 7)


def test_hub_roundtrip_preserves_gate(tmp_path):
    policy = GatedLoopedDiTPolicy(**TINY, **SPLIT, n_loops=3, ponder_cost=0.05).eval()
    activate(policy), open_gate(policy)
    policy.save_pretrained(tmp_path)
    loaded = GatedLoopedDiTPolicy.from_pretrained(tmp_path).eval()
    assert (loaded.n_loops, loaded.ponder_cost) == (3, 0.05)
    x_BPA, k_B, ctx_BLD = inputs()
    torch.testing.assert_close(loaded.denoise(x_BPA, k_B, ctx_BLD), policy.denoise(x_BPA, k_B, ctx_BLD))
