"""XSA looped DiT whose epsilon is a learned per-action-token mix of the per-loop predictions (soft adaptive depth).
Dims: R refinement loops, B batch, P action horizon, A action (7), L context tokens, D model width.
"""
import torch
import torch.nn.functional as F
from einops import einsum, repeat
from torch import nn

from src.policies.dit import modulate, timestep_embedding
from src.policies.dit_looped_xsa import LoopedDiTXSAPolicy


class GatedLoopedDiTPolicy(LoopedDiTXSAPolicy):
    def __init__(self, action_horizon: int, obs_horizon: int, d_model: int = 256, n_heads: int = 4,
                 n_pre_layers: int = 2, n_loop_layers: int = 2, n_post_layers: int = 2, n_loops: int = 4,
                 ponder_cost: float = 0.0, n_train_steps: int = 100, n_inference_steps: int = 100,
                 pretrained_vision: bool = True, lang_model: str = "openai/clip-vit-base-patch32"):
        super().__init__(action_horizon=action_horizon, obs_horizon=obs_horizon, d_model=d_model, n_heads=n_heads,
                         n_pre_layers=n_pre_layers, n_loop_layers=n_loop_layers, n_post_layers=n_post_layers,
                         n_loops=n_loops, n_train_steps=n_train_steps, n_inference_steps=n_inference_steps,
                         pretrained_vision=pretrained_vision, lang_model=lang_model)
        self.ponder_cost = ponder_cost
        # Reads the pre-loop token state and the diffusion-step embedding; zero init = uniform mix over loops.
        self.gate = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.SiLU(), nn.Linear(d_model, n_loops))
        nn.init.zeros_(self.gate[-1].weight), nn.init.zeros_(self.gate[-1].bias)

    def denoise_gated(self, x_BPA, k_B, ctx_BLD):
        """-> per-loop epsilon [R,B,P,A] (as denoise_loops) and gate weights over loops [B,P,R] (sum to 1)."""
        k_BD = self.step_mlp(timestep_embedding(k_B, self.action_emb_PD.shape[-1]))
        h_BPD = self.action_in(x_BPA) + self.action_emb_PD
        loop_end = self.n_pre_layers + self.n_loop_layers
        for block in self.blocks[:self.n_pre_layers]:
            h_BPD = block(h_BPD, ctx_BLD, k_BD)
        k_BPD = repeat(k_BD, "b d -> b p d", p=h_BPD.shape[1])
        weight_BPR = self.gate(torch.cat([h_BPD, k_BPD], -1)).softmax(-1)
        shift, scale = self.final_ada(k_BD)[:, None].chunk(2, -1)
        predictions = []
        for stage in range(self.n_loops):
            for block in self._refinement_stage(stage):
                h_BPD = block(h_BPD, ctx_BLD, k_BD)
            out_BPD = h_BPD  # the decoder branches off; the next loop receives the pre-decoder state
            for block in self.blocks[loop_end:]:
                out_BPD = block(out_BPD, ctx_BLD, k_BD)
            predictions.append(self.action_out(modulate(self.final_norm(out_BPD), shift, scale)))
        return torch.stack(predictions), weight_BPR

    def denoise(self, x_BPA, k_B, ctx_BLD):
        eps_RBPA, weight_BPR = self.denoise_gated(x_BPA, k_B, ctx_BLD)
        return einsum(eps_RBPA, weight_BPR, "r b p a, b p r -> b p a")

    def compute_loss(self, batch):
        action_BPA = batch["action"]
        k_B = torch.randint(0, len(self.alpha_bar_K), (action_BPA.shape[0],), device=self.device)
        a_B11 = self.alpha_bar_K[k_B][:, None, None]
        noise_BPA = torch.randn_like(action_BPA)
        x_BPA = a_B11.sqrt() * action_BPA + (1 - a_B11).sqrt() * noise_BPA
        eps_RBPA, weight_BPR = self.denoise_gated(x_BPA, k_B, self.encode(batch))
        losses_R = torch.stack([F.mse_loss(eps_BPA, noise_BPA) for eps_BPA in eps_RBPA])
        loss_mix = F.mse_loss(einsum(eps_RBPA, weight_BPR, "r b p a, b p r -> b p a"), noise_BPA)
        loops_R = torch.arange(1, self.n_loops + 1, device=self.device)
        expected_loops = (weight_BPR * loops_R).sum(-1).mean()  # mean loop index under the gate, in [1, R]
        # Mixed prediction is what sampling uses; every loop stays deeply supervised; ponder cost prices depth.
        return {"loss": loss_mix + losses_R.mean() + self.ponder_cost * expected_loops,
                "loss_mix": loss_mix.detach(), "expected_loops": expected_loops.detach(),
                **{f"loss_loop_{r}": loss.detach() for r, loss in enumerate(losses_R, 1)}}
