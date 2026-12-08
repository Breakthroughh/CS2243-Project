"""XSA looped DiT whose loop count follows the noise level: all loops at low-noise steps, fewer elsewhere.
Dims: B batch, P action horizon, A action (7), R loops, L context tokens, D model width, K noise steps.
"""
import torch

from src.policies.dit import modulate, timestep_embedding
from src.policies.dit_looped_xsa import LoopedDiTXSAPolicy


class LoopScheduleDiTPolicy(LoopedDiTXSAPolicy):
    """Inference-only change: weights, checkpoint keys and training loss are those of LoopedDiTXSAPolicy."""

    def __init__(self, action_horizon: int, obs_horizon: int, d_model: int = 256, n_heads: int = 4,
                 n_pre_layers: int = 2, n_loop_layers: int = 2, n_post_layers: int = 2, n_loops: int = 4,
                 shallow_loops: int = 1, deep_below: int = 10, n_train_steps: int = 100,
                 n_inference_steps: int = 100, pretrained_vision: bool = True,
                 lang_model: str = "openai/clip-vit-base-patch32"):
        if type(shallow_loops) is not int or not 1 <= shallow_loops <= n_loops:
            raise ValueError("shallow_loops must be an integer in [1, n_loops].")
        if type(deep_below) is not int or not 0 <= deep_below <= n_train_steps:
            raise ValueError("deep_below must be an integer in [0, n_train_steps].")
        super().__init__(action_horizon=action_horizon, obs_horizon=obs_horizon, d_model=d_model, n_heads=n_heads,
                         n_pre_layers=n_pre_layers, n_loop_layers=n_loop_layers, n_post_layers=n_post_layers,
                         n_loops=n_loops, n_train_steps=n_train_steps, n_inference_steps=n_inference_steps,
                         pretrained_vision=pretrained_vision, lang_model=lang_model)
        self.shallow_loops, self.deep_below = shallow_loops, deep_below
        self.register_buffer("_loop_counts_R", torch.zeros(n_loops, dtype=torch.long), persistent=False)

    def loops_at(self, k_B):
        """Loops per example [B]: n_loops where noise step k < deep_below (k = 0 is the cleanest), else shallow_loops."""
        return torch.where(k_B < self.deep_below, self.n_loops, self.shallow_loops)

    def _decode(self, h_BPD, k_BD, ctx_BLD):
        for block in self.blocks[self.n_pre_layers + self.n_loop_layers:]:
            h_BPD = block(h_BPD, ctx_BLD, k_BD)
        shift, scale = self.final_ada(k_BD)[:, None].chunk(2, -1)
        return self.action_out(modulate(self.final_norm(h_BPD), shift, scale))

    def denoise(self, x_BPA, k_B, ctx_BLD):
        """Each example runs loops_at(k) loops, then decodes; finished examples are dropped from later loops."""
        k_BD = self.step_mlp(timestep_embedding(k_B, self.action_emb_PD.shape[-1]))
        h_BPD = self.action_in(x_BPA) + self.action_emb_PD
        for block in self.blocks[:self.n_pre_layers]:
            h_BPD = block(h_BPD, ctx_BLD, k_BD)
        loops_B = self.loops_at(k_B)
        active_B = torch.arange(x_BPA.shape[0], device=x_BPA.device)  # original indices of unfinished examples
        eps_BPA = torch.empty_like(x_BPA)
        for depth in range(1, int(loops_B.max()) + 1):
            for block in self._refinement_stage(depth - 1):
                h_BPD = block(h_BPD, ctx_BLD, k_BD)
            stop_B = loops_B[active_B] == depth
            if stop_B.any():
                eps_BPA[active_B[stop_B]] = self._decode(h_BPD[stop_B], k_BD[stop_B], ctx_BLD[stop_B])
                active_B, h_BPD, k_BD, ctx_BLD = active_B[~stop_B], h_BPD[~stop_B], k_BD[~stop_B], ctx_BLD[~stop_B]
        self._loop_counts_R += torch.bincount(loops_B - 1, minlength=self.n_loops)
        return eps_BPA

    def inference_metrics(self, reset=False):
        """Executed loops since the last reset, read by rollout evaluation; same keys as the hard-exit policy."""
        count_R = self._loop_counts_R.detach().cpu().clone()
        if reset:
            self._loop_counts_R.zero_()
        total = count_R.sum().item()
        if not total:
            return {}
        mean = (count_R * torch.arange(1, self.n_loops + 1)).sum().item() / total
        return {"mean_loops": mean, "mean_blocks": self.n_pre_layers + mean * self.n_loop_layers + self.n_post_layers,
                "denoise_examples": total,
                **{f"exit_fraction_{r}": count_R[r - 1].item() / total for r in range(1, self.n_loops + 1)}}
