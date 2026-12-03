"""Frozen XSA looped DiT with a learned hard exit for each action chunk and diffusion step.
Dims: B batch, P action horizon, A action (7), R loops, L context tokens, D model width, K noise steps.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

from src.policies.dit import modulate, timestep_embedding
from src.policies.dit_looped_xsa import LoopedDiTXSAPolicy


def oracle_depth(loss_BR, cost_R, cost_weight):
    """One-based best exit per example; ties select the earliest depth."""
    return (loss_BR + cost_weight * cost_R).argmin(-1) + 1


class HardExitDiTPolicy(LoopedDiTXSAPolicy):
    def __init__(self, action_horizon: int, obs_horizon: int, d_model: int = 256, n_heads: int = 4,
                 n_pre_layers: int = 2, n_loop_layers: int = 2, n_post_layers: int = 2, n_loops: int = 4,
                 oracle_cost: float = 0.001, exit_threshold: float = 0.5, forced_loops: int = 0,
                 n_train_steps: int = 100, n_inference_steps: int = 100, pretrained_vision: bool = True,
                 lang_model: str = "openai/clip-vit-base-patch32"):
        if n_loops < 2 or not math.isfinite(oracle_cost) or oracle_cost < 0:
            raise ValueError("Need at least two loops and a finite, nonnegative oracle_cost.")
        if not 0 < exit_threshold < 1:
            raise ValueError("exit_threshold must lie strictly between zero and one.")
        if type(forced_loops) is not int or not 0 <= forced_loops <= n_loops:
            raise ValueError("forced_loops must be zero (adaptive) or a valid exit depth.")
        if not 1 <= n_inference_steps <= n_train_steps or n_train_steps % n_inference_steps:
            raise ValueError("n_inference_steps must divide n_train_steps.")
        super().__init__(action_horizon=action_horizon, obs_horizon=obs_horizon, d_model=d_model, n_heads=n_heads,
                         n_pre_layers=n_pre_layers, n_loop_layers=n_loop_layers, n_post_layers=n_post_layers,
                         n_loops=n_loops, n_train_steps=n_train_steps, n_inference_steps=n_inference_steps,
                         pretrained_vision=pretrained_vision, lang_model=lang_model)
        self.oracle_cost, self.exit_threshold, self.forced_loops = oracle_cost, exit_threshold, forced_loops
        self.requires_grad_(False)
        self.halt = nn.Sequential(nn.Linear(2 * d_model + 1, d_model), nn.SiLU(), nn.Linear(d_model, 1))
        nn.init.zeros_(self.halt[-1].weight)
        nn.init.constant_(self.halt[-1].bias, -2.0)  # initially prefer continuing
        self.register_buffer("_exit_counts_KR", torch.zeros(n_train_steps, n_loops, dtype=torch.long), persistent=False)
        self.gate_diagnostics = None
        self._gate_trace = None
        self.train()

    def train(self, mode=True):
        # Keep pretrained dropout/BatchNorm frozen even while the controller is training.
        super().train(False)
        self.training = mode
        self.halt.train(mode)
        return self

    def _prepare(self, x_BPA, k_B, ctx_BLD):
        k_BD = self.step_mlp(timestep_embedding(k_B, self.action_emb_PD.shape[-1]))
        h_BPD = self.action_in(x_BPA) + self.action_emb_PD
        for block in self.blocks[:self.n_pre_layers]:
            h_BPD = block(h_BPD, ctx_BLD, k_BD)
        return h_BPD, k_BD

    def _features(self, h_BPD, k_BD, depth):
        depth_B1 = h_BPD.new_full((h_BPD.shape[0], 1), depth / self.n_loops)
        return torch.cat([h_BPD.mean(1), k_BD, depth_B1], -1)

    def halt_logits(self, h_BPD, k_BD, depth):
        return self.halt(self._features(h_BPD, k_BD, depth)).squeeze(-1)

    def _decode(self, h_BPD, k_BD, ctx_BLD):
        for block in self.blocks[self.n_pre_layers + self.n_loop_layers:]:
            h_BPD = block(h_BPD, ctx_BLD, k_BD)
        shift, scale = self.final_ada(k_BD)[:, None].chunk(2, -1)
        return self.action_out(modulate(self.final_norm(h_BPD), shift, scale))

    def denoise(self, x_BPA, k_B, ctx_BLD):
        """Compact unfinished examples; skipped refinement/decoder branches are never executed."""
        h_BPD, k_BD = self._prepare(x_BPA, k_B, ctx_BLD)
        active_B = torch.arange(x_BPA.shape[0], device=x_BPA.device)
        eps_BPA = torch.empty_like(x_BPA)
        max_depth = self.forced_loops or self.n_loops
        if self._gate_trace is not None:
            depth_B = torch.empty_like(k_B)
            probability_BR = x_BPA.new_full((x_BPA.shape[0], self.n_loops - 1), float("nan"))
        for depth in range(1, max_depth + 1):
            for block in self._refinement_stage(depth - 1):
                h_BPD = block(h_BPD, ctx_BLD, k_BD)
            if depth == max_depth:
                stop_B = torch.ones(active_B.shape[0], dtype=torch.bool, device=x_BPA.device)
            elif self.forced_loops:
                continue  # fixed-depth control has no gate overhead
            else:
                probability_B = self.halt_logits(h_BPD, k_BD, depth).sigmoid()
                stop_B = probability_B >= self.exit_threshold
                if self._gate_trace is not None:
                    probability_BR[active_B, depth - 1] = probability_B
            exited_B = active_B[stop_B]
            if exited_B.numel():
                if self._gate_trace is not None:
                    depth_B[exited_B] = depth
                eps_BPA[exited_B] = self._decode(h_BPD[stop_B], k_BD[stop_B], ctx_BLD[stop_B])
                self._exit_counts_KR.index_put_((k_B[exited_B], torch.full_like(exited_B, depth - 1)),
                                                torch.ones_like(exited_B), accumulate=True)
            active_B = active_B[~stop_B]
            if not active_B.numel():
                break
            h_BPD, k_BD, ctx_BLD = h_BPD[~stop_B], k_BD[~stop_B], ctx_BLD[~stop_B]
        if self._gate_trace is not None:
            self._gate_trace.append((k_B.detach().clone(), depth_B.detach(), probability_BR.detach()))
        return eps_BPA

    def begin_gate_trace(self):
        """Start one action-chunk trace; no device transfers occur inside the timed sampler."""
        self._gate_trace = []

    def pop_gate_trace(self):
        """Return numpy arrays [denoising calls,B,...] outside the inference timer, then release the trace."""
        trace, self._gate_trace = self._gate_trace, None
        return {key: torch.stack([row[i] for row in trace]).cpu().numpy()
                for i, key in enumerate(("denoising_step", "loop_count", "stop_probability"))}

    def compute_loss(self, batch):
        """Train only the gate on full-depth oracle labels; no rollout exits are used for these labels."""
        with torch.no_grad():
            action_BPA = batch["action"]
            k_B = torch.randint(len(self.alpha_bar_K), (action_BPA.shape[0],), device=self.device)
            a_B11 = self.alpha_bar_K[k_B][:, None, None]
            noise_BPA = torch.randn_like(action_BPA)
            x_BPA = a_B11.sqrt() * action_BPA + (1 - a_B11).sqrt() * noise_BPA
            ctx_BLD = self.encode(batch)
            h_BPD, k_BD = self._prepare(x_BPA, k_B, ctx_BLD)
            features, errors = [], []
            for depth in range(1, self.n_loops + 1):
                for block in self._refinement_stage(depth - 1):
                    h_BPD = block(h_BPD, ctx_BLD, k_BD)
                features.append(self._features(h_BPD, k_BD, depth))
                errors.append((self._decode(h_BPD, k_BD, ctx_BLD) - noise_BPA).square().mean((1, 2)))
            error_BR = torch.stack(errors, -1)
            cost_R = self.n_pre_layers + self.n_loop_layers * torch.arange(1, self.n_loops + 1, device=self.device)
            cost_R = cost_R + self.n_post_layers
            target_B = oracle_depth(error_BR, cost_R, self.oracle_cost)
        logits_BR = self.halt(torch.stack(features[:-1], 1)).squeeze(-1)
        depth_1R = torch.arange(1, self.n_loops, device=self.device)[None]
        reached_BR = depth_1R <= target_B[:, None]
        stop_BR = depth_1R == target_B[:, None]
        loss_BR = F.binary_cross_entropy_with_logits(logits_BR, stop_BR.float(), reduction="none")
        # Average each example's reached decisions, then average examples equally.
        loss = ((loss_BR * reached_BR).sum(-1) / reached_BR.sum(-1)).mean()
        correct_BR = (logits_BR.sigmoid() >= self.exit_threshold) == stop_BR
        probability_BR = logits_BR.detach().sigmoid()
        predicted_B = torch.where(probability_BR >= self.exit_threshold, depth_1R, self.n_loops).amin(-1)
        noise_optimal_B = error_BR.argmin(-1) + 1
        if self.gate_diagnostics is not None:
            self.gate_diagnostics.record_batch("train" if self.training else "test",
                {"denoising_step": k_B, "noise_mse": error_BR, "block_cost": cost_R,
                 "oracle_cost": self.oracle_cost, "exit_threshold": self.exit_threshold,
                 "oracle_depth": target_B, "noise_optimal_depth": noise_optimal_B,
                 "predicted_depth": predicted_B, "stop_probability": probability_BR})
        return {"loss": loss, "oracle_loops": target_B.float().mean(),
                "gate_accuracy": correct_BR[reached_BR].float().mean().detach(),
                "predicted_loops": predicted_B.float().mean(),
                **{f"noise_mse_loop_{r}": error_BR[:, r - 1].mean() for r in range(1, self.n_loops + 1)},
                **{f"oracle_fraction_{r}": (target_B == r).float().mean() for r in range(1, self.n_loops + 1)},
                **{f"noise_optimal_fraction_{r}": (noise_optimal_B == r).float().mean() for r in range(1, self.n_loops + 1)},
                **{f"predicted_fraction_{r}": (predicted_B == r).float().mean() for r in range(1, self.n_loops + 1)}}

    def inference_metrics(self, reset=False):
        """Actual executed depths, collected by rollout evaluation; CPU transfer happens only here."""
        counts_KR = self._exit_counts_KR.detach().cpu().clone()
        if reset:
            self._exit_counts_KR.zero_()
        count_R = counts_KR.sum(0)
        total = count_R.sum().item()
        if not total:
            return {}
        depth_R = torch.arange(1, self.n_loops + 1)
        mean = (count_R * depth_R).sum().item() / total
        metrics = {"mean_loops": mean, "mean_blocks": self.n_pre_layers + mean * self.n_loop_layers + self.n_post_layers,
                   "denoise_examples": total,
                   **{f"exit_fraction_{r}": count_R[r - 1].item() / total for r in range(1, self.n_loops + 1)}}
        for i, counts in enumerate(torch.tensor_split(counts_KR, 4)):
            n = counts.sum().item()
            if n:
                metrics[f"noise_quartile_{i}/mean_loops"] = (counts.sum(0) * depth_R).sum().item() / n
                metrics[f"noise_quartile_{i}/denoise_examples"] = n
        return metrics
