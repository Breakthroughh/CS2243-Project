"""Gate observations on the Volume, without changing training or sampling decisions.
Dims: B examples, R loops, C action chunks, K diffusion timesteps, T executed rollout action steps.
"""
import gzip
import itertools
import json
from pathlib import Path
import uuid

import numpy as np
import torch


class GateDiagnostics:
    def __init__(self, run_dir):
        self.root = Path(run_dir) / "gate_diagnostics"
        self.root.mkdir(parents=True, exist_ok=True)
        self.session_id = uuid.uuid4().hex  # identify replayed optimizer steps after a resume
        self.optimizer_step = None
        self.pending = {"train": [], "test": []}

    def record_batch(self, split, values):
        """Keep per-example [B,R] errors/probabilities until the optimizer-step logger flushes them."""
        self.pending[split].append({k: v.detach().cpu().tolist() if torch.is_tensor(v) else v
                                    for k, v in values.items()})

    def flush(self, split, step):
        rows = self.pending[split]
        if not rows:
            return
        with gzip.open(self.root / f"{split}.jsonl.gz", "at", encoding="utf-8") as f:
            for i, row in enumerate(rows):
                f.write(json.dumps(dict(session_id=self.session_id, optimizer_step=step, batch_index=i, **row)) + "\n")
        rows.clear()

    def begin_evaluation(self, n_noise_steps, n_loops):
        for index in itertools.count():
            path = self.root / f"eval_{index:04d}"
            try:
                path.mkdir()
                break
            except FileExistsError:
                continue
        self.evaluation_dir = path
        self.n_noise_steps, self.n_loops = n_noise_steps, n_loops
        self.counts = {}
        (path / "metadata.json").write_text(json.dumps({
            "schema_version": 1, "session_id": self.session_id, "optimizer_step": self.optimizer_step,
            "n_noise_steps": n_noise_steps, "n_loops": n_loops,
            "action_indexing": "Zero-based, excludes settling; action_end is exclusive.",
            "count_axes": ["rollout_action_step", "denoising_step_k", "loop_depth_minus_one"],
            "stop_probability": "Last axis is depths 1..R-1; NaN means the gate was not evaluated.",
            "action_counts": "Each executed action inherits its chunk's decision.",
            "decision_counts": "One count per chunk/noise-step decision at the chunk's action_start."}, indent=2))

    def record_episode(self, suite, task, split, episode_index, episode):
        """Save exact decisions. Action ranges are zero-based [start,end), excluding settling steps.
        The depth is shared by all action tokens in a chunk; unvisited gate probabilities are NaN.
        """
        traces = episode.pop("gate_trace")
        start_C = np.asarray([row["action_start"] for row in traces], dtype=np.int32)
        end_C = np.asarray([row["action_end"] for row in traces], dtype=np.int32)
        k_CK = np.stack([row["denoising_step"][:, 0] for row in traces])
        loops_CK = np.stack([row["loop_count"][:, 0] for row in traces])
        probability_CKR = np.stack([row["stop_probability"][:, 0] for row in traces])
        directory = self.evaluation_dir / split / suite / task
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(directory / f"episode_{episode_index:04d}.npz", schema_version=1,
                            action_start=start_C, action_end=end_C, denoising_step=k_CK,
                            loop_count=loops_CK, stop_probability=probability_CKR,
                            episode_steps=episode["steps"], score=episode["score"],
                            split=split, suite=suite, task=task, episode_index=episode_index)
        key = (split, suite)
        if key not in self.counts:
            self.counts[key] = {name: np.zeros((0, self.n_noise_steps, self.n_loops), dtype=np.int64)
                                for name in ("action_counts", "decision_counts")}
        counts = self.counts[key]
        extra = episode["steps"] - counts["action_counts"].shape[0]
        if extra > 0:
            for name in counts:
                counts[name] = np.pad(counts[name], ((0, extra), (0, 0), (0, 0)))
        for start, end, steps_K, depths_K in zip(start_C, end_C, k_CK, loops_CK):
            np.add.at(counts["decision_counts"], (start, steps_K, depths_K - 1), 1)
            # Each executed action inherits its chunk's decisions; do not count unexecuted tail actions.
            for action_step in range(start, end):
                np.add.at(counts["action_counts"], (action_step, steps_K, depths_K - 1), 1)

    def finish_evaluation(self):
        for (split, suite), counts in self.counts.items():
            directory = self.evaluation_dir / split / suite
            np.savez_compressed(directory / "distributions.npz", **counts,
                                denoising_step=np.arange(self.n_noise_steps),
                                loop_depth=np.arange(1, self.n_loops + 1))
            plot_distributions(counts["action_counts"], counts["decision_counts"], directory / "distributions.png")


class DiagnosticLogger:
    """Annotate buffered microbatches/validation batches with the real optimizer step."""
    def __init__(self, logger, diagnostics):
        self.logger, self.diagnostics = logger, diagnostics

    def log(self, metrics, step):
        self.diagnostics.optimizer_step = step
        for split in ("train", "test"):
            if f"{split}/loss" in metrics:
                self.diagnostics.flush(split, step)
        self.logger.log(metrics, step)


def plot_distributions(counts_TKR, decisions_TKR, path):
    """Full conditional depth distributions, plus a joint action-step/noise-step mean heatmap."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    T, K, R = counts_TKR.shape
    support_TK = counts_TKR.sum(-1)
    mean_TK = np.divide((counts_TKR * np.arange(1, R + 1)).sum(-1), support_TK,
                        out=np.full((T, K), np.nan), where=support_TK > 0)
    fig = Figure(figsize=(16, 4.5), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 3)
    mesh = axes[0].imshow(np.ma.masked_invalid(mean_TK[:, ::-1]), aspect="auto", vmin=1, vmax=R,
                          extent=(K - 0.5, -0.5, T - 0.5, -0.5), interpolation="nearest")
    fig.colorbar(mesh, ax=axes[0], label="Mean executed loops")
    axes[0].set(xlabel="Denoising step k (high noise → low noise)", ylabel="Rollout action step (0-based)",
                title="Joint behavior (blank = no observations)")
    for ax, counts, label, unit in ((axes[1], decisions_TKR.sum(0), "Denoising step k", "gate decisions"),
                                    (axes[2], counts_TKR.sum(1), "Rollout action step (0-based)", "executed actions")):
        support = counts.sum(-1, keepdims=True)
        fractions = np.divide(counts, support, out=np.zeros_like(counts, dtype=float), where=support > 0)
        observed = support[:, 0] > 0
        ax.stackplot(np.arange(len(counts))[observed], fractions[observed].T,
                     labels=[f"Loop {r}" for r in range(1, R + 1)])
        ax.set(xlabel=label, ylabel=f"Fraction of {unit}", ylim=(0, 1), title="Exit-depth distribution")
    axes[1].invert_xaxis()
    axes[2].legend(loc="lower right")
    fig.savefig(path, dpi=150)
