"""WandB + run_dir/metrics.jsonl (+ run_dir/episodes.jsonl for per-episode arrays). Keys must start with train/ or
test/ (metric table: AGENTS.md). Dims: F video frames, H height, W width, C rgb, E episodes."""
from pathlib import Path
import json
import re

import imageio
import numpy as np
import wandb
from omegaconf import OmegaConf


class Logger:
    def __init__(self, cfg):
        self.dir = Path(cfg.run_dir)
        wandb.init(project=cfg.wandb.project, entity=cfg.wandb.entity, mode=cfg.wandb.mode, name=cfg.name,
                   group=cfg.git.branch, id=re.sub(r"[^\w-]", "-", f"{cfg.git.branch}-{cfg.name}"), resume="allow",
                   dir=cfg.run_dir, config=OmegaConf.to_container(cfg, resolve=True))
        # step is a logged axis, not wandb's internal step, which rejects steps below its value on resume
        wandb.define_metric("step")
        for prefix in ("train", "test"):
            wandb.define_metric(f"{prefix}/*", step_metric="step")

    def log(self, metrics, step):
        bad = [k for k in metrics if k.split("/")[0] not in ("train", "test")]
        if bad:
            raise ValueError(f"metric keys must start with train/ or test/: {bad}")
        out, episodes = {}, {}
        for k, v in metrics.items():
            if isinstance(v, np.ndarray) and v.ndim == 1:  # per-episode values [E]: file only
                episodes[k] = v.tolist()
            elif isinstance(v, np.ndarray) and v.ndim == 4:  # video [F, H, W, C] u8
                path = self.dir / "videos" / f"{k.replace('/', '_')}_{step}.mp4"
                path.parent.mkdir(exist_ok=True)
                imageio.mimwrite(path, v, fps=20)
                out[k] = wandb.Video(str(path))
            else:
                out[k] = float(v)
        wandb.log({"step": step, **out})
        with open(self.dir / "metrics.jsonl", "a") as f:
            f.write(json.dumps({"step": step, **{k: v for k, v in out.items() if isinstance(v, float)}}) + "\n")
        if episodes:
            with open(self.dir / "episodes.jsonl", "a") as f:
                f.write(json.dumps({"step": step, **episodes}) + "\n")

    def finish(self):
        wandb.finish()