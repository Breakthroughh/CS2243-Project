"""Atomic torch checkpoints (write tmp, then rename) + RNG state for exact resume.
on_save: callables run after every save (compute/app.py registers volume.commit, so checkpoints survive a hard kill)."""
import os
import random

import numpy as np
import torch
from omegaconf import OmegaConf

on_save = []


def validate_policy(cfg, saved_policy):
    if saved_policy != OmegaConf.to_container(cfg.policy, resolve=True):
        raise ValueError("Policy configuration differs or is unavailable; use a new run name.")


def save(path, **state):
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    for hook in on_save:
        hook()


def load(path):
    return torch.load(path, weights_only=False)


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def set_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def evaluate_saved(path, policy, logger, evaluate):
    """Retry pending evaluation from committed weights without changing training randomness."""
    state = load(path)
    policy.eval()
    rng = state.get("rng", rng_state())
    set_rng_state(rng)
    try:
        logger.log(evaluate(policy), state["step"])
    finally:
        set_rng_state(rng)
    state.update(eval_pending=False, last_eval_step=state["step"])
    save(path, **state)
