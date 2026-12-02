"""Baseline training loop. YOURS: make_optimizer, update (pure torch; defaults below are a plain BC step).
The rest is scaffolding: protocol logging, test loss, eval schedule, atomic checkpoint + resume (tests/test_train.py)."""
from pathlib import Path

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from src import checkpoint


def make_optimizer(cfg, policy):
    return torch.optim.AdamW(policy.parameters(), lr=cfg.train.lr)


def update(cfg, policy, optimizer, batch):
    """One optimizer step -> {"loss", "grad_norm", **policy metrics} (scalars)."""
    out = policy.compute_loss(batch)
    optimizer.zero_grad()
    out["loss"].backward()
    out["grad_norm"] = torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.train.grad_clip)
    optimizer.step()
    return out


def to_device(batch, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def train(cfg, policy, train_set, test_set, logger, evaluate):
    """-> final global step. Resumes from run_dir/latest.pt if present."""
    path = Path(cfg.run_dir) / "latest.pt"
    optimizer = make_optimizer(cfg, policy)
    start_epoch, step, last_eval_step = 0, 0, None
    if path.exists():
        state = checkpoint.load(path)
        saved_policy = state.get("policy_config")
        config_path = path.with_name("config.yaml")
        if saved_policy is None and config_path.exists():
            saved_policy = OmegaConf.to_container(OmegaConf.load(config_path).policy, resolve=True)
        checkpoint.validate_policy(cfg, saved_policy)
        policy.load_state_dict(state["policy"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch, step = state["epoch"], state["step"]
        last_eval_step = state.get("last_eval_step")
        if "rng" in state:
            checkpoint.set_rng_state(state["rng"])

    if cfg.train.max_steps is not None and step >= cfg.train.max_steps:
        snapshot = path.with_name(f"step_{step}.pt")
        if path.exists() and not snapshot.exists():
            checkpoint.save(snapshot, **state)
        return step

    if path.exists() and state.get("eval_pending", False):
        checkpoint.evaluate_saved(path, policy, logger, evaluate)
        last_eval_step = step

    order = torch.Generator()
    loader = DataLoader(train_set, cfg.train.batch_size, shuffle=True, drop_last=True,
                        num_workers=cfg.train.num_workers, generator=order)
    test_loader = DataLoader(test_set, cfg.train.batch_size, num_workers=cfg.train.num_workers)

    for epoch in range(start_epoch, cfg.train.epochs):
        order.manual_seed(cfg.seed + epoch)  # replay only the uncommitted epoch after a stop
        policy.train()
        for batch in loader:
            out = update(cfg, policy, optimizer, to_device(batch, cfg.device))
            step += 1
            logger.log({**{f"train/{k}": v.item() for k, v in out.items()}, "train/lr": optimizer.param_groups[0]["lr"],
                        "train/epoch": epoch, "train/step": step}, step)
            if cfg.train.max_steps is not None and step >= cfg.train.max_steps:
                break
                
        policy.eval()
        with torch.no_grad():
            outs = [policy.compute_loss(to_device(b, cfg.device)) for b in test_loader]
        logger.log({f"test/{k}": torch.stack([o[k] for o in outs]).mean().item() for k in outs[0]}, step)
        rollout_due = (epoch + 1) % cfg.train.eval_every == 0
        finished = epoch + 1 == cfg.train.epochs or (cfg.train.max_steps is not None and step >= cfg.train.max_steps)
        state = dict(policy=policy.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch + 1, step=step,
                     rng=checkpoint.rng_state(), eval_pending=rollout_due, last_eval_step=last_eval_step,
                     policy_config=OmegaConf.to_container(cfg.policy, resolve=True))
        checkpoint.save(path, **state)
        # Retain the evaluated weights even if the rollout is interrupted.
        if rollout_due or finished:
            checkpoint.save(path.with_name(f"step_{step}.pt"), **state)
        if rollout_due:
            checkpoint.evaluate_saved(path, policy, logger, evaluate)
            last_eval_step = step
        if finished:
            break
    return step
