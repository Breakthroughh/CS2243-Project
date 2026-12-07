"""Eval-only: load a trained deep-supervised XSA checkpoint into a loop-schedule policy; src.run does the eval."""
from src.training.hard_exit import load_initial


def eval_only(cfg, policy, train_set, test_set, logger, evaluate):
    """-> the source checkpoint's step. load_initial rejects a mismatched architecture or an incomplete backbone."""
    return load_initial(policy, cfg.train.checkpoint)
