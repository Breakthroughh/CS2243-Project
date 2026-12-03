"""Initialize a frozen XSA backbone or trained hard-exit policy, then reuse resumable training."""
from pathlib import Path

from omegaconf import OmegaConf

from src import checkpoint
from src.gate_diagnostics import DiagnosticLogger, GateDiagnostics
from src.training.baseline import train as baseline_train


def load_initial(policy, path, require_controller=False):
    """Require matching architecture/noise schedule before loading; never silently train a random backbone."""
    state = checkpoint.load(path)
    if require_controller and not any(key.startswith("halt.") for key in state["policy"]):
        raise ValueError("Adaptive evaluation requires a trained hard-exit controller checkpoint.")
    saved = state.get("policy_config")
    config_path = Path(path).with_name("config.yaml")
    if saved is None and config_path.exists():
        saved = OmegaConf.to_container(OmegaConf.load(config_path).policy, resolve=True)
    if saved is None:
        raise ValueError("Source checkpoint needs policy_config or its sibling config.yaml.")
    current = dict(policy._hub_mixin_config)
    architecture = ("action_horizon", "obs_horizon", "d_model", "n_heads", "n_pre_layers", "n_loop_layers",
                    "n_post_layers", "n_loops", "n_train_steps", "lang_model")
    if any(saved.get(key) != current[key] for key in architecture):
        raise ValueError("Source policy architecture/noise schedule differs from the hard-exit policy.")
    target = saved.get("_target_")
    if target not in ("src.policies.dit_looped_xsa.LoopedDiTXSAPolicy",
                      "src.policies.dit_hard_exit.HardExitDiTPolicy"):
        raise ValueError("Source must be a deeply supervised XSA or hard-exit checkpoint.")
    if target.endswith("HardExitDiTPolicy"):
        policy.load_state_dict(state["policy"], strict=True)
    else:
        missing, unexpected = policy.load_state_dict(state["policy"], strict=False)
        expected = {key for key in policy.state_dict() if key.startswith("halt.")}
        if set(missing) != expected or unexpected:
            raise ValueError("Source checkpoint does not contain exactly the complete frozen backbone.")
    return state.get("step", 0)


def train(cfg, policy, train_set, test_set, logger, evaluate):
    if not (Path(cfg.run_dir) / "latest.pt").exists():
        load_initial(policy, cfg.train.checkpoint)
    if cfg.train.get("gate_diagnostics", True):
        policy.gate_diagnostics = GateDiagnostics(cfg.run_dir)
        logger = DiagnosticLogger(logger, policy.gate_diagnostics)
    step = baseline_train(cfg, policy, train_set, test_set, logger, evaluate)
    if policy.gate_diagnostics is not None:
        policy.gate_diagnostics.optimizer_step = step
    return step


def eval_only(cfg, policy, train_set, test_set, logger, evaluate):
    """src.run performs final evaluation; allow fixed-depth controls from the original XSA checkpoint."""
    step = load_initial(policy, cfg.train.checkpoint, require_controller=not policy.forced_loops)
    if cfg.train.get("gate_diagnostics", True):
        policy.gate_diagnostics = GateDiagnostics(cfg.run_dir)
        policy.gate_diagnostics.optimizer_step = step
    return step
