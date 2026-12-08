"""LIBERO rollouts -> train/test metrics. train split = initial states of training demos; test = official init states.
Dims: O obs horizon, P action horizon, V views (agentview, wrist), H height, W width, C rgb, S state (8), A action (7),
Q quaternion (4, xyzw), X sim state, F video frames, E episodes."""
from collections import deque
from functools import partial
from pathlib import Path
import os
import time

import h5py
import numpy as np
import torch
import yaml

NOOP_A = np.array([0, 0, 0, 0, 0, 0, -1], np.float32)


def configure_libero(root="/opt/LIBERO"):
    # LIBERO otherwise prompts for configuration on first import.
    base = Path(root) / "libero/libero"
    folder = Path(os.environ.get("LIBERO_CONFIG_PATH", "/root/.libero"))
    folder.mkdir(parents=True, exist_ok=True)
    datasets = Path("/tmp/libero-datasets")
    datasets.mkdir(exist_ok=True)
    config = dict(benchmark_root=str(base), bddl_files=str(base / "bddl_files"),
                  init_states=str(base / "init_files"), assets=str(base / "assets"), datasets=str(datasets))
    (folder / "config.yaml").write_text(yaml.safe_dump(config))


def libero_tasks(suite):
    configure_libero()
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv
    bench = benchmark.get_benchmark_dict()[suite](task_order_index=0)
    tasks = []
    for i in range(bench.get_num_tasks()):
        task = bench.get_task(i)
        # 128px cameras match the HDF5 demo images
        tasks.append(dict(name=task.name, instruction=task.language, init_states=bench.get_task_init_states(i),
                          make_env=partial(OffScreenRenderEnv, bddl_file_name=bench.get_task_bddl_file_path(i),
                                           camera_heights=128, camera_widths=128)))
    return tasks


def demo_init_states(path, n):
    with h5py.File(path) as f:
        return [f[f"data/demo_{i}/states"][0] for i in range(n)]  # first demos = train split


def quat2axisangle(quat_Q):
    w = np.clip(quat_Q[3], -1, 1)
    den = np.sqrt(1 - w * w)
    return np.zeros(3) if den < 1e-8 else quat_Q[:3] * 2 * np.arccos(w) / den


def obs_from_sim(raw):
    """Sim obs -> {state [S] f32, image [V, H, W, C] u8}, matching src/data.py samples."""
    state_S = np.concatenate([raw["robot0_eef_pos"], quat2axisangle(raw["robot0_eef_quat"]), raw["robot0_gripper_qpos"]])
    return {"state": state_S.astype(np.float32),
            "image": np.stack([raw["agentview_image"], raw["robot0_eye_in_hand_image"]])}


def _episode(env, policy, init_state_X, instruction, cfg, max_steps, record):
    """Episode coroutine: yield an observation, receive (action chunk, inference seconds, share of that call)."""
    env.reset()
    raw = env.set_init_state(init_state_X)
    policy.reset()
    
    for _ in range(cfg.eval.settle_steps): # let the environment settle after init to prevent wobbles, weird physics gaps
        raw, *_ = env.step(NOOP_A) # TODO: update from noop

    # setup bookkeeping, 
    history = deque([obs_from_sim(raw)] * cfg.data.obs_horizon, maxlen=cfg.data.obs_horizon) # 1. autodrop after O; 2. double ended queue for pop/push at both ends
    rewards, frames_HWC, infer_s, infer_calls, done = [], [], 0.0, 0.0, False
    
    while not done and len(rewards) < max_steps:
        obs = {k: torch.from_numpy(np.stack([h[k] for h in history]))[None].to(policy.device)  # [1, O, ...]
               for k in ("state", "image")} # history / obs updated after each block of actions
               # NOTE: any past obs cache management / context management could be done here re: 2420 project
        action_PA, elapsed, call_share = yield {**obs, "lang": [instruction]}
        infer_s += elapsed
        infer_calls += call_share
        
        # step through each block
        for action_A in action_PA:
            raw, reward, done, _ = env.step(action_A)
            rewards.append(reward) # get reward from stepped env
            history.append(obs_from_sim(raw)) # NOTE: any past obs cache management / context management could be done here re: 2420 project
            if record:
                frames_HWC.append(raw["agentview_image"][::-1])  # display-only flip
            if done or len(rewards) == max_steps:
                break

    return dict(score=max(rewards), reward=sum(rewards), steps=len(rewards), infer_s=infer_s, infer_calls=infer_calls,
                video_FHWC=np.stack(frames_HWC) if record else None)


def _drive_episodes(episodes, policy, cfg):
    """Batch active episodes; split each call's time and count across them, so sums over episodes give
    throughput (control_hz) and time per predict_action call (policy_inference_ms)."""
    active = [(i, generator, next(generator)) for i, generator in enumerate(episodes)]
    results = [None] * len(episodes)
    while active:
        obs = {k: torch.cat([item[2][k] for item in active]) for k in ("state", "image")}
        obs["lang"] = [item[2]["lang"][0] for item in active]
        start = time.perf_counter()
        with torch.no_grad():
            actions_BPA = policy.predict_action(obs)[:, :cfg.eval.n_action_steps].cpu().numpy()
        elapsed = (time.perf_counter() - start) / len(active)
        remaining = []
        for (index, generator, _), action_PA in zip(active, actions_BPA):
            try:
                remaining.append((index, generator, generator.send((action_PA, elapsed, 1 / len(active)))))
            except StopIteration as done:
                results[index] = done.value
        active = remaining
    return results


def episode(env, policy, init_state_X, instruction, cfg, max_steps, record):
    return _drive_episodes([_episode(env, policy, init_state_X, instruction, cfg, max_steps, record)], policy, cfg)[0]


def _task_episodes(task, envs, states_X, policy, cfg, max_steps, record, batch_size):
    for start in range(0, len(states_X), batch_size):
        # Reuse the simulator pool across chunks; every episode gets a fresh history and reset.
        episodes = [_episode(env, policy, state_X, task["instruction"], cfg, max_steps,
                             record=record and start == 0 and i == 0)
                    for i, (env, state_X) in enumerate(zip(envs, states_X[start:start + batch_size]))]
        yield from _drive_episodes(episodes, policy, cfg)


def evaluate(policy, cfg, root):
    """-> {split}/{suite}/{mean_score,episode_scores,video}, {split}/{mean_score,mean_reward,control_hz,
    policy_inference_ms}, plus {split}/<k> from policy.inference_metrics() if the policy has it.
    episode_scores [E] is ordered task then init state. Gated by cfg.eval.suites."""
    was_training = policy.training
    batch_size = cfg.eval.get("batch_size", 1)
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("eval.batch_size must be a positive integer")
    if batch_size > 1 and not policy.supports_batched_rollouts:
        raise ValueError("This policy does not support batched rollout resets; use eval.batch_size=1")
    policy.eval()
    results = {}  # (split, suite) -> [episode]
    compute_metrics = getattr(policy, "inference_metrics", None)  # executed loops since the last reset
    compute = {"train": [], "test": []}
    try:
        for suite in (s for s, on in cfg.eval.suites.items() if on):
            for task in libero_tasks(suite):
                init_states = {"train": demo_init_states(Path(root) / suite / f"{task['name']}_demo.hdf5", cfg.eval.n_train),
                               "test": task["init_states"][:cfg.eval.n_test]}
                envs = []
                try:
                    for _ in range(min(batch_size, max(map(len, init_states.values())))):
                        envs.append(task["make_env"]())
                    for split, states_X in init_states.items():
                        eps = results.setdefault((split, suite), [])
                        if compute_metrics is not None:
                            compute_metrics(reset=True)
                        eps.extend(_task_episodes(task, envs, states_X, policy, cfg, cfg.eval.max_steps[suite],
                                                  record=cfg.eval.video and not eps, batch_size=batch_size))
                        if compute_metrics is not None:
                            compute[split].append(compute_metrics(reset=True))
                finally:
                    for env in envs:
                        env.close()
    finally:
        policy.train(was_training)
    metrics = {}
    for split in ("train", "test"):
        split_eps = []
        for (s, suite), eps in results.items():
            if s != split or not eps:
                continue
            split_eps += eps
            metrics[f"{split}/{suite}/mean_score"] = float(np.mean([e["score"] for e in eps]))
            metrics[f"{split}/{suite}/episode_scores"] = np.array([e["score"] for e in eps], np.float32)  # [E]
            if eps[0]["video_FHWC"] is not None:
                metrics[f"{split}/{suite}/video"] = eps[0]["video_FHWC"]
        if split_eps:
            metrics[f"{split}/mean_score"] = float(np.mean([e["score"] for e in split_eps]))
            metrics[f"{split}/mean_reward"] = float(np.mean([e["reward"] for e in split_eps]))
            metrics[f"{split}/control_hz"] = sum(e["steps"] for e in split_eps) / sum(e["infer_s"] for e in split_eps)
            metrics[f"{split}/policy_inference_ms"] = (1000 * sum(e["infer_s"] for e in split_eps)
                                                       / sum(e["infer_calls"] for e in split_eps))
        records = [r for r in compute[split] if r]
        total = sum(r["denoise_examples"] for r in records)
        for key in (records[0] if records else {}):  # per-task means, weighted by denoiser examples
            metrics[f"{split}/{key}"] = total if key == "denoise_examples" else sum(
                r[key] * r["denoise_examples"] for r in records) / total
    return metrics
