# All experiment runs. MADE BY CLAUDE on DEC 2

Consolidated from the locally available branch tips, remote-tracking refs, and modified worktree logs listed below. Entries are copied from existing `EXPERIMENT_LOG.md` files; no hypotheses or results have been added.

Runs are ordered by their recorded date and time (oldest first). Missing times sort before timed entries on the same day. Times without a timezone remain as recorded; no timezone conversion is inferred. Identical entries are deduplicated, and otherwise identical entries with completed results replace blank-result copies. Different writeups remain separate. Run names alone do not establish identity across branches.

## Runs

### 2026-10-21 19:21 — `e2e-smoke`

Sources: `exp/deepsup-resume`, `exp/deepsup-resume (uncommitted worktree)`, `exp/dit-baseline`, `exp/dit-looped`, `exp/dit-untied`, `exp/eval-sweep`, `exp/eval-sweep (uncommitted worktree)`, `exp/hard-exit-loops`, `exp/hard-exit-loops (uncommitted worktree)`, `exp/loop-convergence`, `main`, `origin/exp/adaptive-loops`, `origin/exp/dit-baseline`, `origin/exp/dit-looped`, `origin/exp/dit-untied`, `origin/exp/eval-sweep`, `origin/exp/vla-baselines`, `origin/main`.

- 2026-10-21, 19:21 EST `e2e-smoke`: hello world, does this work lol
    - Changes: set up infra
    - Expected: this shit works
    - Results: yay

### 2026-11-03 (time unspecified) — `dit-pilot`

Sources: `exp/deepsup-resume`, `exp/deepsup-resume (uncommitted worktree)`, `exp/dit-baseline`, `exp/dit-looped`, `exp/dit-untied`, `exp/eval-sweep`, `exp/eval-sweep (uncommitted worktree)`, `exp/loop-convergence`, `origin/exp/adaptive-loops`, `origin/exp/dit-baseline`, `origin/exp/dit-looped`, `origin/exp/dit-untied`, `origin/exp/eval-sweep`.

- 2026-11-03: `dit-pilot`
    - Changes: running a test first one
    - Expected: i expect it to be ok
    - Results: its ass
    - running da pilot fr
    - Results: yay

### 2026-11-03 15:01 — `baseline` (DIT baseline)

Sources: `exp/deepsup-resume`, `exp/deepsup-resume (uncommitted worktree)`, `exp/dit-baseline`, `exp/dit-looped`, `exp/dit-untied`, `exp/eval-sweep`, `exp/eval-sweep (uncommitted worktree)`, `exp/loop-convergence`, `origin/exp/adaptive-loops`, `origin/exp/dit-baseline`, `origin/exp/dit-looped`, `origin/exp/dit-untied`, `origin/exp/eval-sweep`.

- 2026-11-03, 15:01 EST `baseline`: baseline standard policy from a pretrained model as well as training infrastructure to define a baseline
    - Changes: add new diffusion policy as a subclass + training loop to train; set up task split
    - Expected:
    - Results:

### 2026-11-03 15:01 — `baseline` (VLA baseline)

Sources: `exp/hard-exit-loops`, `exp/hard-exit-loops (uncommitted worktree)`, `main`, `origin/exp/vla-baselines`, `origin/main`.

- 2026-11-03, 15:01 EST `baseline`: baseline standard policy from a pretrained VLA-style model as well as training infrastructure to define a baseline
    - Changes: add new Torch implementations of accepted architectures (Octo 27/93M + RT-1-X 35M) that are generalist robot policies with transformer backbones as well as training loop based on the dit-baseline similar training loop; train on the same LIBERO-Spatial initial task set with IDENTICAL training settings to attempt to reproduce, within noise, the performance of these policies on tasks as reported by their original papers
    - Expected: slightly different results but within noise of the original papers' performances; baselines should also operate within noise of the diffusion policy-style baselines that we established in WandB and on the other branch (roughly 73% performance at 50k steps final eval)
    - Results:

### 2026-11-03 20:49 — `baseline-dit`

Sources: `exp/deepsup-resume`, `exp/deepsup-resume (uncommitted worktree)`, `exp/dit-baseline`, `exp/dit-looped`, `exp/dit-untied`, `exp/eval-sweep`, `exp/eval-sweep (uncommitted worktree)`, `exp/loop-convergence`, `origin/exp/adaptive-loops`, `origin/exp/dit-baseline`, `origin/exp/dit-looped`, `origin/exp/dit-untied`, `origin/exp/eval-sweep`.

- 2026-11-03, 8:49pm `baseline-dit`: longer dit
    - Changes: increase training length
    - Expected: 50% success on libero
    - Results: test score 87%

### 2026-11-04 17:20 — `octo-smoke`

Sources: `exp/hard-exit-loops`, `exp/hard-exit-loops (uncommitted worktree)`, `main`, `origin/exp/vla-baselines`, `origin/main`.

- 2026-11-04, 17:20 EST `octo-smoke`: Octo-small random weights port baseline; prepare the model and the training loop / setup given from the OpenVLA paper
    - Changes: set up Octo on PyTorch
    - Expected: roughly on policy with the Octo paper
    - Results: fair play

### 2026-11-04 17:44 — `octo-small-50k-b64`

Sources: `exp/hard-exit-loops`, `exp/hard-exit-loops (uncommitted worktree)`, `main`, `origin/exp/vla-baselines`, `origin/main`.

- 2026-11-04, 17:44 EST `octo-small-50k-b64`: Octo-small training baseline
    - Changes: N/A
    - Expected: as above
    - Results: 76.6% test success on LIBERO-Spatial benchmark; note Octo has pretraining on OXE robotics dataset for its transformer backbone

### 2026-11-04 17:44 — `rt1x-smoke`

Sources: `exp/hard-exit-loops`, `exp/hard-exit-loops (uncommitted worktree)`, `main`, `origin/exp/vla-baselines`, `origin/main`.

- 2026-11-04, 17:44 EST `rt1x-smoke`: RT-1-X smoke
    - Changes: ported RT-1-X JAX model to Torch and parity tested at both fp64 and fp32; NOTE: ood inputs will cause spikes that, because of noise, can generate high error values
    - Expected: trainable model and reasonable model behaviour
    - Results: yes

### 2026-11-05 00:43 — `rt1x-1f-50k-b64`

Sources: `exp/hard-exit-loops`, `exp/hard-exit-loops (uncommitted worktree)`, `main`, `origin/exp/vla-baselines`, `origin/main`.

- 2026-11-05, 00:43 EST `rt1x-1f-50k-b64`: RT1X training baseline
    - Changes: RT-1-X set up, baseline run
    - Expected: as above
    - Results: <32% test success on LIBERO-Spatial benchmark; does NOT use the USE encoder and pretraining, only has ImageNet encoding

### 2026-11-08 14:55 — `deepsup-looped-dit`

Sources: `exp/deepsup-resume`, `exp/deepsup-resume (uncommitted worktree)`, `exp/dit-looped`, `exp/dit-untied`, `exp/eval-sweep`, `exp/eval-sweep (uncommitted worktree)`, `exp/loop-convergence`, `origin/exp/adaptive-loops`, `origin/exp/dit-looped`, `origin/exp/dit-untied`, `origin/exp/eval-sweep`.

- 2026-11-08, 2:55pm `deepsup-looped-dit`: Add deep supervision to `simple-looped-dit`, still 2 loops
    - Changes: Add deep supervision as in Looped DiT paper. Here loss fxn is just the sum L1 + L2.
    - Expected: Improvement on `simple-looped-dit`
    - Results: 84.8% on LIBERO Spatial, ok but not exceeding baseline

### 2026-11-08 17:39 — `simple-looped-dit-smoke`

Sources: `exp/deepsup-resume`, `exp/deepsup-resume (uncommitted worktree)`, `exp/dit-looped`, `exp/dit-untied`, `exp/eval-sweep`, `exp/eval-sweep (uncommitted worktree)`, `exp/loop-convergence`, `origin/exp/adaptive-loops`, `origin/exp/dit-looped`, `origin/exp/dit-untied`, `origin/exp/eval-sweep`.

- 2026-11-08, 5:39pm `simple-looped-dit-smoke`: Smoke test for below
    - Changes: See below
    - Expected: Working
    - Results:

### 2026-11-08 17:50 — `simple-looped-dit`

Sources: `exp/deepsup-resume`, `exp/deepsup-resume (uncommitted worktree)`, `exp/dit-looped`, `exp/dit-untied`, `exp/eval-sweep`, `exp/eval-sweep (uncommitted worktree)`, `exp/loop-convergence`, `origin/exp/adaptive-loops`, `origin/exp/dit-looped`, `origin/exp/dit-untied`, `origin/exp/eval-sweep`.

- 2026-11-08, 5:50pm `simple-looped-dit`: Naively change baseline to have middle 2 blocks loop twice
    - Changes: Implement looping on 2/6 blocks (2 pre, 2 looped, 2 post)
    - Expected: Same or slight degradation in performance compared to baseline-dit
    - Results: 79.4% on LIBERO Spatial as expected

### 2026-11-10 11:57 — `deepsup-xsa-looped-dit`

Sources: `exp/deepsup-resume`, `exp/deepsup-resume (uncommitted worktree)`, `exp/dit-looped`, `exp/dit-untied`, `exp/eval-sweep`, `exp/eval-sweep (uncommitted worktree)`, `exp/loop-convergence`, `origin/exp/adaptive-loops`, `origin/exp/dit-looped`, `origin/exp/dit-untied`, `origin/exp/eval-sweep`.

- 2026-11-10, 11:57am `deepsup-xsa-looped-dit`: Add XSA to `deepsup-looped-dit`, still 2 loops
    - Changes: Add XSA as in Looped DiT paper. Here loss fxn is just the sum L1 + L2.
    - Expected: Slight improvement on `deepsup-looped-dit`
    - Results: 88% on LIBERO Spatial, ok

### 2026-11-15 15:35 — `l4-deepsup-xsa-looped-dit`

Sources: `exp/deepsup-resume`, `exp/deepsup-resume (uncommitted worktree)`, `exp/dit-looped`, `exp/dit-untied`, `exp/eval-sweep`, `exp/eval-sweep (uncommitted worktree)`, `exp/loop-convergence`, `origin/exp/adaptive-loops`, `origin/exp/dit-looped`, `origin/exp/dit-untied`, `origin/exp/eval-sweep`.

- 2026-11-15, 3:35pm `l4-deepsup-xsa-looped-dit`: Above, but loop 4 times
    - Changes: 4 loops instead of 2
    - Expected: Slight improvement on `deepsup-xsa-looped-dit`
    - Results: 89.2% good

### 2026-11-15 15:40 — `l6-deepsup-xsa-looped-dit`

Sources: `exp/deepsup-resume`, `exp/deepsup-resume (uncommitted worktree)`, `exp/dit-looped`, `exp/dit-untied`, `exp/eval-sweep`, `exp/eval-sweep (uncommitted worktree)`, `exp/loop-convergence`, `origin/exp/adaptive-loops`, `origin/exp/dit-looped`, `origin/exp/dit-untied`, `origin/exp/eval-sweep`.

- 2026-11-15, 3:40pm `l6-deepsup-xsa-looped-dit`: Above, but loop 6 times
    - Changes: 6 loops instead of 2
    - Expected: Slight improvement on `deepsup-xsa-looped-dit`
    - Results: 86.8% worse

### 2026-11-17 14:53 — `loop-convergence-latest`

Sources: `exp/deepsup-resume`, `exp/deepsup-resume (uncommitted worktree)`, `exp/dit-looped`, `exp/dit-untied`, `exp/eval-sweep`, `exp/eval-sweep (uncommitted worktree)`, `exp/loop-convergence`, `origin/exp/adaptive-loops`, `origin/exp/dit-looped`, `origin/exp/dit-untied`, `origin/exp/eval-sweep`.

- 2026-11-17, 2:53pm `loop-convergence-latest`: analysis of loops' representations
    - Changes: N/A
    - Expected: convergence done by 4 loops
    - Results: normal convergence

### 2026-11-17 16:30 — `l6-loop-sweep`

Sources: `exp/deepsup-resume`, `exp/deepsup-resume (uncommitted worktree)`, `exp/dit-looped`, `exp/dit-untied`, `exp/eval-sweep`, `exp/eval-sweep (uncommitted worktree)`, `origin/exp/adaptive-loops`, `origin/exp/dit-looped`, `origin/exp/dit-untied`, `origin/exp/eval-sweep`.

- 2026-11-17, 4:30pm `l6-loop-sweep`: eval on loops
    - Changes: take finished model at 6 loop checkpoint at step 50000 and eval it with different num of loops
    - Expected: evidence of changes between loops on the same model so the learning looper has signal to go off of
    - Results

### 2026-11-20 01:27 — `l4-untied-deepsup-dit`

Sources: `exp/dit-looped`, `origin/exp/dit-looped`.

- 2026-11-20, 1:27am `l4-untied-deepsup-dit`: 12 blocks, "untied" version of `l4-deepsup-xsa-looped-dit`, no xsa.
    - Changes: control for good comparison
    - Expected: similar performance as l4, maybe a bit better
    - Results: 86.6% mean test reward at end

### 2026-11-20 01:27 — `l4-untied-deepsup-xsa-dit`

Sources: `exp/deepsup-resume`, `exp/deepsup-resume (uncommitted worktree)`, `exp/dit-untied`, `origin/exp/adaptive-loops`, `origin/exp/dit-untied`.

- 2026-11-20, 1:27am `l4-untied-deepsup-xsa-dit`: 12 blocks, "untied" version of `l4-deepsup-xsa-looped-dit`
    - Changes: control for good comparison
    - Expected: similar performance as l4, maybe a bit better
    - Results:

### 2026-11-20 17:22 — `dit-12-blocks-75k`

Sources: `exp/dit-looped`, `origin/exp/dit-looped`.

- 2026-11-20, 5:22pm `dit-12-blocks-75k`: vanilla 12 blocks no deepsup. eval often.
    - Changes: New
    - Expected: Hopefully we see where the test score plateus and can see if we really save parameters with looping
    - Results:

### 2026-11-20 17:22 — `l4-deepsup-xsa-75k`

Sources: `exp/dit-looped`, `origin/exp/dit-looped`.

- 2026-11-20, 5:22pm `l4-deepsup-xsa-75k`: eval more often to see where test score plateus.
    - Changes: Eval more often
    - Expected: Same as `l4-deepsup-xsa-looped-dit`
    - Results:

### 2026-11-22 13:52 — `l6-steps-sweep`

Sources: `origin/exp/eval-sweep`.

- 2026-11-22, 1:52pm `l6-steps-sweep`: eval on steps
    - Changes: eval same 6-loop checkpoint with different denoising steps and loops
    = Expected: they might degrade together
    - Results

### 2026-12-01 19:45 — `dit-12block-deepsup-eval10`

Sources: `exp/deepsup-resume (uncommitted worktree)`.

-2026-12-1, 7:45pm `dit-12block-deepsup-eval10`: stoppage-robust 12 block deesup experiment rerun, with more evals (last one only had 3 evals)

### 2026-12-01 20:13 — `l4-deepsup-xsa-checkpoints`

Sources: `exp/dit-looped`, `origin/exp/dit-looped`.

- 2026-12-1, 8:13pm `l4-deepsup-xsa-checkpoints`: need the checkpoints.
    - Changes: save all checkpoints not just the last one

### 2026-12-01 23:17 — `l4-gated-deepsup-xsa-looped-dit`

Sources: `origin/exp/adaptive-loops`.

- 2026-12-1, 11:17pm `l4-gated-deepsup-xsa-looped-dit`: figuring out adaptive compute
    - Changes: add gate that reads hidden state after blocks + diffusion embedding and outputs softmax
    - Expected: Signal of importance based on gate weights
    -

### 2026-12-02 22:28 — `noise_error-compute-tradeoff-lambda0`

Sources: `exp/hard-exit-loops (uncommitted worktree)`.

- 2026-12-2, 22:28 EST `noise_error-compute-tradeoff-lambda0`: Goal is to save compute. So first we save compute by looping on denoising steps that need more of it.

    - Changes: Train a prediction head "gate" attached to a frozen model checkpoint (here using `l4-deepsup-xsa-checkpoints` 34,960 steps checkpoint). The gate is trained by actually doing all depths of looping computation, and then finding the number of loops r^* that minimizes (error in predicted noise) + lambda*(loops saved), where lambda is a hyperparameter. Want gate to continue before r^* and end at r^* . Supervise by labelling the output before r^* as 0, and output at r^* as 1. Ignore the outputs after r^* . At inference time gate will stop the model when it outputs >=0.5.
    - Hyperparams: Lambda = 0 in this experiment.
    - Expected: we will have stopping at loops before 4.
    - Results:

## Notes copied from source logs

These notes retain context for references such as “above” and “below”; their original wording is preserved.

Sources: `exp/deepsup-resume`, `exp/deepsup-resume (uncommitted worktree)`, `exp/dit-looped`, `exp/dit-untied`, `exp/eval-sweep`, `exp/eval-sweep (uncommitted worktree)`, `exp/loop-convergence`, `origin/exp/adaptive-loops`, `origin/exp/dit-looped`, `origin/exp/dit-untied`, `origin/exp/eval-sweep`.

- 2026-11-08 Note:
    - Want to modify Advikar's baseline-dit to loop as well (an additional inner loop using shared-weight layers for refinement, not just denoising steps), referencing Looped Diffusion Transformer paper https://arxiv.org/pdf/2609.40305, which uses 1. deep supervision so intermediate states become useful predictions themselves, and 2. self modulating attention to fix redundant attention updates when looping.
    - Will first implement looping on 2/6 blocks (2 pre, 2 looped, 2 post) for ablation test.

Sources: `exp/deepsup-resume`, `exp/deepsup-resume (uncommitted worktree)`, `exp/dit-looped`, `exp/dit-untied`, `origin/exp/adaptive-loops`, `origin/exp/dit-looped`, `origin/exp/dit-untied`.

- Todo:
    - See at what point the l4 model stops getting better - the rollout success still increased a little.
    - Need: less num params same training, we get comparable performance. Or, with same num params same training we get better performance.

Sources: `exp/dit-looped`, `origin/exp/dit-looped`.

- todo: adaptive allocation of compute. We have action -> denoising step -> loop
    - Need to find critical actions, and then for those find the most important denoising steps.

Sources: `exp/hard-exit-loops`, `exp/hard-exit-loops (uncommitted worktree)`, `main`, `origin/exp/vla-baselines`, `origin/main`.

OVERALL: seems like it would be best both cost-wise and baseline-wise to compare against the Octo-small model

## Source snapshot

Remote-tracking refs reflect the local Git snapshot; no fetch was performed. Uncommitted worktree entries are included explicitly.

| Source | Commit |
| --- | --- |
| `exp/deepsup-resume` | `1be050f` |
| `exp/dit-baseline` | `5ec65d3` |
| `exp/dit-looped` | `90c16a7` |
| `exp/dit-untied` | `1be050f` |
| `exp/eval-sweep` | `1a8ecfc` |
| `exp/hard-exit-loops` | `95ba09c` |
| `exp/loop-convergence` | `47e9e7c` |
| `main` | `95ba09c` |
| `origin/exp/adaptive-loops` | `ce0df0b` |
| `origin/exp/dit-baseline` | `5ec65d3` |
| `origin/exp/dit-looped` | `90c16a7` |
| `origin/exp/dit-untied` | `1be050f` |
| `origin/exp/eval-sweep` | `92baf1f` |
| `origin/exp/vla-baselines` | `c344c64` |
| `origin/main` | `48da379` |
| `exp/deepsup-resume (uncommitted worktree)` | `1be050f` |
| `exp/eval-sweep (uncommitted worktree)` | `1a8ecfc` |
| `exp/hard-exit-loops (uncommitted worktree)` | `95ba09c` |
