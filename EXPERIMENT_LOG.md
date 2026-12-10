# Experiment log

<!-- HUMANS ONLY; agents must not edit this file. The launcher refuses any run whose `name` isn't in this file.

## <Experiment title> (branch `exp/<name>`)
<Two sentences: the question, and the hypothesis being tested.>
- YYYY-MM-DD HH:MM EST `<run-name>`: what this ablation tests. Changes: ... Expected: ... Result: ...

Failed arms: branch, code changes, why it failed. -->

- 2026-10-21, 19:21 EST `e2e-smoke`: hello world, does this work lol
    - Changes: set up infra
    - Expected: this shit works
    - Results: yay

## vla-baselines
- 2026-11-03, 15:01 EST `baseline`: baseline standard policy from a pretrained VLA-style model as well as training infrastructure to define a baseline
    - Changes: add new Torch implementations of accepted architectures (Octo 27/93M + RT-1-X 35M) that are generalist robot policies with transformer backbones as well as training loop based on the dit-baseline similar training loop; train on the same LIBERO-Spatial initial task set with IDENTICAL training settings to attempt to reproduce, within noise, the performance of these policies on tasks as reported by their original papers
    - Expected: slightly different results but within noise of the original papers' performances; baselines should also operate within noise of the diffusion policy-style baselines that we established in WandB and on the other branch (roughly 73% performance at 50k steps final eval)
    - Results: 
- 2026-11-04, 17:20 EST `octo-smoke`: Octo-small random weights port baseline; prepare the model and the training loop / setup given from the OpenVLA paper
    - Changes: set up Octo on PyTorch
    - Expected: roughly on policy with the Octo paper
    - Results: fair play
- 2026-11-04, 17:44 EST `octo-small-50k-b64`: Octo-small training baseline
    - Changes: N/A
    - Expected: as above
    - Results: 76.6% test success on LIBERO-Spatial benchmark; note Octo has pretraining on OXE robotics dataset for its transformer backbone
- 2026-11-04, 17:44 EST `rt1x-smoke`: RT-1-X smoke
    - Changes: ported RT-1-X JAX model to Torch and parity tested at both fp64 and fp32; NOTE: ood inputs will cause spikes that, because of noise, can generate high error values
    - Expected: trainable model and reasonable model behaviour
    - Results: yes
- 2026-11-05, 00:43 EST `rt1x-1f-50k-b64`: RT1X training baseline
    - Changes: RT-1-X set up, baseline run
    - Expected: as above
    - Results: <32% test success on LIBERO-Spatial benchmark; does NOT use the USE encoder and pretraining, only has ImageNet encoding 

OVERALL: seems like it would be best both cost-wise and baseline-wise to compare against the Octo-small model


- 2026-12-2, 22:28 EST `noise_error-compute-tradeoff-lambda0`: Goal is to save compute. So first we save compute by looping more on denoising steps that need more of it. Number of denoising steps stays same. Loop 4 exits always.

    - Changes: Train a prediction head "gate" attached to a frozen model checkpoint (here using `l4-deepsup-xsa-checkpoints` 34,960 steps checkpoint). The gate is trained by actually doing all depths of looping computation, and then finding the number of loops r^* that minimizes (error in predicted noise) + lambda*(loops used), where lambda is a hyperparameter. Want gate to continue before r^* and end at r^* . Supervise by labelling the output before r^* as 0, and output at r^* as 1. Ignore the outputs after r^* . At inference time gate will stop the model when it outputs >=0.5. 
    - Hyperparams: Lambda = 0 in this experiment.
    - Expected: we will have stopping at loops before 4.
    - Results: achieved 89.2% LIBERO Spatial success using 2.98 refinement loops on average. Loop 1: 34.1% of denoising calls. Loop 4: 65.9%. Loops 2 and 3 zero exits.

-2026-12-3, 17:21 EST `noise_error-compute-tradeoff-lambda0-diagnostic`: Above, but with more logging to investigate why only loop 1 and 4 were used. (What were the actual labels of the true optimal loop number)

-2026-12-3, 17:25 EST `noise_error-compute-tradeoff-lambda0.001-diagnostic`: Change lambda NOTE: accidentally ran with lambda=0...

-2026-12-3, 17:26 EST `noise_error-compute-tradeoff-lambda0.01-diagnostic`: Change lambda NOTE: accidentally ran with lambda=0...

-2026-12-3, 23:04 EST `noise-error-lambda-cost-v2`: For real with right lambdas.

- 2026-12-06, 22:43 EST `loop-schedule`: take an already trained model and do a new looping schedule. 
    - Changes: In the first 90 denoising steps do 1 loop. In the last 90 denoising steps do the full 4 loops. 
    - Expected: Similar performance to the schedule that does 4 loops for all 100 denoising step, but with less compute
    - Results: The schedule didnt seem that useful on libero-spatial (possibly too saturated), but running 1 loop on a model trained on 4 loops vs running 1 loop on a model trained on 4 loops seems to give 2-3 percentage point improvements with not much inference time cost.