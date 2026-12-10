# Experiment log

<!-- HUMANS ONLY; agents must not edit this file. The launcher refuses any run whose `name` isn't in this file.

## <Experiment title> (branch `exp/<name>`)
<Two sentences: the question, and the hypothesis being tested.>
- YYYY-MM-DD HH:MM EST `<run-name>`: what this ablation tests. Changes: ... Expected: ... Result: ...

Failed arms: branch, code changes, why it failed. -->

- 2026-10-21, 19:21 EST `e2e-smoke`: hello world, does this work lol
    - Changes: set up infra
    - Expected: this shit works
    - Results: 
- 2026-11-03: `dit-pilot`
    - Changes: running a test first one
    - Expected: i expect it to be ok
    - Results: its ass
    - running da pilot fr
    - Results: yay
- 2026-11-03, 15:01 EST `baseline`: baseline standard policy from a pretrained model as well as training infrastructure to define a baseline
    - Changes: add new diffusion policy as a subclass + training loop to train; set up task split 
    - Expected: 
    - Results: 
- 2026-11-03, 8:49pm `baseline-dit`: longer dit
    - Changes: increase training length 
    - Expected: 50% success on libero
    - Results: test score 87%

- 2026-11-08 Note:
    - Want to modify Advikar's baseline-dit to loop as well (an additional inner loop using shared-weight layers for refinement, not just denoising steps), referencing Looped Diffusion Transformer paper https://arxiv.org/pdf/2609.40305, which uses 1. deep supervision so intermediate states become useful predictions themselves, and 2. self modulating attention to fix redundant attention updates when looping.
    - Will first implement looping on 2/6 blocks (2 pre, 2 looped, 2 post) for ablation test.

- 2026-11-08, 5:39pm `simple-looped-dit-smoke`: Smoke test for below
    - Changes: See below
    - Expected: Working
    - Results: 
- 2026-11-08, 5:50pm `simple-looped-dit`: Naively change baseline to have middle 2 blocks loop twice
    - Changes: Implement looping on 2/6 blocks (2 pre, 2 looped, 2 post)
    - Expected: Same or slight degradation in performance compared to baseline-dit
    - Results: 79.4% on LIBERO Spatial as expected

- 2026-11-08, 2:55pm `deepsup-looped-dit`: Add deep supervision to `simple-looped-dit`, still 2 loops
    - Changes: Add deep supervision as in Looped DiT paper. Here loss fxn is just the sum L1 + L2.
    - Expected: Improvement on `simple-looped-dit`
    - Results: 84.8% on LIBERO Spatial, ok but not exceeding baseline

- 2026-11-10, 11:57am `deepsup-xsa-looped-dit`: Add XSA to `deepsup-looped-dit`, still 2 loops
    - Changes: Add XSA as in Looped DiT paper. Here loss fxn is just the sum L1 + L2.
    - Expected: Slight improvement on `deepsup-looped-dit`
    - Results: 88% on LIBERO Spatial, ok

- 2026-11-15, 3:35pm `l4-deepsup-xsa-looped-dit`: Above, but loop 4 times
    - Changes: 4 loops instead of 2
    - Expected: Slight improvement on `deepsup-xsa-looped-dit`
    - Results: 89.2% good

- 2026-11-15, 3:40pm `l6-deepsup-xsa-looped-dit`: Above, but loop 6 times
    - Changes: 6 loops instead of 2
    - Expected: Slight improvement on `deepsup-xsa-looped-dit`
    - Results: 86.8% worse

- 2026-11-17, 2:53pm `loop-convergence-latest`: analysis of loops' representations
    - Changes: N/A
    - Expected: convergence done by 4 loops
    - Results: normal convergence
- 2026-11-17, 4:30pm `l6-loop-sweep`: eval on loops
    - Changes: take finished model at 6 loop checkpoint at step 50000 and eval it with different num of loops
    - Expected: evidence of changes between loops on the same model so the learning looper has signal to go off of
    - Results

- 2026-11-20, 1:27am `l4-untied-deepsup-dit`: 12 blocks, "untied" version of `l4-deepsup-xsa-looped-dit`, no xsa.
    - Changes: control for good comparison
    - Expected: similar performance as l4, maybe a bit better
    - Results: 86.6% mean test reward at end

- Todo:
    - See at what point the l4 model stops getting better - the rollout success still increased a little.
    - Need: less num params same training, we get comparable performance. Or, with same num params same training we get better performance. 


- 2026-11-20, 5:22pm `l4-deepsup-xsa-75k`: eval more often to see where test score plateus.
    - Changes: Eval more often
    - Expected: Same as `l4-deepsup-xsa-looped-dit`
    - Results: 

- 2026-11-20, 5:22pm `dit-12-blocks-75k`: vanilla 12 blocks no deepsup. eval often. 
    - Changes: New
    - Expected: Hopefully we see where the test score plateus and can see if we really save parameters with looping
    - Results:

- 2026-12-1, 8:13pm `l4-deepsup-xsa-checkpoints`: need the checkpoints.
    - Changes: save all checkpoints not just the last one 

- todo: adaptive allocation of compute. We have action -> denoising step -> loop
    - Need to find critical actions, and then for those find the most important denoising steps. 

- 2026-12-3, 5:10pm `l2-deepsup-xsa-checkpoints`: need the checkpoints. Also the lambda0 experiment to save compute shows an avg of 2.3 loops used so I need to show it is better.

- 2026-12-7, 3:45pm `libero-long-new-schedule`, `long-smoke`, `long-dit`, `long-l4-deepsup-xsa`, `long-untied-12`: training models on LIBERO long
    - Training 1) Plain 6-block DiT as baseline
    - 2) Looped DiT: 4 loops, deep supervision and exclusive attention
    - 3) Untied/unlooped 12-block DiT


- 2026-12-8 4:23am `long-step-error`, `long-eval-dit`, `long-eval-l4-1loop`, `long-eval-l4-schedule`, `long-eval-l4-4loop`, `long-eval-untied-12`: running evals on LIBERO long 
    - Results: The schedule a bit more useful on libero-10. Running 1 loop on a model trained on 4 loops vs running 1 loop on a model trained on 4 loops again seems to give 2-3 percentage point improvements with not much extra inference time cost. 