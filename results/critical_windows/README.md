# Loop gain by denoising step (LIBERO-Long)

- `cw_fig1_loop_gain.png`, `cw_fig2_units.png`: made by `cw_figs.py step_error.csv .` (numpy + matplotlib).
- `step_error.csv`: output of run `long-step-error` (branch `exp/libero-long-new-schedule`), copied from
  `/results/runs/exp/libero-long-new-schedule/long-step-error/step_error.csv` on the team Volume.
  Checkpoint: `long-l4-deepsup-xsa/step_50000.pt`; 109,288 held-out draws; config and `freeze.txt` are in that run dir.
  The run was launched with uncommitted changes that were committed unchanged as `0c5ca79`.
- Shaded regions (steps 0-11 and 32-63) were chosen by eye from this same data.
