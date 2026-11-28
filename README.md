# Comparing Dynamics

This repository contains experiments for comparing neural-network learning dynamics.

## Layout

```text
comparing_dynamics/
├── config.py              # serializable run configuration
├── models.py              # model architectures
├── optimizer.py           # optimizer construction
├── train_utils.py         # shared task and training helpers
├── tasks/                 # datasets and task-specific loss/evaluation code
└── experiments/
	├── base.py            # multi-trajectory experiment interfaces
	└── ...                # individual studies
scripts/
├── run_experiment.py      # command-line entry point
└── legacy_train.py        # original training script, retained for migration
notebooks/
└── inherent_structures.ipynb # primary Colab/notebook workflow
```

The package layout means experiment modules can import shared code without depending on the current working directory:

```python
from comparing_dynamics.models import get_model
from comparing_dynamics.tasks.mnist import MNISTTask
from comparing_dynamics.experiments.base import Experiment, MetricsConfig
```

Install the repository in editable mode from its root:

```text
pip install -e .
```

The recommended way to run the inherent-structure study is the notebook [notebooks/inherent_structures.ipynb](notebooks/inherent_structures.ipynb). It runs the temperature sweep, creates the W&B runs, saves the named checkpoints, and plots the summary directly from Python cells.

The command-line wrapper is optional and can be run as a module:

```text
python -m scripts.run_experiment --config path/to/config.json
```

## Experiment and trajectory logging

`comparing_dynamics.experiments.base` provides `Experiment`, `TrajectoryResult`, and `MetricsConfig`. Use `MetricsConfig(save_every_step=False)` for final metrics only. Use `metric_names` to retain only selected per-step metrics while still returning final metrics from each trajectory.

Each experiment should own its study-specific parameter sweep and call shared model, task, optimizer, and training APIs. Keep generated data, checkpoints, and plots outside the source package, for example under `runs/<experiment-name>/<trajectory-id>/`.

## Inherent-structure experiment

The inherent-structure experiment in `comparing_dynamics.experiments.inherent_structures` runs one trajectory in two phases:

1. Start from a freshly initialized network and run full-batch Langevin dynamics at temperature `T`.
2. Snapshot the equilibrated parameters, remove the noise, and run full-batch SGD until the configured quench budget or gradient tolerance is reached.

The result contains the final loss, final gradient norm, the cosine overlap `overlap_q` between the equilibrated state and the inherent structure, and parameter snapshots for all three states. The command-line wrapper is:

```text
python -m scripts.inherent_structures_train --config Config_run.json --temperature 0.1 --equilibration-steps 1000 --quench-steps 5000 --langevin-lr 0.001 --quench-lr 0.01 --run-name temperature-0.1 --save-dir runs/inherent-structures
```

The run name defaults to the active W&B run name when `wandb.init()` is active. Each run saves `Equilibrated_<run-name>.pt`, `Inherent_<run-name>.pt`, and `Result_<run-name>.pt`. The first two files contain both flattened parameters and a reloadable model state dictionary.

For a temperature sweep, call `run_inherent_structure` once per temperature and assign a distinct seed or trajectory identifier in the surrounding experiment module. The full-batch data is deliberate here: the quench is meant to define an inherent structure for the same loss landscape sampled during equilibration. Both phases use `comparing_dynamics.optimizer.get_opt`; the Langevin phase currently permits `sgd` only because its isotropic noise covariance is derived for SGD. The quench phase can use any optimizer supported by the catalog.

## Continue existing UniReps quenches

`unireps.extended_quench` continues the **saved final weights** of your existing
40k quenches. It uses the same full-data loss (including the task's L2 penalty),
plain GD, and Armijo backtracking. The original quench files are never overwritten.
This is the protocol "40k fixed-step GD, followed by adaptive-step relaxation";
it is not a rerun with backtracking from the parent.

Use your existing selected `runs` table, with `run_id`, `parent_path`, and
`quench_path`. `parent_path` should come from the existing extended-parent resolver.
`quench_path` must point to that parent's original completed quench. You can fill
this column yourself, or use `discover_runs(..., verify_quenches=True)` for tagged
quench files. Missing/ambiguous paths and mismatching parents are errors, not
reasons to silently reuse an older parent or run a fresh quench.

```python
from unireps.extended_quench import extend_quenches, load_extended_quench

extended = extend_quenches(
    runs, checkpoint_dir=CHECKPOINT_DIR, quench_dir=QUENCH_DIR,
)
display(extended[['run_id', 'status', 'steps', 'final_grad_norm', 'quench_path']])
```

For one known file, use `extend_quench(row, checkpoint_dir=CHECKPOINT_DIR,
quench_dir=QUENCH_DIR, source_path=YOUR_40K_PATH)`. It returns `(result, path, status)`.
The batch function runs one model at a time. It fails fast by default; explicit
`continue_on_error=True` records each error and proceeds to the next row. Do not
launch concurrent batches writing the same output directory/index.

**Stopping defaults** (customize with `options=QuenchOptions(...)`):

- Original learning rate is the maximum step size; trial steps are halved until
  `L(w - lr*g) <= L(w) - 1e-4*lr*||g||^2`. No momentum or preconditioner is added.
  After a successful reduction the next trial may double, up to the original rate.
- At each completed checking window, require both `||g|| <= 1e-3` and
  `||w_end-w_start|| / max(1, ||w_start||) <= 1e-3`. Two consecutive windows must
  pass, with at least 40k total steps. Windows start when continuation begins;
  a 40k source therefore cannot stop before two new windows have completed.
- A window lasts `sum(accepted_lr) >= 5000 * original_lr`, so shrinking the step
  cannot manufacture a small-displacement pass by shortening the physical time.
  This is local operational stationarity, not a guarantee of a minimum or CKA
  convergence. Unregularized cross-entropy need not have a finite-weight minimum.
- Stop at **160k total steps** if not converged. Explicit statuses are `converged`,
  `max_steps`, `line_search_failed`, and `non_finite`. ReLU kinks and finite-precision
  loss evaluations can cause line-search failure; failure is never called convergence.
  These numerical tolerances are practical defaults, not universal physical constants.

**Files saved** under `QUENCH_DIR/extended/<run_id>_<identity_hash>/`:

| File | Contents |
| --- | --- |
| `diagnostics.csv` | Scalars every 1k steps and at checking-window boundaries/final state |
| `recovery.pt` | One overwritten restart file every 1k steps, plus milestone/final states |
| `step_80000.pt`, `step_160000.pt` | Weights/metrics only, if those steps are reached |
| `result.pt` | Final weights, stop status, provenance, scalar history in `states`, and sparse representations |

The original 40k checkpoint supplies the 40k weights. Final files retain the usual
`model_state_dict`, `parameters`, `parent_parameters`, `states`, `steps`,
`final_loss`, and `final_grad_norm` keys. `quench_lr` is the **reference/maximum**
rate, not a claim that the extension used a constant rate; see `quench_lr_mode`,
`final_lr`, and `diagnostics.csv`.

Representations (activations and logits) are retained only for the parent, original
endpoint, 80k/160k if reached, and final state. They are recomputed on the same
fixed 512-example subset (seed 20260930) so legacy full-data and subset activations
are never mixed. Sparse states also store parent-child layerwise CKA. Original
intermediate scalar metrics are retained; their possibly incompatible activations
are not copied. No per-step activation or model-weight list grows in memory.

Re-running the **same call** resumes `recovery.pt`, including its drift-window
anchor, accumulated time and pass counter, or reuses `result.pt`. Keep the original
40k path as the input; do not replace it with the recovery/final output. Parent
weights, source endpoint, objective, tolerances and evaluation settings determine
the output identity. If a parent was extended after its original quench, it must be
quenched again from that newer parent; continuing the old child would be invalid.

The batch writes `QUENCH_DIR/extended/extended_quench_files.csv` with exact output
paths and statuses. To load these endpoints explicitly (no fallback to old files):

```python
q = load_extended_quench(runs.iloc[0], quench_dir=QUENCH_DIR)
final_metrics = q['states'][q['steps']]  # endpoint is no longer hard-coded to 40000
```

The loader checks the selected parent and stopping settings. It rejects capped or
failed runs by default. Use `require_converged=False` only to inspect those results;
they remain labeled with their actual status. This does not alter the behavior of
existing plotting notebooks or the old fixed-40k finder.

Run the small CPU tests without downloading MNIST/Fashion-MNIST:
`python -m pytest -q tests/test_extended_quench.py`.


