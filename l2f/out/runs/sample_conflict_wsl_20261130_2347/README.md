# Task 2 study archive

All four prescribed runs are complete: split-critic widths 64 and 16, seeds 70 and 71,
`--moo parts --parts 4 --total 1 --agg sum --split-critic`, and the unchanged common recipe
from `ablation_agg16.txt`. The narrow arm adds `--critic-hidden 16`. Actor width remains 64.
Each run contains snapshots of 4,096 replay draws at 600k, 1.2M, and 2M steps.

## Reports and statistics

- [Seed-70 summary](summary_seed70.md)
- [Seed-71 summary](summary_seed71.md)
- [Detailed analysis of all four runs](analysis_all_seeds.md)
- [Canonical statistics and review guide](../../../docs/results/task2/README.md)
- [Completion, runtimes, and checkpoint locations](completion.json)
- [Numerical reconstruction checks](analysis_validation.json)
- [Handoff regression checks](handoff_validation.json)

`width64_s70/`, `width16_s70/`, `width64_s71/`, and `width16_s71/` each contain:

- `run.json`: exact training arguments and analysis settings.
- `snapshot_<step>.json`: pair/situation summaries, sampling counts, risk thresholds, and artifact names.
- `samples_<step>.npz`: replay indices, task IDs, observations, twin action gradients, objective
  factors, and per-objective actor gradients for sixteen sampled batches of 256 entries.
- `sample_conflict_batches_*.csv`: original update-sized batch comparisons used by the offline analysis.

The per-snapshot summary CSVs and individual histogram PNGs remain local and are excluded
from the PR. Snapshot JSONs retain the original summary values and original artifact names;
some named artifacts therefore exist only in the local run folder. The combined CSVs and the
combined histogram figure retain the final report's statistics and visualization.

The sibling `width*_s*.log` files preserve each training's console output. The successful short
integration check at 30,040 steps is not an additional study seed. Its `smoke64/` outputs and
checkpoint remain local and are excluded from the PR. Each full run originally saved 21 actor
checkpoints; only the three matching the analysis snapshots are selected for the PR. The other
72 full-run checkpoints also remain local.
The memory-monitor CSVs and supervisor status JSONs also remain local and are excluded from
the PR. Their observed resource extrema and completion outcomes are retained in `completion.json`.

`environment.json` and `environment_seed71.json` record the Python environment, build, thread
limits, and run setup. The latter also records source hashes. Absolute paths in historical
metadata describe the original WSL machine. They do not need to exist on another checkout.

## Reproduce the offline analysis

From the repository root, in an environment with the recorded NumPy, PyTorch, h5py, matplotlib,
and TorchJD fork dependencies:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python l2f/out/runs/sample_conflict_wsl_20261130_2347/task2_analyze.py
```

This reads the saved NPZs and matching actor H5 files. It does not start training. It regenerates
combined CSVs, numerical reconstruction checks, and the two comparison figures. New CSV filenames
include a fresh timestamp; the committed tables remain the original report's source data.
Run from the repository root so the script can resolve the archived checkpoint names relative
to `l2f/out/checkpoints/multirotor_td3/`. The four main checkpoint directories are listed in
`completion.json` and retain their original names.

The reconstruction uses the three-layer actor's analytic per-state parameter-gradient Gramian,
including biases and the custom FAST_TANH derivative. Every snapshot is checked against saved
batch gradients and explicit autograd on selected entries. The detailed report defines the
formulas, units, trust filters, and interpretation limits.

## Reproduce training

Follow [the setup and build instructions](../../../../documentation/14-howto.md) and use
the [Task 2 recipe](../../../sim/ablation_sample_conflict.txt). The original Linux/CPython-3.12
build used `l2f/out/builds/py/E_nb200_wsl/src`, without `L2F_SENSOR_SIM`. Generated build files
are kept local and excluded from the PR. Both environment JSON files record the build type,
compile flags, and OpenBLAS setting. On another checkout or Python version, configure a fresh
build directory with those settings and pass its `src` directory.

For example, from the repository root, with a compatible build:

```bash
python l2f/sim/sample_conflict.py \
  --study l2f/sim/ablation_sample_conflict.txt \
  --arm moo4sum_split64_spl \
  --out l2f/out/runs/sample_conflict_reproduce_64_s70 \
  -- --seed 70 --build l2f/out/builds/py/E_nb200_wsl/src
```

Repeat with the 16-wide arm and seeds 70/71 to reproduce the design. Use a distinct output
folder for each run. The wrapper rejects an existing run manifest instead of overwriting it.
The archived runs already satisfy the prescribed design; no additional training is needed
to review these results.
