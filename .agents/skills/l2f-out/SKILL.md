---
name: l2f-out
description: >-
  Put all l2f generated artifacts under l2f/out/ (builds, checkpoints, study
  runs). Apply when adding or editing training scripts, cmake build paths,
  ablation/compare outputs, checkpoint locations, or docs that name those paths.
---

# `l2f/out/` — generated artifacts only

`l2f/learning_to_fly/` is **source**. Do not create `build_*`, `compare_*`,
`ablation_*`, or `checkpoints/` next to that source. The whole `l2f/out/` tree
is **tracked** (builds, checkpoints, and runs).

## Layout

```
l2f/out/                     # tracked (see out/README.md)
  builds/py/<name>/          # cmake -B for l2f_sim (e.g. E_nb200)
  builds/mission/<name>/     # cmake -B for C++ training_headless
  checkpoints/multirotor_td3/  # .h5 checkpoints
  runs/                      # ablation_*, compare_*
```

Shared Python paths: [`l2f/paths.py`](../../../l2f/paths.py).

## Commands (from repo root)

```bash
cmake -S l2f/learning_to_fly -B l2f/out/builds/py/E_nb200 -DCMAKE_BUILD_TYPE=Release \
  -DL2F_BUILD_PYTHON=ON …   # same -D flags as before
cmake --build l2f/out/builds/py/E_nb200 -j --target l2f_sim evaluate_robustness h5_to_header
B=l2f/out/builds/py/E_nb200/src
python3 l2f/py/train.py --build $B …
python3 l2f/sim/ablation.py --study … --build $B …   # default out: l2f/out/runs/ablation_*
```

C++ training (`l2f/sim/train_mission.sh`) writes mission builds and checkpoints under
`l2f/out/` automatically.

## Rules for agents

- New scripts that need a build or checkpoint path: import `l2f.paths` (via
  `sys.path` + `import paths`) or use the strings above.
- Update Usage strings and docs when you change a default path.
- Keep artifacts under `l2f/out/`; commit them with the rest of the tree when
  the user asks — do not reintroduce a blanket gitignore on `out/`.
