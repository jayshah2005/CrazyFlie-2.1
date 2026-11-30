# `l2f/out/` — training artifacts

`l2f/learning_to_fly/` is source. Everything cmake or training writes goes here.
This tree is tracked in git (organization, not exclusion).

| Path | What |
| --- | --- |
| `builds/py/<name>/` | Python `l2f_sim` cmake builds |
| `builds/mission/<name>/` | C++ `training_headless` cmake builds |
| `checkpoints/multirotor_td3/` | Training checkpoints (`.h5`) |
| `runs/` | `ablation_*`, `compare_*` study outputs |

Shared paths: [`../paths.py`](../paths.py). Agent notes: [`.agents/skills/l2f-out/SKILL.md`](../../.agents/skills/l2f-out/SKILL.md).
