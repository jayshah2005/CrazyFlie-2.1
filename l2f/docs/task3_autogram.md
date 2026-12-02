# Task 3, from the first click

Two windows. No third window.

| Window | What it is | What you put there |
| --- | --- | --- |
| Ubuntu | Start menu, type `Ubuntu`, open that app | Every command in this file |
| Cursor | This editor, already open on `CrazyFlie-2.1-task3-autogram` | Edits in `l2f/py/train.py` and `l2f/py/moo.py` only |

Do not paste the Ubuntu commands into Cursor's terminal. Do not open three terminals.

The first time Ubuntu starts, it asks you to invent a Linux username and password. Remember that password. `sudo` asks for it.

## 1. Ubuntu — install the compilers, once

Paste this into Ubuntu. Wait until the prompt comes back.

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-dev python3-pip git cmake build-essential libhdf5-dev libopenblas-dev libboost-all-dev protobuf-compiler libprotobuf-dev
```

## 2. Ubuntu — go to the task 3 folder

Paste:

```bash
cd "/mnt/c/Users/01yin/Brock 26-27/Drone/CrazyFlie-2.1-task3-autogram"
python3 -m venv .venv
source .venv/bin/activate
pip install torch numpy pybind11 h5py scipy quadprog cvxpy clarabel
```

The line must start with `(.venv)`. If you close Ubuntu and open it again later, paste only these two lines before any other command:

```bash
cd "/mnt/c/Users/01yin/Brock 26-27/Drone/CrazyFlie-2.1-task3-autogram"
source .venv/bin/activate
```

## 3. Ubuntu — install TorchJD, once

Paste:

```bash
cd "/mnt/c/Users/01yin/Brock 26-27/Drone"
git clone -b feat/pga-aggregators https://github.com/rkhosrowshahi/torchjd
source "/mnt/c/Users/01yin/Brock 26-27/Drone/CrazyFlie-2.1-task3-autogram/.venv/bin/activate"
pip install -e "/mnt/c/Users/01yin/Brock 26-27/Drone/torchjd[quadprog_projector]"
```

Then paste:

```bash
python -c "import inspect; from torchjd.autogram import Engine; print(inspect.getfile(Engine)); print(inspect.getdoc(Engine))"
python -c "import torchjd.aggregation as a; print([n for n in dir(a) if n.endswith('Weighting')])"
```

In Cursor, open this file and leave it open:

`C:\Users\01yin\Brock 26-27\Drone\torchjd\src\torchjd\autogram\_engine.py`

## 4. Ubuntu — simulator library

Already done. `l2f/learning_to_fly/external/rl_tools` is commit `3a612e295` (the copy this project builds against), with `cli11`, `highfive`, `json`, and `tensorboard` checked out. Do not clone GitHub `main` over it.

## 5. Ubuntu — build the simulator, once

Already done. The last line printed `simulator ok 25`. The build sits in the Linux home directory, and `l2f/out/builds/py/E_nb200_wsl` points at it. Do not rebuild when you edit the Python files.

The command, if you ever have to repeat it:

```bash
cd "/mnt/c/Users/01yin/Brock 26-27/Drone/CrazyFlie-2.1-task3-autogram"
source .venv/bin/activate
source l2f/sim/platform.sh
R="-DL2F_BRUSHLESS -DL2F_REAL_NOISE -DL2F_ANG_ACC_WEIGHT=2e-4 -DL2F_LANDING_SPEED_WEIGHT=5 -DL2F_POS_INTEGRAL -DL2F_MISSION -DL2F_STEP_LIMIT=2000001 -DL2F_REPLAY_CAP=700000 -DL2F_RPM_OBS -DL2F_HISTORY=0 -DL2F_CRASH_PENALTY=200 -DL2F_SURVIVAL_BONUS=0 -DL2F_ACTION_RATE_WEIGHT=1"
cmake -S l2f/learning_to_fly -B l2f/out/builds/py/E_nb200_wsl -DCMAKE_BUILD_TYPE=Release "${CMAKE_PLATFORM[@]}" -DL2F_BUILD_PYTHON=ON -DPython_EXECUTABLE="$(which python3)" -DCMAKE_CXX_FLAGS="$R"
cmake --build l2f/out/builds/py/E_nb200_wsl -j --target l2f_sim evaluate_robustness h5_to_header
python -c "import sys; sys.path.insert(0, 'l2f/out/builds/py/E_nb200_wsl/src'); import l2f_sim; print('simulator ok', l2f_sim.info()['obs_dim'])"
```

Stop if that last line does not print `simulator ok`. Do not rebuild this again when you edit the Python files.

## 6. Ubuntu — set the recipe, once per Ubuntu window

Paste. Leave this window open. Later commands use `$B`.

```bash
cd "/mnt/c/Users/01yin/Brock 26-27/Drone/CrazyFlie-2.1-task3-autogram"
source .venv/bin/activate
B=l2f/out/builds/py/E_nb200_wsl/src
ENV="--env L2F_OMEGA_CRASH=34.9 --env L2F_GYRO_CLIP=34.9 --env L2F_DELAY_MAX_MS=20 --env L2F_DR_MOTOR_TAU=0.25 --env L2F_MOTOR_GAIN_ALL=0.1 --env L2F_MOTOR_IDLE_RPM=2500 --env L2F_DRAG_MAX=0.03 --env L2F_MOTOR_TAU_MIN=0.045 --env L2F_MOTOR_TAU_MAX=0.09 --env L2F_GAIN_WALK=0.03 --env L2F_CRASH_PENALTY_OVERRIDE=400 --env L2F_POS_CAP=0.2 --env L2F_P_WAYPOINT=0.2 --env L2F_WAYPOINT_MAX=0.5 --env L2F_WAYPOINT_S_MIN=0 --env L2F_WAYPOINT_S_MAX=0.5 --env L2F_W_TIME=0.5 --env L2F_P_CIRCLE=0.1 --env L2F_P_LINE=0.05 --env L2F_P_SPLINE=0.15"
```

## 7. Cursor — edit the two Python files

No Ubuntu command in this step.

Open `l2f/py/train.py`.

- At the `--agg` argument, add `--autogram` and `--per-sample`. Both are `store_true`. Both default off.
- In `make_agent`, pass `autogram=args.autogram` and `per_sample=args.per_sample` into `MooTD3(...)`.
- In `run_tag`, append `_ag` when autogram is on and `_ps` when per-sample is on.

Open `l2f/py/moo.py`.

- Next to `make_aggregator`, add `make_weighting` using the `Weighting` names printed in step 3.
- On `MooTD3.__init__`, add `autogram=False, per_sample=False`. When autogram is on, create one `Engine` for the actor.
- In `train_actor`, when autogram is on, call that engine instead of `backward` and `jac_to_grad`.
- In `train_critic`, do the same only when `--critic-agg` is set. One engine per twin, on `critic.layers[:-1]`.
- In `gradient_stats`, when there is no Jacobian, log `sqrt(G_kk)`, `G_kl / sqrt(G_kk * G_ll)`, and `sqrt(w^T G w)`.

Save both files in Cursor.

## 8. Ubuntu — test

Same Ubuntu window as step 6. Paste:

```bash
python l2f/py/test_moo.py --build "$B"
python l2f/py/train.py --build "$B" --variant E --seed 70 --steps 40000 $ENV --moo parts --parts 4 --total 1 --split-critic --critic-hidden 16 --agg sum
python l2f/py/train.py --build "$B" --variant E --seed 70 --steps 40000 $ENV --moo parts --parts 4 --total 1 --split-critic --critic-hidden 16 --agg sum
python -c "from pathlib import Path; files=sorted(Path('logs').glob('train_moo_*.csv'), key=lambda p: p.stat().st_mtime)[-2:]; rows=[p.read_text().splitlines()[2:] for p in files]; print(files[0].name); print(files[1].name); print('match' if rows[0]==rows[1] else 'DIFFER')"
```

The last line must print `match`. That is the flag-off check. Then add the autogram comparisons to `l2f/py/test_moo.py` in Cursor, save, and paste only this again:

```bash
python l2f/py/test_moo.py --build "$B"
```

## 9. Ubuntu — timing

Same window. This is the 16-wide actor with the new flag:

```bash
python l2f/py/train.py --build "$B" --variant E --seed 70 --steps 40000 $ENV --moo parts --parts 4 --total 1 --split-critic --critic-hidden 16 --agg sum --autogram
```

Run that pattern for `sum`, `upgrad`, and `svd_pga`, with `--autogram` and without it, with `--critic-hidden 16` and without it.

Critic timing uses a shared critic. Paste, then swap `svd_pga` for `sum` and for `upgrad`:

```bash
python l2f/py/train.py --build "$B" --variant E --seed 70 --steps 40000 $ENV --moo parts --parts 4 --total 1 --critic-hidden 16 --agg sum --critic-agg svd_pga --autogram
```

A full-length timing run is the same line with `--steps 2000001`. Do the short runs first.

## 10. Ubuntu — per-state pilot

Same window. Start this only after step 8 passes. Each full run is the long training.

```bash
python l2f/py/train.py --build "$B" --variant E --seed 70 --steps 2000001 $ENV --moo parts --parts 4 --total 1 --split-critic --critic-hidden 16 --agg sum --autogram
python l2f/py/train.py --build "$B" --variant E --seed 70 --steps 2000001 $ENV --moo parts --parts 4 --total 1 --split-critic --critic-hidden 16 --agg sum --autogram --per-sample
python l2f/py/train.py --build "$B" --variant E --seed 70 --steps 2000001 $ENV --moo parts --parts 4 --total 1 --split-critic --critic-hidden 16 --agg svd_pga --autogram
python l2f/py/train.py --build "$B" --variant E --seed 70 --steps 2000001 $ENV --moo parts --parts 4 --total 1 --split-critic --critic-hidden 16 --agg svd_pga --autogram --per-sample
python l2f/py/train.py --build "$B" --variant E --seed 71 --steps 2000001 $ENV --moo parts --parts 4 --total 1 --split-critic --agg sum --autogram
python l2f/py/train.py --build "$B" --variant E --seed 71 --steps 2000001 $ENV --moo parts --parts 4 --total 1 --split-critic --agg sum --autogram --per-sample
python l2f/py/train.py --build "$B" --variant E --seed 71 --steps 2000001 $ENV --moo parts --parts 4 --total 1 --split-critic --agg svd_pga --autogram
python l2f/py/train.py --build "$B" --variant E --seed 71 --steps 2000001 $ENV --moo parts --parts 4 --total 1 --split-critic --agg svd_pga --autogram --per-sample
```

Compare each `--per-sample` run with the line directly above it. Same seed, same width, same aggregator.
