# Crazyflie 2.1 Brushless: scripts and a learned flight controller

This repository has two parts:

1. **Python scripts that fly or test a Crazyflie** over the radio with Bitcraze's `cflib`:
   flip and figure-8 demos, pre-flight checks, and system-identification flights.
   They run on the stock firmware.
2. **A learned flight controller** (`l2f/`). A small neural network is trained in simulation
   with reinforcement learning ([Learning to Fly in Seconds](https://arxiv.org/abs/2311.13081)),
   compiled into the drone's firmware, and flies the drone directly by setting the four motor
   speeds, with no PID controller. `rl_trigger.py` starts and supervises those flights.
   Most of the recent work is here; [`l2f/README.md`](l2f/README.md) is the full write-up.

The drone is a **Crazyflie 2.1 Brushless** (`cf21bl`) with a Lighthouse deck (and a Flow deck),
positioned by two Lighthouse base stations.

## Repository map

### Flying the learned controller

| File | What it does |
| --- | --- |
| `rl_trigger.py` | Starts and supervises learned-controller flights: pre-flight checks, Enter to start and Enter to stop (`--hold`: dead-man switch), modes `mission`, `takeoff_and_switch`, `land`, ...; logs every flight. Windows and macOS. |
| `l2f/` | Training code, simulator, firmware build, and results. Start at [`l2f/README.md`](l2f/README.md). |
| `poster/` | Research poster (LaTeX, `main.tex`) and its figures (`make_figures.py` draws `figures/`). |

### Checks and measurement (`checks/`)

| File | What it does |
| --- | --- |
| `checks/lighthouse_check.py` | Is the Lighthouse deck seeing both base stations, with calibration and geometry stored? |
| `checks/motor_check.py` | Spins the motors at idle and flags one that is far below the others. |
| `checks/sensor_check.py` | Decks and estimator, no flying: Lighthouse angles, geometry, other sensors. |
| `checks/rpm_quality.py` | Reads existing logs (no flying) and checks the measured motor RPM: invalid reads, noise, lag. |
| `checks/noise_survey.py` | Sensor survey for the simulator's sensor models: still, raised on supports, PID hovers, pushed along a track, Lighthouse jumps in flight logs. Writes `l2f/sim/noise_measured.json`; the sensor-level values go into `config/sensors.yaml`. |
| `checks/sysid_hover.py` | Stock-PID flight with height steps; logs motor commands next to measured RPM. |
| `checks/sysid_analyze.py` | Fits the motor model (lag, command-to-RPM map, thrust constant) to that log. The simulator uses these numbers. |

### Demos on the stock firmware (`demos/`)

| File | What it does |
| --- | --- |
| `demos/flip.py` | Backflip with Lighthouse positioning. Run `--no-flip` first. |
| `demos/tricks.py` | Show: figure 8, then backflip, then side flip, then land. Handles the Flow deck's bad estimate mid-flip. |
| `demos/two_cf_lighthouse.py` | Two Crazyflies on one Crazyradio with Lighthouse: connect, hover, two linked counter-rotating rings. |

### Tools and shared code

| File | What it does |
| --- | --- |
| `run_log.py` | Shared console and CSV logging. **Every script uses it** (see Conventions). |
| `tools/flash_cold.py` | Flashes a firmware zip with a cold boot, for when cfclient cannot reach the bootloader. Never warm-boot flash this drone. |
| `config/` | Lighthouse geometry per room (`config/current` links to the active one), `landing.yaml`: the mission landing values shared by `rl_trigger.py` and training, and `sensors.yaml`: the simulator's sensor models (measured with `checks/noise_survey.py`). |
| `tools/aideck_gap8_wifi_img_streamer_with_ap.bin` | A built AI-deck GAP8 image streamer (Wi-Fi access-point mode), for camera tests with the AI deck. |

Local-only folders (git-ignored): `logs/` (every flight's CSV), `cache/` (cflib's radio cache),
and clones of Bitcraze repositories (`crazyflie-firmware/`, `crazyflie-lib-python/`,
`aideck-gap8-examples/`, `aideck-esp-firmware/`, `aideck-gap8-bootloader/`).

## How the learned controller fits together

```
checks/sysid_hover.py ──> checks/sysid_analyze.py ──> motor model in the simulator
                                                │
                       l2f/py/train.py (or l2f/sim/train_mission.sh): train in simulation, test checkpoints
                                                │
                       l2f/firmware/build_firmware.sh: compile the chosen network into firmware
                                                │
                       tools/flash_cold.py (or cfclient cold boot): flash the drone
                                                │
                       checks/lighthouse_check.py, checks/motor_check.py: pre-flight checks
                                                │
                       rl_trigger.py --mode mission: fly, log to logs/
```

Training and the firmware build run on Linux or macOS; flying runs on Windows or macOS. The
commands are in [`l2f/README.md`](l2f/README.md), the results of every experiment in
[`l2f/docs/results.md`](l2f/docs/results.md).

## Setup

- Python **3.10+**
- A [Crazyradio](https://www.bitcraze.io/products/crazyradio-2-0/) (or USB) link to the drone
- macOS: `brew install libusb` (needed for Python 3.12+)

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install cflib numpy
python -c "import cflib; print(cflib)"
```

`cflib` is not vendored. If you need to change the library itself, install it from source:
`git clone https://github.com/bitcraze/crazyflie-lib-python.git && pip install -e crazyflie-lib-python`
([install notes](https://www.bitcraze.io/documentation/repository/crazyflie-lib-python/master/installation/install/)).

For training, also fetch the two submodules (once, from the repo root):

```bash
git submodule update --init l2f/learning_to_fly/external/rl_tools l2f/learning_to_fly/controller
```

The nested submodules and the toolchain are listed in [`l2f/README.md`](l2f/README.md#setup).

## Running a script

Run from the repo root (scripts write to `logs/` and `cache/` relative to it):

```bash
python demos/flip.py --no-flip
```

The radio address defaults to `radio://0/80/2M/E7E7E7E7EA` (drone "EA") in every script; set the `CFLIB_URI`
environment variable to fly a different drone. Close cfclient first: only one program can use
the radio.

### The learned controller (`rl_trigger.py`)

The policy runs onboard, so the drone must run the learned-controller firmware (flash it with a
cold boot). `demos/flip.py` and `demos/tricks.py` need the official firmware again afterwards.

- Press **Enter** to start and **Enter** again to stop (`--hold`: fly only while Enter is held).
  A stop lands the drone in mission mode, or cuts the motors in the other modes. **Q** quits (not
  flying), **Ctrl+C** is an emergency stop. Power-cycle the drone between flights. On macOS, give
  the terminal the Input Monitoring permission (`--key-test 20` checks the keys without flying).
- The policy turns to **yaw 0 of the Lighthouse frame**: face the drone along +X before take-off.
- Start with `python rl_trigger.py --mode takeoff_and_switch`, then `--mode mission` (the policy
  flies everything from the floor). `python rl_trigger.py --help` lists every mode and option.

## Lighthouse configuration

| Path | Use |
| --- | --- |
| `config/IH222A/` | IH222A room (`config.yaml`, `samples.yaml`) |
| `config/DroneLab/` | DroneLab |
| `config/current` | Symlink to the active space |

Point tooling at `config/current/config.yaml` (or swap the symlink) so scripts stay room-agnostic.

## Conventions

- **Logging:** every script uses `run_log.py`. `log = run_log.setup(__file__)` tags each console
  line with the script name and time; CSVs go to `logs/{script}_{kind}_{YYYYmmdd_HHMMSS}.csv` via
  `run_log.csv_path` and `run_log.write_csv`. Details:
  [`.agents/skills/run-log/SKILL.md`](.agents/skills/run-log/SKILL.md).
- **Git:** commit messages are `type[/scope]: summary` with types `feat`, `fix`, `refactor` and
  `chore`; see [`.agents/skills/git/SKILL.md`](.agents/skills/git/SKILL.md).
- **Every script starts with a docstring** saying what it does, how to run it and what to watch
  out for. Read it before flying.

## Platform notes

- **Linux**: set the Crazyradio udev rules; see [USB permissions](https://www.bitcraze.io/documentation/repository/crazyflie-lib-python/master/installation/usb_permissions/).
- **Windows**: install the Crazyradio drivers via [Zadig](https://www.bitcraze.io/documentation/repository/crazyradio-firmware/master/building/usbwindows/).

## Further reading

- [cflib user guides](https://www.bitcraze.io/documentation/repository/crazyflie-lib-python/master/)
- [Lighthouse getting started](https://www.bitcraze.io/documentation/tutorials/getting-started-with-lighthouse/)
