"""Run the existing multi-seed ablation pipeline with PPO."""
import argparse
from datetime import datetime
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'l2f' / 'sim'))

import ablation  # noqa: E402


def main():
    defaults = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    defaults.add_argument('--study', type=Path, default=HERE / 'aggregators.txt')
    defaults.add_argument('--out', type=Path)
    defaults.add_argument('--steps', type=int, default=2_000_000)
    args, other = defaults.parse_known_args()
    out = args.out or HERE / 'out' / 'runs' / f'{args.study.stem}_{datetime.now():%Y%m%d_%H%M%S}'

    call, finished, run_folder = ablation.call, ablation.finished, ablation.run_folder
    failures = []

    def call_ppo(cmd, destination):
        status = call(cmd, destination)
        if status:
            failures.append(destination)
        return status

    def finished_ppo(path, marker):
        if marker == 'checkpoint':
            marker = '| INFO | checkpoint   '
        return finished(path, marker)

    def completed_run(train_output):
        if finished(train_output, '| INFO | Training took:'):
            return run_folder(train_output)
        return None

    ablation.TRAIN = HERE / 'train_ppo.py'
    ablation.CHECKPOINTS = HERE / 'out' / 'checkpoints'
    ablation.call = call_ppo
    ablation.finished = finished_ppo
    ablation.run_folder = completed_run
    sys.argv[1:] = ['--study', str(args.study), '--out', str(out), '--steps', str(args.steps), *other]
    ablation.main()
    if failures:
        ablation.log.error('%d PPO jobs failed. Logs are in %s', len(failures), out)
        raise SystemExit(1)


if __name__ == '__main__':
    main()
