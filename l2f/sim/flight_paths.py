"""Trajectory maps of real flights: target path vs flown path, one panel per flight.

Reads a flight register (l2f/docs/results/flights_<date>/flights.csv: log,policy,...,flight,round,
settings,note) and the rl_trigger.py logs it names, and draws for each flight the pattern phase
('pattern', or 'circle' for the mission circle) seen from above:
  black  the commanded target  (position + err_*, the firmware's target - position)
  red    the flown path (onboard estimate)
  orange the flown path where no Lighthouse station was received (estimate coasting on the IMU)
Patterns that change height (target z range > 10 cm) are drawn from the side (x forward vs z).
Each panel names the pattern, policy, round and the mean 3D tracking error of the phase.

Writes one SVG grid (default: paths.svg next to the register). Rows with round '-' or 'setup'
are left out unless --all.

Usage: python l2f/sim/flight_paths.py l2f/docs/results/flights_2026-12-01/flights.csv [--logs logs]
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import run_log  # noqa: E402

log = run_log.setup(__file__)
PHASES = ('pattern', 'circle')
W, H, COLS = 300, 330, 4


def read_register(path: Path) -> list[dict]:
    """Register rows (comment lines skipped)."""
    with path.open() as f:
        return list(csv.DictReader(line for line in f if not line.startswith('#')))


def read_flight(path: Path) -> list[dict]:
    """Rows of the pattern phase with position, target and Lighthouse reception."""
    out = []
    with path.open() as f:
        for r in csv.DictReader(line for line in f if not line.startswith('#')):
            if r['phase'] not in PHASES or '' in (r['x'], r['err_x'], r['err_z']):
                continue
            p = [float(r[k]) for k in ('x', 'y', 'z')]
            e = [float(r[k]) for k in ('err_x', 'err_y', 'err_z')]
            out.append({'p': p, 't': [a + b for a, b in zip(p, e)], 'err': math.hypot(*e),
                        'lh': r.get('lh_receive', '') not in ('0',)})
    return out


def panel(rows: list[dict], ox: float, oy: float, title: str, sub: str) -> list[str]:
    """SVG elements of one panel at (ox, oy)."""
    tz = [r['t'][2] for r in rows]
    side = max(tz) - min(tz) > 0.10
    ax = (0, 2) if side else (1, 0)   # side: x right, z up; top: y (left +) to the left, x (forward) up
    sgn = (1, 1) if side else (-1, 1)
    pts = [(sgn[0] * r[k][ax[0]], sgn[1] * r[k][ax[1]]) for r in rows for k in ('p', 't')]
    lo_u, hi_u = min(p[0] for p in pts), max(p[0] for p in pts)
    lo_v, hi_v = min(p[1] for p in pts), max(p[1] for p in pts)
    span = max(hi_u - lo_u, hi_v - lo_v, 0.1)
    sc = (W - 40) / span
    cu, cv = (lo_u + hi_u) / 2, (lo_v + hi_v) / 2

    def xy(v):
        u, w = sgn[0] * v[ax[0]], sgn[1] * v[ax[1]]
        return f'{ox + W / 2 + (u - cu) * sc:.1f},{oy + 50 + (H - 60) / 2 - (w - cv) * sc:.1f}'

    el = [f'<rect x="{ox + 2}" y="{oy + 2}" width="{W - 4}" height="{H - 4}" fill="none" stroke="#ddd"/>',
          f'<text x="{ox + 10}" y="{oy + 20}" font-size="14" font-weight="bold">{title}</text>',
          f'<text x="{ox + 10}" y="{oy + 38}" font-size="12" fill="#444">{sub}</text>',
          '<polyline fill="none" stroke="black" stroke-width="2.5" points="'
          + ' '.join(xy(r['t']) for r in rows) + '"/>']
    # flown path in runs of equal Lighthouse state
    run, state = [], rows[0]['lh']
    for r in rows:
        run.append(xy(r['p']))
        if r['lh'] != state:
            el.append(f'<polyline fill="none" stroke="{"red" if state else "orange"}" stroke-width="1.5" '
                      f'points="{" ".join(run)}"/>')
            run, state = [run[-1]], r['lh']
    el.append(f'<polyline fill="none" stroke="{"red" if state else "orange"}" stroke-width="1.5" points="{" ".join(run)}"/>')
    view = 'side view (x right, z up)' if side else 'top view (forward up)'
    el.append(f'<text x="{ox + 10}" y="{oy + H - 10}" font-size="11" fill="#666">{view}, box {span:.2f} m</text>')
    return el


def main() -> None:
    """Draw the trajectory grid of a flight register."""
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('register', type=Path)
    ap.add_argument('--logs', type=Path, nargs='+', default=[ROOT / 'logs'],
                    help='folders to look for the logs in (default logs/; the register folder\'s logs/ is also searched)')
    ap.add_argument('--all', action='store_true', help='include setup flights and rows with round -')
    ap.add_argument('--out', type=Path, help='output SVG (default: paths.svg next to the register)')
    a = ap.parse_args()

    dirs = [*a.logs, a.register.parent / 'logs']
    panels = []
    for r in read_register(a.register):
        if not a.all and r['round'].strip() in ('-', 'setup', ''):
            continue
        path = next((d / r['log'] for d in dirs if (d / r['log']).exists()), None)
        if path is None:
            log.warning('%s: log not found', r['log'])
            continue
        rows = read_flight(path)
        if len(rows) < 10:
            log.warning('%s: no pattern phase', r['log'])
            continue
        err = 100 * sum(x['err'] for x in rows) / len(rows)
        lost = 100 * sum(not x['lh'] for x in rows) / len(rows)
        note = r.get('note', '')
        flag = ' FLAG' if 'FLAG' in note or note.lower().startswith(('invalid', 'crash')) else ''
        title = f"{r['flight'].split(' (')[0]} | round {r['round']}{flag}"
        sub = f"{r['policy']}: {err:.1f} cm, LH lost {lost:.0f}%"
        panels.append((rows, title, sub))
        log.info('%-40s %-28s %5.1f cm  LH lost %3.0f%%', r['log'], r['flight'][:28], err, lost)

    if not panels:
        log.error('no flights to draw')
        return
    rows_n = math.ceil(len(panels) / COLS)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{COLS * W}" height="{rows_n * H + 30}" font-family="sans-serif">',
           '<rect width="100%" height="100%" fill="white"/>',
           f'<text x="10" y="20" font-size="13">{a.register.parent.name}: black target, red flown (estimate), '
           'orange flown with no Lighthouse station</text>']
    for i, (rows, title, sub) in enumerate(panels):
        svg += panel(rows, (i % COLS) * W, 30 + (i // COLS) * H, title, sub)
    out = a.out or a.register.parent / 'paths.svg'
    out.write_text('\n'.join(svg) + '\n</svg>\n')
    log.info('%d flights drawn: %s', len(panels), out)


if __name__ == '__main__':
    main()
