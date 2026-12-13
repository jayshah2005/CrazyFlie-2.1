"""Trajectory patterns for real flights (rl_trigger.py --mode mission --pattern).

A Python port of TrackPattern in l2f/learning_to_fly/src/evaluate_robustness.cpp (the zero-shot
pattern test, l2f/sim/pattern_test.py): the same shapes, sizes and speeds, so a flight can be
compared with the simulation. Shapes are horizontal, positions are relative to the pattern's start
point and the target velocity is given as well (the policy observes v - v_target).

  circle    radius 0.4 m at 0.3 m/s (in the training range: the reference)
  eight     lemniscate of Gerono 0.6 m wide, peak 0.5 m/s
  sine      forward 0.3 m/s, sideways 0.3 sin(2 pi x / 0.8 m)
  isine     forward 0.3 m/s, sideways 3 sines (amplitudes 0.17 / 0.09 / 0.035 m, wavelengths
            0.8 m divided by 0.55, 1 and 1.45, each x 0.85-1.15, phases from the seed)
  swave     forward 0.3 m/s, sideways jumps of 0.3 m at t = 1, 3, 5, ... s
  square    0.6 m sides at 0.3 m/s
  triangle  0.6 m sides at 0.3 m/s
  diamond   rhombus with 1.0 x 0.6 m diagonals at 0.3 m/s

Generalisation set (2026-11-30; never in training, nor used to pick seeds): curves only, some
leaving the horizontal plane. Each moves at about 0.3 m/s along the path at speed 1:
  spiral    out from r 0.1 m to r 0.5 m in 1.5 turns, then back in (constant path speed)
  lissa32   Lissajous 3:2, 0.8 x 0.6 m, peak 0.5 m/s
  trefoil   3-petal rose r = 0.4 cos 3t
  clover    4-petal rose r = 0.4 cos 2t
  cardioid  r = 0.3 (1 - cos t): one cusp where the target stops
  spiro     epitrochoid: 5 small loops riding on a 0.35 m circle
  ellipse   1.0 x 0.33 m: tight ends, gentle sides
  helix     circle r 0.4 m whose height waves +-0.15 m once per lap
  vcircle   vertical circle r 0.25 m in the x-z plane
  dhelix    descending helix: circle r 0.4 m, one turn down 0.5 m, one turn back up (starts high)
  vsine     forward 0.3 m/s, height 0.15 sin(2 pi x / 0.8 m)

Harder-task additions (2026-12-06; not in the generalisation set, so earlier "gen" runs stay comparable):
  eight3d   3D figure-eight: x 0.4 sin a, y 0.2 sin 2a, z 0.15 sin a (one loop high, one low)
  rand3d    random smooth 3D curve: per axis 3 sines (x, y amplitudes 0.30 / 0.12 / 0.05 m, z 0.10 /
            0.05 / 0.02 m; frequencies x 1, 2.1, 3.3, each x 0.8-1.2, random phases from the seed);
            not periodic, a new path for every seed (seed None: the nominal curve)
Their velocities are central differences of the positions (h = 1 ms), as in the C++ port.

Speeds scale with `speed`, lengths with `size`. One lap: the closed shapes once round, sine and
isine one 0.8 m wavelength of travel, swave one 4 s period (two jumps), vsine one wavelength,
dhelix one turn down and one up.
"""
from __future__ import annotations

import math
import random

NAMES = ['circle', 'eight', 'sine', 'isine', 'swave', 'square', 'triangle', 'diamond',
         'spiral', 'lissa32', 'trefoil', 'clover', 'cardioid', 'spiro', 'ellipse',
         'helix', 'vcircle', 'dhelix', 'vsine', 'eight3d', 'rand3d']
GENERALISE = NAMES[8:19]   # the generalisation set (eight3d, rand3d are later additions)
H_DIFF = 1e-3            # central-difference step for the generalisation set's velocities


class TrackPattern:
    """Target position (relative to the start) and velocity of one pattern at time t."""

    def __init__(self, name: str, speed: float = 1.0, size: float = 1.0, heading_deg: float = 0.0,
                 mirror: bool = False, phase: float = 0.0, seed: int | None = 0):
        if name not in NAMES:
            raise ValueError(f'pattern {name!r}: choose from {", ".join(NAMES)}')
        self.name, self.id, self.speed, self.size = name, NAMES.index(name), speed, size
        h = math.radians(heading_deg)
        self.c, self.s, self.mirror, self.a0 = math.cos(h), math.sin(h), -1.0 if mirror else 1.0, phase
        # isine: phases and wavelength factors (seed None: all 0 and 1, as L2F_PATTERN_FIXED=1)
        rng = random.Random(seed) if seed is not None else None
        self.ph = [rng.uniform(0, 2 * math.pi) if rng else 0.0 for _ in range(3)]
        self.kf = [rng.uniform(0.85, 1.15) if rng else 1.0 for _ in range(3)]
        # rand3d: phases and frequency factors per axis and term (drawn after the isine values, so
        # the isine paths of a seed are unchanged; seed None: phases 0 / 1 / 2 per axis, factors 1)
        self.rph = [[rng.uniform(0, 2 * math.pi) if rng else float(k) for _ in range(3)] for k in range(3)]
        self.rkf = [[rng.uniform(0.8, 1.2) if rng else 1.0 for _ in range(3)] for _ in range(3)]
        L = 0.6 * size
        self.verts = {5: [(0, 0), (L, 0), (L, L), (0, L)],
                      6: [(0, 0), (L, 0), (L / 2, L * math.sqrt(3) / 2)],
                      7: [(0, 0), (0.5 * size, -0.3 * size), (1.0 * size, 0), (0.5 * size, 0.3 * size)]}.get(self.id, [])

    def edge(self, i: int) -> float:
        (x0, y0), (x1, y1) = self.verts[i], self.verts[(i + 1) % len(self.verts)]
        return math.hypot(x1 - x0, y1 - y0)

    def lap_time(self) -> float:
        """Seconds per lap (see the module docstring)."""
        v = 0.3 * self.speed
        if self.id == 0:
            return 2 * math.pi * 0.4 * self.size / v
        if self.id == 1:
            A = 0.3 * self.size
            return 2 * math.pi * A * math.sqrt(2) / (0.5 * self.speed)
        if self.id in (2, 3):
            return 0.8 * self.size / v
        if self.id == 4:
            return 4.0
        if self.id >= 8:
            return self._gen_lap()
        return sum(self.edge(i) for i in range(len(self.verts))) / v

    # --- generalisation set: positions in the local frame, (x, y, z) before heading and mirror ---
    def _spiral_consts(self):
        sz = self.size
        r0, R, turns = 0.1 * sz, 0.5 * sz, 1.5
        th1 = 2 * math.pi * turns
        k = (R - r0) / th1
        return r0, k, th1, r0 * th1 + k * th1 * th1 / 2

    def _gen_w(self):
        """Angular rate of the parametric patterns (rad/s)."""
        sp, sz = self.speed, self.size
        v0 = 0.3 * sp
        return {9: 0.5 * sp / (sz * math.hypot(3 * 0.4, 2 * 0.3)), 10: v0 / (2.2 * 0.4 * sz), 11: v0 / (1.54 * 0.4 * sz),
                12: v0 / (1.27 * 0.3 * sz), 13: 0.6 * sp / sz, 14: 0.8 * sp / sz, 15: v0 / (0.4 * sz),
                16: v0 / (0.25 * sz), 17: v0 / (0.4 * sz),
                # mean path speed v0: |d base / da| averaged over a lap is 0.40 (eight3d) and about 0.41
                # (rand3d, nominal) times the size
                19: v0 / (0.40 * sz), 20: v0 / (0.41 * sz)}.get(self.id, 0.0)

    def _gen_lap(self) -> float:
        w = self._gen_w()
        if self.id == 8:
            return 2 * self._spiral_consts()[3] / (0.3 * self.speed)
        if self.id == 10:
            return math.pi / w
        if self.id == 17:
            return 2 * 2 * math.pi / w
        if self.id == 18:
            return 0.8 * self.size / (0.3 * self.speed)
        return 2 * math.pi / w

    def _gen_base(self, t: float) -> tuple[float, float, float]:
        sz, a0, i = self.size, self.a0, self.id
        w = self._gen_w()
        if i == 8:
            r0, k, th1, S1 = self._spiral_consts()
            s_ = math.fmod(0.3 * self.speed * t, 2 * S1)
            if s_ < 0:
                s_ += 2 * S1
            th = lambda arc: (-r0 + math.sqrt(r0 * r0 + 2 * k * arc)) / k
            if s_ <= S1:
                a = th(s_)
                r, ang = r0 + k * a, a
            else:
                a = th(2 * S1 - s_)
                r, ang = r0 + k * a, 2 * th1 - a
            return r * math.cos(ang), r * math.sin(ang), 0.0
        a = w * t + a0
        if i == 9:
            return 0.4 * sz * math.sin(3 * a), 0.3 * sz * math.sin(2 * a), 0.0
        if i in (10, 11, 12):
            r = 0.4 * sz * math.cos(3 * a) if i == 10 else (0.4 * sz * math.cos(2 * a) if i == 11 else 0.3 * sz * (1 - math.cos(a)))
            return r * math.cos(a), r * math.sin(a), 0.0
        if i == 13:
            R1, d = 0.35 * sz, 0.1 * sz
            return R1 * math.cos(a) - d * math.cos(5 * a), R1 * math.sin(a) - d * math.sin(5 * a), 0.0
        if i == 14:
            return 0.5 * sz * math.cos(a), 0.5 / 3 * sz * math.sin(a), 0.0
        if i == 15:
            R = 0.4 * sz
            return R * math.cos(a), R * math.sin(a), 0.15 * sz * math.sin(a)
        if i == 16:
            R = 0.25 * sz
            return R * math.cos(a), 0.0, R * math.sin(a)
        if i == 19:
            return 0.4 * sz * math.sin(a), 0.2 * sz * math.sin(2 * a), 0.15 * sz * math.sin(a)
        if i == 20:
            amps = ((0.30, 0.12, 0.05), (0.30, 0.12, 0.05), (0.10, 0.05, 0.02))
            return tuple(sum(A * sz * math.sin(m * f * a + ph) for A, m, f, ph in
                             zip(amps[k], (1.0, 2.1, 3.3), self.rkf[k], self.rph[k])) for k in range(3))
        if i == 17:
            R, lap = 0.4 * sz, self._gen_lap()
            b = w * t   # always starts at the top: no phase
            return R * math.cos(b), R * math.sin(b), 0.25 * sz * math.cos(2 * math.pi * t / lap)
        # 18 vsine
        v = 0.3 * self.speed
        k_ = 2 * math.pi / (0.8 * sz)
        return v * t, 0.0, 0.15 * sz * math.sin(k_ * v * t + a0)

    def at(self, t: float) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """(position, velocity) at time t, world frame (z = 0 except vertical patterns)."""
        if self.id >= 8:
            b0, b, bp, bm = self._gen_base(0.0), self._gen_base(t), self._gen_base(t + H_DIFF), self._gen_base(t - H_DIFF)
            x, y, z = (b[k] - b0[k] for k in range(3))
            dx, dy, dz = ((bp[k] - bm[k]) / (2 * H_DIFF) for k in range(3))
            y, dy = y * self.mirror, dy * self.mirror
            return ((self.c * x - self.s * y, self.s * x + self.c * y, z),
                    (self.c * dx - self.s * dy, self.s * dx + self.c * dy, dz))
        x = y = dx = dy = 0.0
        sp, sz = self.speed, self.size
        if self.id == 0:
            R = 0.4 * sz
            w = 0.3 * sp / R
            a = w * t + self.a0
            x, y = R * (math.cos(a) - math.cos(self.a0)), R * (math.sin(a) - math.sin(self.a0))
            dx, dy = -R * w * math.sin(a), R * w * math.cos(a)
        elif self.id == 1:
            A = 0.3 * sz
            w = 0.5 * sp / (A * math.sqrt(2))
            a = w * t + self.a0
            x = A * (math.sin(a) - math.sin(self.a0))
            y = A / 2 * (math.sin(2 * a) - math.sin(2 * self.a0))
            dx, dy = A * w * math.cos(a), A * w * math.cos(2 * a)
        elif self.id in (2, 3, 4):
            v = 0.3 * sp
            x, dx = v * t, v
            if self.id == 2:
                A, k = 0.3 * sz, 2 * math.pi / (0.8 * sz)
                y = A * (math.sin(k * x + self.a0) - math.sin(self.a0))
                dy = A * k * v * math.cos(k * x + self.a0)
            elif self.id == 3:
                for amp, mul, ph, kf in zip((0.17, 0.09, 0.035), (0.55, 1.0, 1.45), self.ph, self.kf):
                    A, k = amp * sz, 2 * math.pi / (0.8 * sz) * mul * kf
                    y += A * (math.sin(k * x + ph) - math.sin(ph))
                    dy += A * k * v * math.cos(k * x + ph)
            else:
                y = 0.3 * sz if t >= 1 and math.floor((t - 1) / 2) % 2 == 0 else 0.0
        else:
            v = 0.3 * sp
            n = len(self.verts)
            d = math.fmod(v * t, sum(self.edge(i) for i in range(n)))
            i = 0
            while d > self.edge(i) and i < n - 1:
                d -= self.edge(i)
                i += 1
            (x0, y0), (x1, y1) = self.verts[i], self.verts[(i + 1) % n]
            ux, uy = (x1 - x0) / self.edge(i), (y1 - y0) / self.edge(i)
            x, y, dx, dy = x0 + ux * d, y0 + uy * d, ux * v, uy * v
        y, dy = y * self.mirror, dy * self.mirror
        return ((self.c * x - self.s * y, self.s * x + self.c * y, 0.0),
                (self.c * dx - self.s * dy, self.s * dx + self.c * dy, 0.0))

    def extent(self, duration: float, dt: float = 0.01) -> tuple[float, float, float, float]:
        """(x min, x max, y min, y max) of the path over [0, duration]."""
        pts = [self.at(i * dt)[0] for i in range(int(duration / dt) + 1)]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        return min(xs), max(xs), min(ys), max(ys)

    def z_extent(self, duration: float, dt: float = 0.01) -> tuple[float, float]:
        """(z min, z max) of the path over [0, duration] (0, 0 for the horizontal patterns)."""
        zs = [self.at(i * dt)[0][2] for i in range(int(duration / dt) + 1)]
        return min(zs), max(zs)
