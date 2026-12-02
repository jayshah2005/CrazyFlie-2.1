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

Speeds scale with `speed`, lengths with `size`. One lap: the closed shapes once round, sine and
isine one 0.8 m wavelength of travel, swave one 4 s period (two jumps).
"""
from __future__ import annotations

import math
import random

NAMES = ['circle', 'eight', 'sine', 'isine', 'swave', 'square', 'triangle', 'diamond']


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
        return sum(self.edge(i) for i in range(len(self.verts))) / v

    def at(self, t: float) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """(position, velocity) at time t, world frame, z = 0."""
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
