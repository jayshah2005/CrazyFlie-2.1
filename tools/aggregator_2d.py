"""Aggregated gradients of a few 2-D gradient vectors, one plot per case (PI request, 2026-12-05).

Runs the TorchJD aggregators used in training (the torchjd-pga fork, l2f/py/moo.py settings:
UPGrad and Aligned-MTL with preference vector all ones, PGA methods at full rank) on the rows
g_1 .. g_m of a Jacobian and draws each method's aggregated vector from the origin, coloured and
labelled, together with the input gradients. The coefficients c (aggregate d = c1 g1 + ... + cm gm,
computed from each output; not preference weights) and vectors are logged and written to a CSV.

Note: SVD-PGA and OS-NMF-PGA output a vector of length 1/sqrt(T) (T = number of principal
directions used); they are scale-invariant and give a direction, not a step size.

Usage:
  python tools/aggregator_2d.py                       # the built-in cases
  python tools/aggregator_2d.py --case clusters "1,6" "0.5,5" "-4,2" "-3,1.5" "2,-1"
  python tools/aggregator_2d.py --methods Mean MGDA UPGrad PGA

Case 3 (PI, 2026-12-05): clusters. From g1 and g2 of cases 1 and 2, 4 noisy copies each (Gaussian
noise, sigma 1 and 0.5; one fixed draw scaled by sigma), so 8 gradients; PGA at rank 2 (PGA_RANK).
Coefficients are the aggregators' own weights (with more gradients than dimensions d = sum c_i g_i
has many solutions); plots show the total weight per cluster.
"""
from __future__ import annotations

import argparse
import math
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_log  # noqa: E402
from torchjd.aggregation import MGDA, AlignedMTL, Mean, OSNMFPGA, SVDPGA, UPGrad  # noqa: E402
from torchjd._linalg import projector_or_default  # noqa: E402
from torchjd.aggregation._aligned_mtl import AlignedMTLWeighting  # noqa: E402
from torchjd.aggregation._pga import (_gram_loss, _gram_procrustes_step, _initial_basis,  # noqa: E402
                                      _normalize)

log = run_log.setup(__file__)
STARTED_AT = datetime.now().astimezone()

# built-in cases: name -> (title, gradients)
CASES = {
    'case1': ('Case 1: g1 = [6, 0], g2 = [-2, 1]', [(6, 0), (-2, 1)]),
    'case2': ('Case 2: g1 = [0, 6], g2 = [1, 2]', [(0, 6), (1, 2)]),
    'case2b': ('Case 2b: g1 = [6, 0], g2 = [1, 2]', [(6, 0), (1, 2)]),
}
NO_LEGEND_TITLE = False  # --no-legend-title: drop the 'method: ...' line above the legend
PGA_RANK = 2  # PI: rank 2 (= full rank for 2-D gradients, so the same as rank None here)
NOISE_SEED = 0
CLUSTER_COLORS = ['#334155', '#9c6b4e']  # gradients from g1, from g2
COLORS = {'Mean': '#2a9d8f', 'MGDA': '#e76f51', 'UPGrad': '#6a4c93', 'AMTL': '#f4a261',
          'SVD-PGA': '#1d4ed8', 'OS-NMF-PGA': '#d62828'}


def aggregators(m: int) -> dict:
    """The aggregators as configured for training (l2f/py/moo.py make_aggregator), for m gradients."""
    ones = torch.ones(m)
    return {'Mean': Mean(), 'MGDA': MGDA(), 'UPGrad': UPGrad(pref_vector=ones),
            'AMTL': AlignedMTL(pref_vector=ones), 'SVD-PGA': SVDPGA(rank=PGA_RANK),
            'OS-NMF-PGA': OSNMFPGA(rank=PGA_RANK)}


def coefficients(meth: str, J: torch.Tensor) -> list[float]:
    """The aggregator's own weights c (aggregate = J^T c); unique and exact for any number of gradients."""
    return aggregators(J.shape[0])[meth].weighting(J).tolist()


def coef_text(c: list[float], groups: list[int] | None, digits: int = 2) -> str:
    """c as a list for 2 gradients; for clusters, the total weight per cluster (and min, to show negatives)."""
    if groups is None:
        return 'c = [' + ', '.join(f'{x:.{digits}f}' for x in c) + ']'
    parts = []
    for k in sorted(set(groups)):
        ck = [x for x, g in zip(c, groups) if g == k]
        parts.append(f'from g{k + 1}: sum {sum(ck):.{digits}f} (min {min(ck):.{digits}f})')
    return 'c ' + ', '.join(parts)


def draw_grads(ax, J: torch.Tensor, groups: list[int] | None, scale=lambda v: v, unit_label: bool = False,
               lw: float = 2.4) -> list:
    """Draw the input gradients from the origin; returns label items. Two gradients: dark grey, labelled
    g1, g2. Clusters: coloured by cluster, one label per cluster (at its longest member)."""
    items = []
    for i in range(J.shape[0]):
        v = scale(J[i])
        color = '0.25' if groups is None else CLUSTER_COLORS[groups[i] % 2]
        ax.annotate('', xy=(float(v[0]), float(v[1])), xytext=(0, 0),
                    arrowprops=dict(arrowstyle='-|>', color=color, lw=lw if groups is None else 1.5,
                                    mutation_scale=14 if groups is None else 10))
        if groups is None:
            items.append((f'$g_{{{i + 1}}}/|g_{{{i + 1}}}|$' if unit_label else f'$g_{{{i + 1}}}$', v, color))
    if groups is not None:
        for k in sorted(set(groups)):
            idx = max((i for i in range(J.shape[0]) if groups[i] == k), key=lambda i: float(scale(J[i]).norm()))
            items.append((f'$g_{{{k + 1}}}$+noise', scale(J[idx]), CLUSTER_COLORS[k % 2]))
    return items


def weights_of(J: torch.Tensor, d: torch.Tensor) -> list[float]:
    """w with J^T w = d (least squares; exact when the gradients span the plane)."""
    return torch.linalg.lstsq(J.T.double(), d.double().unsqueeze(1)).solution.squeeze(1).tolist()


def angle(u: torch.Tensor, v: torch.Tensor) -> float:
    """Angle between u and v in degrees."""
    c = float(u @ v / (u.norm() * v.norm()).clamp_min(1e-12))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def draw(ax, J: torch.Tensor, results: dict, unit: bool, groups: list[int] | None = None) -> None:
    """Input gradients and each method's vector from the origin, short labels at the tips."""
    scale = (lambda v: v / v.norm().clamp_min(1e-12)) if unit else (lambda v: v)
    vecs = [(meth, scale(d), COLORS[meth], 2.0) for meth, d in results.items()]
    pts = [v for _, v, _, _ in vecs] + [scale(J[i]) for i in range(J.shape[0])] + [torch.zeros(2)]
    xs, ys = [float(p[0]) for p in pts], [float(p[1]) for p in pts]
    span = max(max(xs) - min(xs), max(ys) - min(ys), 1.0)
    pad = 0.12 * span
    if unit:
        t = torch.linspace(0, 2 * math.pi, 200)
        ax.plot(torch.cos(t), torch.sin(t), color='0.85', lw=1, zorder=0)
    grad_items = draw_grads(ax, J, groups, scale)
    for _, v, c, lw in vecs:
        ax.annotate('', xy=(float(v[0]), float(v[1])), xytext=(0, 0),
                    arrowprops=dict(arrowstyle='-|>', color=c, lw=lw, mutation_scale=14))
    ax.axhline(0, color='0.6', lw=0.8)
    ax.axvline(0, color='0.6', lw=0.8)
    ax.set_xlim(min(xs) - 2 * pad, max(xs) + 2 * pad)
    ax.set_ylim(min(ys) - pad, max(ys) + pad)
    ax.set_aspect('equal')
    ax.grid(True, color='0.9')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    place_labels(ax, grad_items + [(lab, v, c) for lab, v, c, _ in vecs])


def place_labels(ax, items: list) -> None:
    """Each label just past its arrow's tip, on the arrow's line, in small text; a label that would
    overlap one already placed moves further out along its own arrow until it is clear."""
    renderer = ax.figure.canvas.get_renderer()
    boxes = []
    for text, v, color in items:
        if not text:
            continue
        x, y = float(v[0]), float(v[1])
        r = math.hypot(x, y) or 1.0
        ux, uy = x / r, y / r
        ha = 'left' if ux > 0.35 else 'right' if ux < -0.35 else 'center'
        va = 'bottom' if uy > 0.35 else 'top' if uy < -0.35 else 'center'
        for dist in range(4, 150, 3):  # offset from the tip in points, along the arrow
            t = ax.annotate(text, xy=(x, y), xytext=(dist * ux, dist * uy), textcoords='offset points',
                            ha=ha, va=va, fontsize=8, fontweight='bold', color=color)
            bb = t.get_window_extent(renderer).expanded(1.05, 1.15)
            if not any(bb.overlaps(b) for b in boxes):
                boxes.append(bb)
                break
            t.remove()


def run_case(name: str, title: str, grads: list, methods: list[str], out: Path, rows: list,
             groups: list[int] | None = None) -> Path:
    """Aggregate, log, and plot one case; returns the PNG path. groups: cluster of each gradient."""
    J = torch.tensor(grads, dtype=torch.float32)
    m = J.shape[0]
    pairs = [(i, j) for i in range(m) for j in range(i + 1, m)] if groups is None else []
    log.info('=== %s: %s', name, title)
    if groups is not None:
        for i in range(m):
            log.info('  g%d (from g%d): [%7.3f, %7.3f]  |g| = %.2f', i + 1, groups[i] + 1, float(J[i][0]),
                     float(J[i][1]), float(J[i].norm()))
        a_in = [angle(J[i], J[j]) for i in range(m) for j in range(i + 1, m) if groups[i] == groups[j]]
        a_out = [angle(J[i], J[j]) for i in range(m) for j in range(i + 1, m) if groups[i] != groups[j]]
        log.info('  angles within clusters %.0f-%.0f deg, between clusters %.0f-%.0f deg', min(a_in), max(a_in),
                 min(a_out), max(a_out))
    for i, j in pairs:
        a = angle(J[i], J[j])
        log.info('  g%d . g%d = %.2f, angle %.1f deg (%s)', i + 1, j + 1, float(J[i] @ J[j]), a,
                 'conflicting' if a > 90 else 'non-conflicting')
    if groups is None:
        log.info('  norms: %s', ', '.join(f'|g{i + 1}| = {float(J[i].norm()):.2f}' for i in range(m)))
    aggs = aggregators(m)
    results = {}
    for meth in methods:
        d = aggs[meth](J)
        w = coefficients(meth, J)
        results[meth] = d
        if groups is None:
            log.info('  %-11s d = [%7.3f, %7.3f]  |d| = %.3f  coefficients c = [%s] (d = c1 g1 + c2 g2)  angle to g: %s',
                     meth, float(d[0]), float(d[1]), float(d.norm()), ', '.join(f'{x:.3f}' for x in w),
                     ', '.join(f'g{i + 1} {angle(d, J[i]):.1f}' for i in range(m)))
        else:
            worst = max(angle(d, J[i]) for i in range(m))
            log.info('  %-11s d = [%7.3f, %7.3f]  |d| = %.3f  %s  |  c = [%s]  |  largest angle to any g: %.1f deg'
                     ' (%d of %d gradients > 90 deg)', meth, float(d[0]), float(d[1]), float(d.norm()),
                     coef_text(w, groups, 3), ', '.join(f'{x:.2f}' for x in w), worst,
                     sum(angle(d, J[i]) > 90 for i in range(m)), m)
        rows.append([name, meth, float(d[0]), float(d[1]), float(d.norm()), ' '.join(f'{x:.4f}' for x in w)])

    fig, (ax, axu) = plt.subplots(1, 2, figsize=(14, 6.8), gridspec_kw={'width_ratios': [1.25, 1]})
    draw(ax, J, results, unit=False, groups=groups)
    draw(axu, J, results, unit=True, groups=groups)
    ax.set_title('Aggregated vectors (actual output)', fontsize=11)
    axu.set_title('Directions only (every vector scaled to length 1)', fontsize=11)
    if groups is None:
        handles = [plt.Line2D([], [], color='0.25', lw=2.2,
                              label=f'$g_{{{i + 1}}}$ = [{float(J[i][0]):g}, {float(J[i][1]):g}]') for i in range(m)]
    else:
        handles = [plt.Line2D([], [], color=CLUSTER_COLORS[k % 2], lw=1.8,
                              label=f'{groups.count(k)} noisy copies of $g_{{{k + 1}}}$') for k in sorted(set(groups))]
    for meth, d in results.items():
        w = coefficients(meth, J)
        handles.append(plt.Line2D([], [], color=COLORS[meth], lw=2.2,
                                  label=f'{meth}: [{float(d[0]):.2f}, {float(d[1]):.2f}], {coef_text(w, groups)}'))
    fig.legend(handles=handles, loc='lower center', ncol=3 if groups is None else 2,
               fontsize=9.5 if groups is None else 8.5, frameon=False,
               title=None if NO_LEGEND_TITLE else 'method: aggregated vector d, coefficients c with d = ' + (
                   'c1·g1 + c2·g2' if groups is None else 'sum of c_i·g_i (summed per cluster)'), title_fontsize=9.5)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0.12 if groups is None else 0.17, 1, 0.96))
    path = out / f'aggregators_2d_{name}.png'
    fig.savefig(path, dpi=160)
    plt.close(fig)
    log.info('  plot: %s', path)
    plot_per_method(name, title, J, results, out, groups)
    return path


def parse_vec(s: str) -> tuple[float, float]:
    """'x,y' -> (x, y)."""
    x, y = s.split(',')
    return float(x), float(y)


def pga_basis(J: torch.Tensor, kind: str) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The basis W (columns, unit length, orthonormal) that SVD-PGA or OS-NMF-PGA averages, and
    OS-NMF's H (None for SVD-PGA). Mirrors the forward passes of torchjd's _pga.py (same helpers,
    defaults rank None, max_iters 30, tol 1e-9, roundoff_scale 16, eigenvalue_tol 1e-10); the basis
    is G @ B in the normalized gradients, so W = J^T B / sqrt(scale) and the aggregate is W.mean(1)."""
    gram, scale = _normalize(J @ J.T)
    B, coordinates = _initial_basis(gram, PGA_RANK, 1e-10)
    H = None
    if kind == 'OS-NMF-PGA':
        roundoff = 16.0 * torch.finfo(gram.dtype).eps * gram.trace().item()
        H = (B.T @ gram).clamp_min(0)
        previous = _gram_loss(gram, B, H)
        for _ in range(30):
            B = _gram_procrustes_step(gram, H, coordinates, 1e-10)
            loss = _gram_loss(gram, B, H)
            H = (B.T @ gram).clamp_min(0)
            if abs(previous - loss) <= 1e-9 * abs(previous) + roundoff:
                break
            previous = loss
    W = J.T @ B / scale ** 0.5
    library = (SVDPGA(rank=PGA_RANK) if kind == 'SVD-PGA' else OSNMFPGA(rank=PGA_RANK))(J)
    if not torch.allclose(W.mean(1), library, atol=1e-5):
        raise RuntimeError(f'{kind}: basis mean {W.mean(1).tolist()} != library output {library.tolist()}')
    return W, H


def plot_bases(name: str, title: str, J: torch.Tensor, out: Path, unit: bool = True,
               groups: list[int] | None = None) -> Path:
    """One panel per PGA method: the gradients, the method's basis vectors w_1 .. w_T (dashed) and
    its aggregate (solid, = mean of the w's)."""
    # unit: gradients drawn at length 1 (W's columns are unit vectors); else at their actual length
    G = J / J.norm(dim=1, keepdim=True) if unit else J
    pts = [G[i] for i in range(J.shape[0])] + [torch.zeros(2), torch.ones(2), -torch.ones(2) * 0.2]
    w_ = max(float(p[0]) for p in pts) - min(float(p[0]) for p in pts)
    h_ = max(float(p[1]) for p in pts) - min(float(p[1]) for p in pts)
    panel_w = 6.2
    panel_h = min(7.5, max(3.0, panel_w * h_ / max(w_, 1e-9)))
    fig, axes = plt.subplots(1, 2, figsize=(2 * panel_w + 0.6, panel_h + 1.4))
    for ax, kind in zip(axes, ['SVD-PGA', 'OS-NMF-PGA']):
        W, H = pga_basis(J, kind)
        d = W.mean(1)
        c = COLORS[kind]
        log.info('  %s basis W (columns): %s  |  aggregate mean(W) = [%.3f, %.3f]%s', kind,
                 ', '.join(f'w{t + 1} = [{float(W[0, t]):.3f}, {float(W[1, t]):.3f}]' for t in range(W.shape[1])),
                 float(d[0]), float(d[1]),
                 '' if H is None else '  |  H = ' + str([[round(float(x), 3) for x in row] for row in H]))
        vecs = [G[i] for i in range(J.shape[0])] + [W[:, t] for t in range(W.shape[1])] + [d, torch.zeros(2)]
        xs, ys = [float(v[0]) for v in vecs], [float(v[1]) for v in vecs]
        span = max(max(xs) - min(xs), max(ys) - min(ys), 1.0)
        pad = 0.12 * span
        items = draw_grads(ax, G, groups, unit_label=unit)
        for t in range(W.shape[1]):
            w = W[:, t]
            ax.annotate('', xy=(float(w[0]), float(w[1])), xytext=(0, 0),
                        arrowprops=dict(arrowstyle='-|>', color=c, lw=1.8, ls='--', mutation_scale=14, alpha=0.75))
            items.append((f'$w_{{{t + 1}}}$', w, c))
        ax.annotate('', xy=(float(d[0]), float(d[1])), xytext=(0, 0),
                    arrowprops=dict(arrowstyle='-|>', color=c, lw=2.6, mutation_scale=16))
        items.append((kind, d, c))
        ax.axhline(0, color='0.6', lw=0.8)
        ax.axvline(0, color='0.6', lw=0.8)
        ax.set_xlim(min(xs) - 2 * pad, max(xs) + 2 * pad)
        ax.set_ylim(min(ys) - pad, max(ys) + pad)
        ax.set_aspect('equal')
        ax.grid(True, color='0.9')
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        t_ = torch.linspace(0, 2 * math.pi, 200)
        ax.plot(torch.cos(t_), torch.sin(t_), color='0.85', lw=1, zorder=0)
        ax.set_title(kind, fontsize=11, color=c, fontweight='bold')
        place_labels(ax, items)
    fig.suptitle(f'{title}\nbasis W = [w1, w2] (dashed), aggregate = mean of the columns of W (solid); gradients '
                 + ('drawn at unit length' if unit else 'at their actual length'), fontsize=11)
    fig.tight_layout()
    path = out / f'aggregators_2d_{name}_bases{"" if unit else "_actual"}.png'
    fig.savefig(path, dpi=160)
    plt.close(fig)
    log.info('  basis plot: %s', path)
    return path


def method_geometry(J: torch.Tensor, meth: str) -> tuple[list, str | None]:
    """The method's own construction vectors and region (for the per-method plots):
    PGA: basis vectors w_t, region = cone between them; Aligned-MTL: aligned vectors
    ghat_i = J^T B e_i (B: TorchJD's balance transformation), region = cone between them; UPGrad:
    projections of each gradient onto the dual cone (TorchJD's projector), region = the dual cone
    {x : g_i . x >= 0 for all i}. Mean and MGDA: none. Each is checked against the library output."""
    G = J @ J.T
    if meth in ('SVD-PGA', 'OS-NMF-PGA'):
        W = pga_basis(J, meth)[0]
        return [(f'$w_{{{t + 1}}}$', W[:, t]) for t in range(W.shape[1])], 'span'
    if meth == 'AMTL':
        A = AlignedMTLWeighting._compute_balance_transformation(G, 'min') @ J
        out = AlignedMTL(pref_vector=torch.ones(J.shape[0]))(J)
        if not torch.allclose(A.sum(0), out, atol=1e-4):
            raise RuntimeError(f'AMTL: aligned vectors sum {A.sum(0).tolist()} != library {out.tolist()}')
        return [(f'$\\hat g_{{{i + 1}}}$' if A.shape[0] == 2 else '', A[i]) for i in range(A.shape[0])], 'span'
    if meth == 'UPGrad':
        P = projector_or_default(None)(torch.eye(J.shape[0]), G) @ J
        out = UPGrad(pref_vector=torch.ones(J.shape[0]))(J)
        if not torch.allclose(P.sum(0), out, atol=1e-4):
            raise RuntimeError(f'UPGrad: projections sum {P.sum(0).tolist()} != library {out.tolist()}')
        return [(f'$\\pi(g_{{{i + 1}}})$' if P.shape[0] == 2 else '', P[i]) for i in range(P.shape[0])], 'dual'
    return [], None


def plot_per_method(name: str, title: str, J: torch.Tensor, results: dict, out: Path,
                    groups: list[int] | None = None) -> None:
    """One plot per method, vectors at their actual length, each with the method's own region shaded
    and its boundaries dotted (method_geometry): PGA between its basis vectors, Aligned-MTL between
    its aligned vectors, UPGrad the dual cone with each gradient's projection; Mean and MGDA plain.
    Same axes for every method of a case. Saved one file per method and as one grid per case."""
    m = J.shape[0]
    geo = {meth: method_geometry(J, meth) for meth in results}

    def limits(meth):
        """Axes for one method: the gradients, its construction vectors and its aggregate (each method
        gets its own axes; UPGrad's sum of 8 projections would otherwise shrink every other method)."""
        pts = [J[i] for i in range(m)] + [results[meth], torch.zeros(2)] + [v for _, v in geo[meth][0]]
        xs, ys = [float(p[0]) for p in pts], [float(p[1]) for p in pts]
        span = max(max(xs) - min(xs), max(ys) - min(ys), 1.0)
        pad = 0.15 * span
        xlim, ylim = [min(xs) - pad, max(xs) + pad], [min(ys) - pad, max(ys) + pad]
        w_, h_ = xlim[1] - xlim[0], ylim[1] - ylim[0]
        if w_ < 0.65 * h_:  # keep panels moderately square (room for labels and titles)
            extra = (0.65 * h_ - w_) / 2
            xlim = [xlim[0] - extra, xlim[1] + extra]
        elif h_ < 0.45 * w_:
            extra = (0.45 * w_ - h_) / 2
            ylim = [ylim[0] - extra, ylim[1] + extra]
        return xlim, ylim

    def shade(ax, arc, color, radius):
        """Fill the sector between the rays at the angles in arc (radians, ordered) out to radius, with
        dotted boundary rays. The cones are unbounded; the sector only marks where they are."""
        poly = [(0.0, 0.0)] + [(radius * math.cos(a), radius * math.sin(a)) for a in arc]
        ax.fill([q[0] for q in poly], [q[1] for q in poly], color=color, alpha=0.18, zorder=0)
        for a in (arc[0], arc[-1]):
            ax.plot([0, radius * math.cos(a)], [0, radius * math.sin(a)], color=color, lw=1.2, ls=':', zorder=1)

    def region(ax, meth):
        vecs, kind = geo[meth]
        c = COLORS[meth]
        if not vecs:
            return
        # sector radius: just past the method's own construction vectors (not the aggregate, which can be
        # much longer: UPGrad and Aligned-MTL sum them)
        radius = 1.25 * max(float(v.norm()) for _, v in vecs)
        if kind == 'span':  # smallest cone containing all the construction vectors (if under 180 deg)
            angs = sorted(math.atan2(float(v[1]), float(v[0])) % (2 * math.pi) for _, v in vecs
                          if float(v.norm()) > 1e-9)
            gaps = [(angs[(k + 1) % len(angs)] - angs[k]) % (2 * math.pi) for k in range(len(angs))]
            k = max(range(len(gaps)), key=gaps.__getitem__)
            if len(angs) >= 2 and gaps[k] > math.pi:  # the cone is the complement of the largest gap
                a0 = angs[(k + 1) % len(angs)]
                width = 2 * math.pi - gaps[k]
                shade(ax, [a0 + width * j / 90 for j in range(91)], c, radius)
        elif kind == 'dual':  # {x : g_i . x >= 0 for all i}: the contiguous arc of such directions
            grid = [2 * math.pi * k / 1440 for k in range(1440)]
            ok = [all(float(J[i][0]) * math.cos(a) + float(J[i][1]) * math.sin(a) >= -1e-9 for i in range(m))
                  for a in grid]
            if any(ok) and not all(ok):
                k0 = next(k for k in range(1440) if ok[k] and not ok[k - 1])  # start of the arc
                arc = []
                k = k0
                while ok[k % 1440]:
                    arc.append(grid[k % 1440] + (2 * math.pi if k >= 1440 else 0))
                    k += 1
                shade(ax, arc, c, radius)

    def one(ax, meth, d):
        c = COLORS[meth]
        region(ax, meth)
        items = draw_grads(ax, J, groups, lw=2.2)
        for label, v in geo[meth][0]:
            ax.annotate('', xy=(float(v[0]), float(v[1])), xytext=(0, 0),
                        arrowprops=dict(arrowstyle='-|>', color=c, lw=1.6 if m == 2 else 1.1, ls='--',
                                        mutation_scale=12 if m == 2 else 9, alpha=0.8))
            items.append((label, v, c))
        ax.annotate('', xy=(float(d[0]), float(d[1])), xytext=(0, 0),
                    arrowprops=dict(arrowstyle='-|>', color=c, lw=2.6, mutation_scale=16))
        items.append((meth, d, c))
        ax.axhline(0, color='0.6', lw=0.8)
        ax.axvline(0, color='0.6', lw=0.8)
        xlim, ylim = limits(meth)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect('equal')
        ax.grid(True, color='0.9')
        coef = coefficients(meth, J)
        ax.set_title(f'{meth}: d = [{float(d[0]):.2f}, {float(d[1]):.2f}]\n{coef_text(coef, groups)}',
                     fontsize=9.5 if groups is None else 8.5, color=c, fontweight='bold')
        place_labels(ax, items)

    pw = 5.2
    ratios = []
    for meth in results:
        xl, yl = limits(meth)
        ratios.append((yl[1] - yl[0]) / (xl[1] - xl[0]))
    ph = min(7.0, max(2.6, pw * max(ratios)))
    for meth, d in results.items():
        xl, yl = limits(meth)
        fig, ax = plt.subplots(figsize=(pw + 0.8, min(7.0, max(2.6, pw * (yl[1] - yl[0]) / (xl[1] - xl[0]))) + 1.3))
        one(ax, meth, d)
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        fig.suptitle(title, fontsize=10)
        fig.tight_layout()
        path = out / f'aggregators_2d_{name}_{meth.lower().replace("-", "")}.png'
        fig.savefig(path, dpi=160)
        plt.close(fig)
    n = len(results)
    cols = 3
    rows = math.ceil(n / cols)
    fig, axs = plt.subplots(rows, cols, figsize=(cols * (pw + 0.4), rows * (ph + 0.9) + 0.8), squeeze=False)
    for ax, (meth, d) in zip(axs.flat, results.items()):
        one(ax, meth, d)
    for ax in list(axs.flat)[n:]:
        ax.axis('off')
    fig.suptitle(title + '\nshaded: PGA between its basis vectors w, AMTL between its aligned vectors '
                 'ghat, UPGrad the dual cone (projections pi(g) dashed); dotted: boundaries'
                 + ('' if groups is None else f'; PGA rank {PGA_RANK}'), fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = out / f'aggregators_2d_{name}_per_method.png'
    fig.savefig(path, dpi=160)
    plt.close(fig)
    log.info('  per-method plots: %s and one file per method', path)


def cluster_cases() -> dict:
    """Case 3: 4 noisy copies of g1 and of g2 (cases 1 and 2), noise N(0, sigma^2) per coordinate,
    sigma 1 and 0.5; one fixed standard-normal draw (NOISE_SEED) scaled by sigma, so the two sigmas
    share the noise pattern."""
    z = torch.randn(8, 2, generator=torch.Generator().manual_seed(NOISE_SEED), dtype=torch.float64)
    out = {}
    for base in ('case1', 'case2'):
        g = torch.tensor(CASES[base][1], dtype=torch.float64)
        for sigma in (1.0, 0.5):
            grads = [g[0] + sigma * z[i] for i in range(4)] + [g[1] + sigma * z[4 + i] for i in range(4)]
            name = f'case3_{base}_sigma{sigma:g}'
            title = (f'Case 3 (from {base}: g1 = [{float(g[0][0]):g}, {float(g[0][1]):g}], g2 = [{float(g[1][0]):g}, '
                     f'{float(g[1][1]):g}]): 4 + 4 noisy copies, noise N(0, {sigma:g}$^2$)')
            out[name] = (title, [(float(v[0]), float(v[1])) for v in grads], [0] * 4 + [1] * 4)
    return out


def main() -> None:
    """Run the built-in cases (or --case), plot each, and write the vectors and weights to a CSV."""
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--case', nargs='+', metavar=('NAME', 'X,Y'),
                    help='a custom case: a name, then the gradients as "x,y" (2 or more)')
    ap.add_argument('--methods', nargs='+', default=list(COLORS), choices=list(COLORS))
    ap.add_argument('--out', type=Path, default=ROOT / 'l2f' / 'docs' / 'results' / 'aggregators_2d')
    ap.add_argument('--pga-rank', type=int, default=PGA_RANK,
                    help=f'number of principal directions T for SVD-PGA and OS-NMF-PGA (default {PGA_RANK})')
    ap.add_argument('--no-legend-title', action='store_true', help="leave out the 'method: ...' line above the legend")
    a = ap.parse_args()
    globals()['PGA_RANK'] = a.pga_rank
    globals()['NO_LEGEND_TITLE'] = a.no_legend_title
    a.out.mkdir(parents=True, exist_ok=True)
    if a.case:
        if len(a.case) < 3:
            ap.error('--case needs a name and at least two gradients')
        cases = {a.case[0]: (f'{a.case[0]}: ' + ', '.join(f'g{i + 1} = [{v}]' for i, v in enumerate(a.case[1:])),
                             [parse_vec(v) for v in a.case[1:]])}
    else:
        cases = {k: (t, g, None) for k, (t, g) in CASES.items()}
        cases.update(cluster_cases())
    if a.case:
        cases = {k: (t, g, None) for k, (t, g) in cases.items()}
    rows = []
    for name, (title, grads, groups) in cases.items():
        run_case(name, title, grads, a.methods, a.out, rows, groups)
        plot_bases(name, title, torch.tensor(grads, dtype=torch.float32), a.out, groups=groups)
        plot_bases(name, title, torch.tensor(grads, dtype=torch.float32), a.out, unit=False, groups=groups)
    path = run_log.csv_path('aggregators', script=__file__, when=STARTED_AT)
    run_log.write_csv(path, ['case', 'method', 'x', 'y', 'norm', 'coefficients'], rows, script=__file__,
                      generated_at=datetime.now().astimezone())
    log.info('vectors and coefficients: %s', path)


if __name__ == '__main__':
    main()
