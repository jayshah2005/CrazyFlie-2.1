"""Check the math inside the documentation's widgets against trusted references.

The widgets (documentation/assets/widgets/*.js) compute what the pages explain. This tool runs
their JavaScript with Node and compares:
  - aggregator-playground: every aggregator (the 10 of l2f/py/moo.py and TorchJD's 13 others) on
    random 2- and 3-objective cases in the plane, against TorchJD (the library train.py uses,
    all-ones preference vectors as in l2f/py/moo.py), with TorchJD's random choices fixed.
    Skipped if torchjd does not import; CAGrad and Nash-MTL also need cvxpy, clarabel and ecos.
  - crash-incentive: the discounted return of a perfect waypoint leg, against the table in
    l2f/docs/reward_studies.md section 4 (squared, Huber 0.2, progress 20; weight 40, time 0.5).
  - seed-compare: the exact Mann-Whitney p value, against scipy (skipped without scipy).

Usage (from the repository root): python3 documentation/tools/check_widgets.py
Needs node on the PATH.
"""
import json
import shutil
import warnings
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

DOCS = Path(__file__).resolve().parents[1]
ROOT = DOCS.parent
sys.path.insert(0, str(ROOT))  # run_log
import run_log  # noqa: E402

log = run_log.setup(__file__)
warnings.filterwarnings('ignore', module='cvxpy')  # Nash-MTL's ECOS problem warns on every case
warnings.filterwarnings('ignore', message='.*(DPP|inaccurate).*')

HARNESS = r"""
global.window = global;
const fs = require('fs');
const load = (f) => { eval(fs.readFileSync(f, 'utf8')); };
const dir = process.argv[2];
load(dir + '/widgets-core.js');
for (const f of ['aggregators.js', 'crash_incentive.js', 'seeds.js']) load(dir + '/widgets/' + f);
const W = window.DocWidgets;
const input = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
// fixed "random" draws, the same ones the Python side feeds TorchJD (U for GradDrop, Z for Random)
const opts = () => { let i = 0, k = 0; const r = () => input.U[i++ % input.U.length]; r.normal = () => input.Z[k++ % input.Z.length]; return { order: (i, l) => l, rand: r }; };
const out = { agg: input.agg.map((G) => Object.fromEntries(Object.keys(W.aggregate).map((k) => [k, W.aggregate[k](G, opts())]))),
  leg: input.leg.map((p) => W.legCost(p).G0),
  mw: input.mw.map(([a, b]) => W.stats.mannWhitney(a, b).p) };
console.log(JSON.stringify(out));
"""

# l2f/docs/reward_studies.md, section 4: "Perfect flight of one waypoint leg ..."
LEG_TABLE = {('squared', 0.5): -122, ('squared', 1.0): -612, ('squared', 1.5): -1652, ('squared', 3.0): -9200,
             ('huber', 0.5): -92, ('huber', 1.0): -273, ('huber', 1.5): -514, ('huber', 3.0): -1461,
             ('progress', 0.5): -32, ('progress', 1.0): -41, ('progress', 1.5): -43, ('progress', 3.0): -33}

U_DRAWS = [0.3, 0.7]          # GradDrop's uniform draw per coordinate
Z_DRAWS = [0.4, -1.1, 0.25]   # Random's normal draw per objective


def torchjd_cases(cases):
    """TorchJD's aggregated vector for every case and method (None where TorchJD has no answer),
    or None without torchjd. Random choices are fixed: torch.randperm returns 0..n-1 (the widget's
    fixed visiting order), torch.rand returns U_DRAWS and torch.randn Z_DRAWS."""
    try:
        import torch
        from torchjd import aggregation as A
    except Exception as e:  # noqa: BLE001
        log.warning('torchjd not importable (%s): aggregator check skipped', e)
        return None
    try:  # TorchJD's dual-cone QP adds reg_eps = 1e-4 to the normalized Gram matrix; near 0 it is exact
        from torchjd._linalg._dual_cone import QuadprogProjector
        exact = QuadprogProjector(norm_eps=1e-12, reg_eps=1e-12)
    except Exception:  # noqa: BLE001 - private API; fall back to the default projector
        exact = None
    real = torch.randperm, torch.rand, torch.randn
    torch.randperm = lambda n, **k: torch.arange(n)
    torch.rand = lambda *shape, **k: torch.tensor(U_DRAWS[:int(torch.Size(shape[0] if len(shape) == 1 and not isinstance(shape[0], int) else shape).numel())], **k)
    torch.randn = lambda *shape, **k: torch.tensor(Z_DRAWS[:int(torch.Size(shape[0] if len(shape) == 1 and not isinstance(shape[0], int) else shape).numel())], **k)
    optional = {}
    for name, make in (('cagrad', lambda m: A.CAGrad(c=0.5)), ('nash_mtl', lambda m: A.NashMTL(n_tasks=m)),
                       ('fairgrad', lambda m: A.FairGrad(alpha=1.0))):
        try:
            make(2)
            optional[name] = make
        except ImportError as e:
            log.warning('%s needs optional packages (%s): not checked', name, e)

    def weighted(weighting):
        return lambda J: weighting(J @ J.T) @ J  # MoDo and SDMGrad take a matrix; here the Gram matrix of one batch

    out, unsolved = [], {}
    try:
        for G in cases:
            J = torch.tensor(G, dtype=torch.float64)
            m = J.shape[0]
            ones = torch.ones(m, dtype=torch.float64)
            proj = exact if (exact is not None and m == 2) else None  # 3 gradients in a plane: singular Gram, keep the default
            aggs = {'sum': A.Sum(), 'mean': A.Mean(), 'mgda': A.MGDA(), 'pcgrad': A.PCGrad(),
                    'upgrad': A.UPGrad(pref_vector=ones, projector=proj), 'dualproj': A.DualProj(pref_vector=ones, projector=proj),
                    'aligned_mtl': A.AlignedMTL(pref_vector=ones), 'svd_pga': A.SVDPGA(), 'osnmf_pga': A.OSNMFPGA(),
                    'config': A.ConFIG(), 'gradvac': A.GradVac(), 'graddrop': A.GradDrop(), 'random': A.Random(),
                    'excess_mtl': A.ExcessMTL(), 'pcd': A.PCD(), 'modo': weighted(A.MoDoWeighting()),
                    'sdmgrad': weighted(A.SDMGradWeighting())}
            if m == 2:
                aggs['imtlg'] = A.IMTLG()  # 3 gradients in a plane: pinv of a singular Gram, see exact_cases
            if m >= 3:
                aggs['krum'] = A.Krum(n_byzantine=0)
                aggs['trimmed_mean'] = A.TrimmedMean(trim_number=1)
            for name, make in optional.items():
                aggs[name] = make(m)
            row = {}
            for k, a in aggs.items():
                try:
                    v = a(J)
                    row[k] = v.tolist() if torch.isfinite(v).all() else None
                except Exception:  # noqa: BLE001 - a solver that fails has no answer to compare with
                    row[k] = None
            M = (J @ J.T).numpy()
            for k, check in (('nash_mtl', lambda w: w * (M @ w)), ('fairgrad', lambda w: M @ w - 1 / w)):
                # Nash-MTL solves w_i (M w)_i = const (1 before the norm clip), FairGrad (alpha 1) M w = 1 / w.
                # ECOS and least_squares can stop at a point that does not solve it (strongly opposed
                # gradients); such an answer is not a reference.
                if k not in aggs or row[k] is None:
                    continue
                try:
                    w = aggs[k].weighting(J).numpy() if k == 'nash_mtl' else aggs[k].gramian_weighting(J @ J.T).numpy()
                    r = check(w)
                    bad = (np.ptp(r) > 1e-3 * abs(r.mean()) or r.mean() <= 0) if k == 'nash_mtl' else np.abs(r).max() > 1e-6 * np.abs(M @ w).max()
                except Exception:  # noqa: BLE001
                    bad = True
                if bad:
                    row[k] = None
                    unsolved[k] = unsolved.get(k, 0) + 1
            out.append(row)
    finally:
        torch.randperm, torch.rand, torch.randn = real
    for k, n in unsolved.items():
        log.info('%s: TorchJD\'s solver did not solve its equation in %d of %d cases; those are not compared', k, n, len(cases))
    return out


def exact_cases(cases):
    """UPGrad and DualProj solved exactly with scipy (SLSQP), and IMTL-G with a pseudo-inverse that
    ignores rounding-level eigenvalues, for the 3-objective cases where TorchJD's answer is not exact
    (3 gradients in a plane: a singular Gram matrix, which TorchJD regularizes or inverts as is)."""
    try:
        from scipy.optimize import minimize
    except ImportError:
        return None

    def proj(v, G):
        r = minimize(lambda x: ((x - v) ** 2).sum(), np.zeros(2), jac=lambda x: 2 * (x - v),
                     constraints=[{'type': 'ineq', 'fun': lambda x: G @ x, 'jac': lambda x: G}], method='SLSQP',
                     options={'ftol': 1e-14, 'maxiter': 500})
        return r.x

    def imtlg(G):
        M = G @ G.T
        v = np.linalg.pinv(M, rcond=1e-10, hermitian=True) @ np.sqrt(np.diag(M))
        return (v / v.sum()) @ G if abs(v.sum()) >= 1e-12 else np.zeros(2)

    out = []
    for G in cases:
        G = np.array(G)
        out.append({'upgrad': sum(proj(g, G) for g in G).tolist(), 'dualproj': proj(G.sum(0), G).tolist(),
                    'imtlg': imtlg(G).tolist()})
    return out


# Tolerances (error relative to the gradients' size): exact formulas 1e-6; iterative solvers looser.
TOL = {'cagrad': 1e-4, 'nash_mtl': 1e-4, 'fairgrad': 1e-4}


def main():
    node = shutil.which('node')
    if not node:
        log.error('node is not on the PATH')
        sys.exit(1)
    rng = np.random.default_rng(1)
    cases = [rng.normal(size=(m, 2)).tolist() for m in (2, 3) for _ in range(150)]
    cases += [[[1.6, 0.3], [-0.26, 0.05]], [[1.2, 0.0], [0.0, 0.8]], [[1.0, 0.0], [-1.0, 0.01]]]
    legs = [{'D': d, 'shape': s, 'cap': 0.2, 'wPos': 40, 'wTime': 0.5, 'K': 20, 'gamma': 0.99} for (s, d) in LEG_TABLE]
    mw = [(rng.normal(size=8).round(3).tolist(), (rng.normal(size=8) + shift).round(3).tolist()) for shift in (0, 0.5, 1, 2)]
    with tempfile.TemporaryDirectory() as tmp:
        harness, data = Path(tmp) / 'harness.js', Path(tmp) / 'in.json'
        harness.write_text(HARNESS)
        data.write_text(json.dumps({'agg': cases, 'leg': legs, 'mw': mw, 'U': U_DRAWS, 'Z': Z_DRAWS}))
        res = subprocess.run([node, str(harness), str(DOCS / 'assets'), str(data)], capture_output=True, text=True)
    if res.returncode:
        log.error('node failed:\n%s', res.stderr)
        sys.exit(1)
    js = json.loads(res.stdout)
    failures = 0

    ref = torchjd_cases(cases)
    exact = exact_cases(cases)
    if ref is not None:
        # Reference: TorchJD, except for UPGrad, DualProj and IMTL-G with 3 gradients in a plane
        # (TorchJD regularizes or inverts the singular Gram matrix, which can leave its answer
        # slightly off): there the exact solution above. Where TorchJD has no answer the widget must
        # have none either, except for Nash-MTL and FairGrad: there TorchJD's solver can fail where
        # the widget's Newton solver finds the root.
        worst, missing = {}, {}
        for i, (G, got, want) in enumerate(zip(cases, js['agg'], ref)):
            size = np.mean([np.linalg.norm(g) for g in G])
            for k, w in want.items():
                src = 'torchjd'
                if exact is not None and k in ('upgrad', 'dualproj', 'imtlg') and len(G) == 3:
                    w, src = exact[i][k], 'exact'
                key = (k, len(G), src)
                worst.setdefault(key, 0.0)
                if w is None or got.get(k) is None:
                    if w is not None:  # TorchJD answered, the widget did not: always a failure
                        missing[key] = missing.get(key, 0) + 1
                    elif got.get(k) is not None and k not in ('nash_mtl', 'fairgrad'):
                        missing[key] = missing.get(key, 0) + 1
                    continue
                g, w = np.array(got[k]), np.array(w)
                worst[key] = max(worst[key], np.linalg.norm(g - w) / max(np.linalg.norm(w), size))
        for (k, m, src), err in sorted(worst.items()):
            tol = TOL.get(k, 1e-6 if src == 'torchjd' else 1e-5)
            miss = missing.get((k, m, src), 0)
            ok = err <= tol and miss == 0
            failures += not ok
            note = f', {miss} case(s) answered by only one side' if miss else ''
            log.info('aggregator %-12s %d objectives: worst error %.2e against %s%s %s', k, m, err, src, note,
                     'ok' if ok else f'FAIL (> {tol:g})')
        not_checked = sorted(set(js['agg'][0]) - {k for (k, _, _) in worst})
        if not_checked:
            log.warning('not checked against TorchJD: %s', ', '.join(not_checked))

    for (shape, d), got in zip(LEG_TABLE, js['leg']):
        want = LEG_TABLE[(shape, d)]
        ok = abs(got - want) <= max(3, 0.03 * abs(want))
        failures += not ok
        log.info('leg %-8s %.1f m: widget %8.1f, reward_studies.md %6d %s', shape, d, got, want, 'ok' if ok else 'FAIL')

    try:
        from scipy.stats import mannwhitneyu
        for (a, b), got in zip(mw, js['mw']):
            want = mannwhitneyu(a, b, alternative='two-sided', method='exact').pvalue
            ok = abs(got - want) < 1e-9
            failures += not ok
            log.info('Mann-Whitney p: widget %.6f, scipy %.6f %s', got, want, 'ok' if ok else 'FAIL')
    except ImportError:
        log.warning('scipy not installed: Mann-Whitney check skipped')

    if failures:
        log.error('%d check(s) failed', failures)
        sys.exit(1)
    log.info('all widget checks passed')


if __name__ == '__main__':
    main()
