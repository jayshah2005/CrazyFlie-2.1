/* Widget "aggregator-playground": drag two or three objective gradients in the plane and see the
 * update every TorchJD aggregator builds from them (09-moo.md).
 *
 * Notation: g_1..g_m are the objective gradients (the rows of the Jacobian J), M = J J^T their Gram
 * matrix (M_ij = g_i . g_j), d the update. Most aggregators compute weights w from M and return
 * d = J^T w = sum_i w_i g_i. The formulas follow TorchJD (the library l2f/py/moo.py uses), with
 * all-ones preference vectors as in moo.py and TorchJD's default settings otherwise:
 *
 *   Used in this project (moo.py --agg ...)
 *   sum        w = 1                                   mean   w = 1/m
 *   PCGrad     each g_i loses its component along every g_j it conflicts with (g_i . g_j < 0), in a
 *              random order of j; the results are summed
 *   MGDA       Frank-Wolfe for the shortest vector of the convex hull of the g_i (eps 1e-3, 100 steps)
 *   UPGrad     d = sum_i proj_C(g_i), C = {x : g_j . x >= 0 for all j} (the dual cone), solved
 *              exactly in the plane (TorchJD's QP adds 1e-4 regularization)
 *   DualProj   d = proj_C(sum_i g_i)
 *   Aligned-MTL w = sqrt(lambda_min) V Lambda^-1/2 V^T 1, from M = V Lambda V^T
 *   SVD-PGA    w = mean_k o_k v_k / sqrt(lambda_k), each eigenvector v_k flipped (o_k = +-1) so most of
 *              its squared mass is positive
 *   OS-NMF-PGA J^T ~ W H with orthonormal W and non-negative H (30 alternating steps from the SVD-PGA
 *              basis); w averages the columns of W
 *   CAGrad     c = 0.5: w = 1/m + (c ||g0|| / ||J^T u||) u, u minimizing g0 . J^T u + c ||g0|| ||J^T u||
 *              over the simplex, g0 = mean gradient (on M / trace M)
 *   Other TorchJD aggregators
 *   IMTL-G     w = M^+ diag(M)^(1/2), normalized to sum 1
 *   ConFIG     d = (sum_i g_i . u) u with u the unit vector of pinv(U) 1, U = rows g_i / ||g_i||
 *   Nash-MTL   w > 0 with w_i (M w)_i = 1, then ||d|| clipped to 1 (max_norm)
 *   FairGrad   alpha = 1: w >= 0 with M w = w^(-1/alpha)
 *   GradVac    PCGrad toward target cosines phi_hat (first call: phi_hat = 0, which is PCGrad)
 *   GradDrop   per coordinate, keep only the gradients of one sign, the sign drawn with probability
 *              P = (1 + sum_i g_ij / sum_i |g_ij|) / 2
 *   Random     w = softmax(z), z ~ N(0, I)
 *   Krum       (n_byzantine 0) the gradient with the smallest squared distance to its m-2 nearest
 *              others; needs m >= 3
 *   Trimmed mean (trim 1) per coordinate, drop the largest and smallest value, average; needs m >= 3
 *   ExcessMTL  first call: w = softmax(sum_j g_ij^2 / sqrt(g_ij^2 + 1e-7))
 *   PCD        tau = 0.02: closest d to the normalized g_1 with every normalized g_j . d >= tau,
 *              rescaled to ||g_1||
 *   MoDo       first call: w = proj_simplex(1/m - gamma (M + rho I) 1/m), gamma = 0.1, rho = 0.1
 *   SDMGrad    first call: 20 momentum steps of projected gradient on the simplex, lambda = 0.3
 *
 * Stateful aggregators (GradVac, Nash-MTL, ExcessMTL, PCD, MoDo, SDMGrad) are shown at their first
 * call from a fresh state. DocWidgets.aggregate (exported below) is what tools/check_widgets.py
 * checks against TorchJD.
 */
(function () {
  'use strict';
  const W = window.DocWidgets;
  const { dot, add, scale, norm, symEig } = W;
  const EPS = 1e-12;
  const F64 = 2.220446049250313e-16;

  // ---------------------------------------------------------------- small linear algebra
  const zeros = (n) => Array(n).fill(0);
  const sumv = (v) => v.reduce((s, x) => s + x, 0);
  const gram = (G) => G.map((a) => G.map((b) => dot(a, b)));
  const combine = (G, w) => G.reduce((d, g, i) => add(d, scale(g, w[i])), G[0].map(() => 0));
  const matVec = (M, v) => M.map((r) => dot(r, v));
  const T = (A) => A[0].map((_, j) => A.map((r) => r[j]));
  const matMul = (A, B) => A.map((r) => B[0].map((_, j) => r.reduce((s, x, k) => s + x * B[k][j], 0)));
  const trace = (M) => M.reduce((s, r, i) => s + r[i], 0);
  const softmax = (z) => { const mx = Math.max(...z); const e = z.map((x) => Math.exp(x - mx)); const s = sumv(e); return e.map((x) => x / s); };
  /** Pseudo-inverse of a symmetric matrix, dropping eigenvalues below rtol times the largest. */
  function pinvSym(M, rtol) {
    const { values, vectors } = symEig(M);
    const n = M.length, out = M.map(() => zeros(n));
    const top = Math.max(...values.map(Math.abs));
    values.forEach((l, k) => {
      if (!(Math.abs(l) > rtol * top)) return;
      const v = vectors[k];
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) out[i][j] += (v[i] * v[j]) / l;
    });
    return out;
  }
  /** Solve A x = b for a small square matrix (Gaussian elimination with pivoting); null if singular. */
  function solve(A, b) {
    const n = b.length, M = A.map((r, i) => [...r, b[i]]);
    for (let c = 0; c < n; c++) {
      let p = c;
      for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      if (Math.abs(M[p][c]) < 1e-300) return null;
      [M[c], M[p]] = [M[p], M[c]];
      for (let r = 0; r < n; r++) {
        if (r === c) continue;
        const f = M[r][c] / M[c][c];
        for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
      }
    }
    return M.map((r, i) => r[n] / r[i]);
  }
  /** Euclidean projection onto the probability simplex (TorchJD's project_onto_simplex). */
  function projSimplex(y) {
    const m = y.length, s = y.slice().sort((a, b) => b - a);
    let tmax = (sumv(y) - 1) / m, acc = 0;
    for (let i = 0; i < m - 1; i++) {
      acc += s[i];
      const t = (acc - 1) / (i + 1);
      if (t > s[i + 1]) { tmax = t; break; }
    }
    return y.map((x) => Math.max(0, x - tmax));
  }
  /** Minimum of a convex function on the simplex of 1-3 weights (nested golden-section search). */
  function simplexMin(f, m) {
    const golden = (g, lo, hi) => {
      const r = (Math.sqrt(5) - 1) / 2;
      let a = lo, b = hi, x1 = b - r * (b - a), x2 = a + r * (b - a), f1 = g(x1), f2 = g(x2);
      for (let it = 0; it < 90 && b - a > 1e-13; it++) {
        if (f1 <= f2) { b = x2; x2 = x1; f2 = f1; x1 = b - r * (b - a); f1 = g(x1); } else { a = x1; x1 = x2; f1 = f2; x2 = a + r * (b - a); f2 = g(x2); }
      }
      const x = (a + b) / 2, ends = [[lo, g(lo)], [hi, g(hi)], [x, g(x)]];
      return ends.reduce((p, q) => (q[1] < p[1] ? q : p))[0];
    };
    if (m === 1) return [1];
    if (m === 2) { const t = golden((t) => f([t, 1 - t]), 0, 1); return [t, 1 - t]; }
    const inner = (a) => golden((b) => f([a, b * (1 - a), (1 - b) * (1 - a)]), 0, 1);
    const a = golden((a) => { const b = inner(a); return f([a, b * (1 - a), (1 - b) * (1 - a)]); }, 0, 1);
    const b = inner(a);
    return [a, b * (1 - a), (1 - b) * (1 - a)];
  }
  /** Projection of v onto the dual cone {x : g . x >= 0 for every g in G}, in the plane. */
  function projCone(v, G) {
    const feasible = (x) => G.every((g) => dot(g, x) >= -1e-10 * norm(g) * (norm(x) + 1));
    if (feasible(v)) return v.slice();
    let best = v.map(() => 0), bestD = norm(v);
    for (const g of G) {
      const gg = dot(g, g);
      if (gg < EPS) continue;
      const x = add(v, scale(g, -dot(g, v) / gg));
      const dist = norm(add(x, scale(v, -1)));
      if (feasible(x) && dist < bestD) { best = x; bestD = dist; }
    }
    return best;
  }
  const res = (G, w) => ({ d: combine(G, w), w });
  const none = (note) => ({ d: null, w: null, note });

  // ---------------------------------------------------------------- the aggregators
  function pcgrad(G, o) {
    const M = gram(G), m = G.length, w = zeros(m);
    for (let i = 0; i < m; i++) {
      const c = zeros(m); c[i] = 1;
      for (const j of o.order(i, [...Array(m).keys()])) {
        if (j === i) continue;
        const p = dot(M[j], c);
        if (p < 0) c[j] -= p / M[j][j];
      }
      c.forEach((x, k) => { w[k] += x; });
    }
    return res(G, w);
  }
  function gradvac(G, o) {
    const M = gram(G), m = G.length, eps = 1e-8, hat = o.phiHat ?? 0;
    const C = M.map((_, i) => M.map((__, j) => (i === j ? 1 : 0)));
    for (let i = 0; i < m; i++) {
      let cG = matVec(T(M), C[i]);
      const others = [...Array(m).keys()].filter((j) => j !== i);
      for (const j of o.order(i, others)) {
        const ni = Math.sqrt(Math.max(0, dot(cG, C[i]))), nj = Math.sqrt(Math.max(0, M[j][j]));
        const phi = cG[j] / (ni * nj + eps);
        if (phi < hat) {
          const s1 = Math.sqrt(Math.max(0, 1 - phi * phi)), s2 = Math.sqrt(Math.max(0, 1 - hat * hat));
          const wij = (ni * (hat * s1 - phi * s2)) / (nj * s2 + eps);
          C[i][j] += wij;
          cG = add(cG, scale(M[j], wij));
        }
      }
    }
    return res(G, T(C).map(sumv));
  }
  function mgda(G) {
    const M = gram(G), m = G.length;
    let a = zeros(m).map(() => 1 / m);
    for (let it = 0; it < 100; it++) {
      const Ma = matVec(M, a);
      let t = 0;
      for (let i = 1; i < m; i++) if (Ma[i] < Ma[t]) t = i;
      const A = Ma[t], B = dot(a, Ma), C = M[t][t];
      const gma = C <= A ? 1 : B <= A ? 0 : (B - A) / (B + C - 2 * A);
      a = a.map((x, i) => (1 - gma) * x + (i === t ? gma : 0));
      if (gma < 1e-3) break;
    }
    return res(G, a);
  }
  function alignedMtl(G) {
    const { values, vectors } = symEig(gram(G));
    const tol = Math.max(...values) * G.length * F64;
    const keep = values.map((l, k) => k).filter((k) => values[k] > tol);
    if (!keep.length) return res(G, zeros(G.length).map(() => 1));
    const lmin = values[keep[keep.length - 1]];
    const w = zeros(G.length);
    for (const k of keep) {
      const v = vectors[k];
      const proj = sumv(v) / Math.sqrt(values[k]);
      for (let i = 0; i < w.length; i++) w[i] += Math.sqrt(lmin) * v[i] * proj;
    }
    return res(G, w);
  }
  const orient = (v) => {
    const pos = v.reduce((s, x) => s + (x > 0 ? x * x : 0), 0), neg = v.reduce((s, x) => s + (x < 0 ? x * x : 0), 0);
    return neg > pos ? scale(v, -1) : v;
  };
  /** PGA's starting basis on the normalized Gram matrix: weights B (m x t) and coordinates (t' x m). */
  function pgaBasis(g) {
    const { values, vectors } = symEig(g);
    const lam = values.map((l) => Math.max(0, l));
    if (!(lam[0] > 0)) return null;
    const pos = lam.map((l, k) => k).filter((k) => lam[k] > 1e-10 * lam[0]);
    if (!pos.length) return null;
    return {
      B: T(pos.map((k) => orient(vectors[k]).map((x) => x / Math.sqrt(lam[k])))),
      coords: pos.map((k) => vectors[k].map((x) => x * Math.sqrt(lam[k]))),
    };
  }
  function normalized(G) {
    const M = gram(G), sc = Math.max(...M.map((r, i) => r[i]));
    return { g: sc > 0 ? M.map((r) => r.map((x) => x / sc)) : M, sc };
  }
  function svdPga(G) {
    const { g, sc } = normalized(G);
    const b = sc > 0 ? pgaBasis(g) : null;
    if (!b) return res(G, zeros(G.length));
    return res(G, b.B.map((r) => sumv(r) / r.length / Math.sqrt(sc)));
  }
  /** U V^T of the reduced SVD of A (p x t, p >= t), from the eigenvectors of A^T A. */
  function polar(A) {
    const p = A.length, t = A[0].length;
    const { values, vectors } = symEig(matMul(T(A), A));
    const smax = Math.sqrt(Math.max(0, values[0]));
    const us = [];
    vectors.forEach((v, k) => {
      const s = Math.sqrt(Math.max(0, values[k]));
      us.push(s > 1e-12 * smax && s > 0 ? scale(matVec(A, v), 1 / s) : null);
    });
    for (let k = 0; k < t; k++) {
      if (us[k]) continue; // complete with an orthonormal vector (the SVD leaves this choice open)
      for (let e = 0; e < p; e++) {
        let u = zeros(p); u[e] = 1;
        for (const q of us) if (q) u = add(u, scale(q, -dot(q, u)));
        if (norm(u) > 1e-6) { us[k] = scale(u, 1 / norm(u)); break; }
      }
    }
    const out = A.map(() => zeros(t));
    vectors.forEach((v, k) => { for (let i = 0; i < p; i++) for (let j = 0; j < t; j++) out[i][j] += us[k][i] * v[j]; });
    return out;
  }
  function osnmfPga(G) {
    const { g, sc } = normalized(G);
    const b = sc > 0 ? pgaBasis(g) : null;
    if (!b) return res(G, zeros(G.length));
    let B = b.B;
    const coords = b.coords;
    const clamp0 = (A) => A.map((r) => r.map((x) => Math.max(0, x)));
    const loss = (Bw, H) => {
      const gb = matMul(g, Bw);
      let cross = 0;
      H.forEach((r, k) => r.forEach((x, i) => { cross += x * gb[i][k]; }));
      const Q = matMul(matMul(T(Bw), gb), H);
      let quad = 0;
      H.forEach((r, k) => r.forEach((x, i) => { quad += x * Q[k][i]; }));
      return 0.5 * (trace(g) - 2 * cross + quad);
    };
    const procrustes = (H) => {
      let S = matMul(matMul(H, g), T(H));
      S = S.map((r, i) => r.map((x, j) => 0.5 * (x + S[j][i])));
      const e = symEig(S); // decreasing
      const lo = e.values[e.values.length - 1], hi = e.values[0];
      if (lo <= 1e-10 * hi) {
        const P = polar(matMul(coords, T(H)));
        const cn = coords.map((r) => scale(r, 1 / sumv(r.map((x) => x * x))));
        return matMul(T(cn), P);
      }
      const inv = S.map(() => zeros(S.length));
      e.vectors.forEach((v, k) => { for (let i = 0; i < v.length; i++) for (let j = 0; j < v.length; j++) inv[i][j] += (v[i] * v[j]) / Math.sqrt(e.values[k]); });
      return matMul(T(H), inv);
    };
    const roundoff = 16 * F64 * trace(g);
    let H = clamp0(matMul(T(B), g));
    let prev = loss(B, H);
    for (let it = 0; it < 30; it++) {
      B = procrustes(H);
      const l = loss(B, H);
      H = clamp0(matMul(T(B), g));
      if (Math.abs(prev - l) <= 1e-9 * Math.abs(prev) + roundoff) break;
      prev = l;
    }
    return res(G, B.map((r) => sumv(r) / r.length / Math.sqrt(sc)));
  }
  function cagrad(G, o) {
    const c = o.c ?? 0.5, m = G.length, M = gram(G), tr = trace(M);
    if (!(tr >= 1e-4)) return res(G, zeros(m));
    const Gn = M.map((r) => r.map((x) => x / tr));
    const u0 = zeros(m).map(() => 1 / m);
    const lin = matVec(Gn, u0);
    const sqrtPhi = c * Math.sqrt(Math.max(0, dot(u0, lin)));
    const len = (u) => Math.sqrt(Math.max(0, dot(u, matVec(Gn, u))));
    const u = simplexMin((u) => dot(lin, u) + sqrtPhi * len(u), m);
    const gw = len(u);
    return res(G, gw >= 1e-4 ? u.map((x) => 1 / m + (sqrtPhi / gw) * x) : zeros(m));
  }
  function imtlg(G) {
    const M = gram(G);
    const v = matVec(pinvSym(M, 1e-10), M.map((r, i) => Math.sqrt(Math.max(0, r[i]))));
    const s = sumv(v);
    return res(G, Math.abs(s) < 1e-12 ? zeros(G.length) : v.map((x) => x / s));
  }
  function config(G) {
    const U = G.map((g) => { const n = norm(g); return n > 0 ? scale(g, 1 / n) : g.map(() => 0); });
    const UtU = matMul(T(U), U);
    const best = matVec(matMul(pinvSym(UtU, 1e-12), T(U)), U.map(() => 1));
    const unit = scale(best, 1 / Math.max(norm(best), 1e-12));
    return { d: scale(unit, sumv(G.map((g) => dot(g, unit)))), w: null };
  }
  /** Positive root of F(x) = M x - x^(-p) = 0 by damped Newton from x0; null if none is found. */
  function powerRoot(M, p, x0) {
    let x = x0.slice();
    const F = (x) => matVec(M, x).map((y, i) => y - Math.pow(x[i], -p));
    for (let it = 0; it < 200; it++) {
      const f = F(x), nf = norm(f);
      if (nf < 1e-13 * (1 + norm(matVec(M, x)))) return x;
      const J = M.map((r, i) => r.map((v, j) => v + (i === j ? p * Math.pow(x[i], -p - 1) : 0)));
      const step = solve(J, f);
      if (!step) return null;
      let t = 1, nx = null;
      while (t > 1e-12) {
        const cand = x.map((v, i) => v - t * step[i]);
        if (cand.every((v) => v > 0) && norm(F(cand)) < nf) { nx = cand; break; }
        t /= 2;
      }
      if (!nx) return null;
      x = nx;
    }
    return null;
  }
  function nashMtl(G) {
    const M = gram(G), m = G.length;
    // w_i (M w)_i = 1 for every i is M w = 1 / w, the power root with p = 1
    const w = powerRoot(M, 1, zeros(m).map(() => 1));
    if (!w) return none('no solution: needs gradients that can all improve together');
    const d = combine(G, w), n = norm(d);
    return n > 1 ? res(G, w.map((x) => x / n)) : res(G, w);
  }
  function fairgrad(G, o) {
    const a = o.alpha ?? 1, m = G.length;
    if (a === 0) return res(G, zeros(m).map(() => 1 / m));
    const w = powerRoot(gram(G), 1 / a, zeros(m).map(() => 1 / m));
    return w ? res(G, w) : none('no solution: needs gradients that can all improve together');
  }
  function graddrop(G, o) {
    const n = G[0].length, d = zeros(n);
    for (let j = 0; j < n; j++) {
      const S = sumv(G.map((g) => g[j])), A = sumv(G.map((g) => Math.abs(g[j])));
      if (!(A > 0)) continue;
      const P = 0.5 * (1 + S / A), U = o.rand();
      for (const g of G) if ((P > U && g[j] > 0) || (P < U && g[j] < 0)) d[j] += g[j];
    }
    return { d, w: null };
  }
  function random(G, o) { return res(G, softmax(G.map(() => o.rand.normal()))); }
  function krum(G) {
    const m = G.length;
    if (m < 3) return none('needs at least 3 objectives');
    const M = gram(G);
    const scores = M.map((r, i) => {
      const dist = r.map((x, j) => Math.max(0, M[i][i] + M[j][j] - 2 * x)).sort((a, b) => a - b);
      return sumv(dist.slice(1, m - 1));
    });
    let best = 0;
    scores.forEach((s, i) => { if (s < scores[best]) best = i; });
    return res(G, G.map((_, i) => (i === best ? 1 : 0)));
  }
  function trimmedMean(G) {
    const m = G.length;
    if (m < 3) return none('needs at least 3 objectives');
    const d = G[0].map((_, j) => { const col = G.map((g) => g[j]).sort((a, b) => a - b).slice(1, m - 1); return sumv(col) / col.length; });
    return { d, w: null };
  }
  function excessMtl(G) {
    const w = G.map((g) => sumv(g.map((x) => (x * x) / Math.sqrt(x * x + 1e-7))));
    return res(G, softmax(w.map((x) => x + Math.log(1 / G.length))));
  }
  /** PCD's quadratic program: Goldfarb-Idnani dual active set, a line-by-line port of TorchJD's _solve_qp. */
  function pcdQp(Gm, taus, depTol) {
    const m = Gm.length, weights = zeros(m); weights[0] = 1;
    if (m === 1) return weights;
    const maxIters = 10 * m;
    const Gs = Gm.slice(1).map((r) => r.slice(1));
    const b = taus.map((t, j) => t * Gs[j][j] - Gm[j + 1][0]);
    const mu = zeros(m - 1);
    const atol = 1e-9 * Math.max(Math.max(...Gm.map((r, i) => r[i])), Number.MIN_VALUE);
    let active = [], nIters = 0;
    while (nIters < maxIters) {
      const slacks = matVec(Gs, mu).map((x, j) => x - b[j]);
      active.forEach((j) => { slacks[j] = 0; });
      let p = 0;
      slacks.forEach((s, j) => { if (s < slacks[p]) p = j; });
      if (slacks[p] >= -atol) break;
      let slackP = slacks[p];
      while (nIters < maxIters) {
        nIters++;
        let r = [], z, k = -1, partial = Infinity;
        if (active.length) {
          r = solve(active.map((i) => active.map((j) => Gs[i][j])), active.map((i) => Gs[i][p]));
          z = Gs[p][p] - sumv(active.map((i, q) => Gs[p][i] * r[q]));
          const ratios = r.map((x, q) => (x > 0 ? mu[active[q]] / x : Infinity));
          k = 0; ratios.forEach((x, q) => { if (x < ratios[k]) k = q; });
          partial = ratios[k];
        } else z = Gs[p][p];
        const full = z > depTol * Gs[p][p] ? -slackP / z : Infinity;
        const step = Math.min(partial, full);
        if (step === Infinity) return weights;
        active.forEach((i, q) => { mu[i] -= step * r[q]; });
        mu[p] += step;
        if (full <= partial) { active.push(p); break; }
        mu[active[k]] = 0;
        active = active.filter((_, q) => q !== k);
        slackP = dot(Gs[p], mu) - b[p];
      }
    }
    mu.forEach((x, j) => { weights[j + 1] = Math.max(0, x); });
    return weights;
  }
  function pcd(G, o) {
    const tau = o.tau ?? 0.02, M = gram(G), m = G.length;
    const sq = M.map((r, i) => r[i]);
    const s = sq.map((x) => { const den = Math.sqrt(x + 1e-8); return den > 0 ? 1 / den : 0; });
    const prec = 10 * F64;
    if (!(sq[0] > 0)) return res(G, zeros(m));
    const Gn = M.map((r, i) => r.map((x, j) => x * s[i] * s[j]));
    const w = pcdQp(Gn, zeros(m - 1).map(() => tau), Math.max(1e-9, prec));
    const dn = dot(w, matVec(Gn, w));
    const mag = Math.pow(sumv(w.map((x, i) => Math.abs(x) * Math.sqrt(Gn[i][i]))), 2);
    return res(G, dn > prec * mag ? w.map((x, i) => x * s[i] * Math.sqrt(sq[0] / dn)) : zeros(m));
  }
  function modo(G, o) {
    const gamma = o.gamma ?? 0.1, rho = o.rho ?? 0.1, m = G.length;
    const l = zeros(m).map(() => 1 / m);
    const grad = matVec(gram(G), l).map((x, i) => x + rho * l[i]);
    return res(G, projSimplex(l.map((x, i) => x - gamma * grad[i])));
  }
  function sdmgrad(G) {
    const m = G.length, M = gram(G), lam = 0.3, lr = 10, mom = 0.5;
    let w = zeros(m).map(() => 1 / m);
    const wt = zeros(m).map(() => 1 / m);
    const sc = sumv(M.map((r, i) => Math.sqrt(Math.max(0, r[i])))) / m;
    const a = M.map((r) => r.map((x) => x / (sc * sc + 1e-8)));
    let vel = null;
    for (let it = 0; it < 20; it++) {
      const grad = matVec(a, w.map((x, i) => x + lam * wt[i]));
      vel = vel ? vel.map((v, i) => mom * v + grad[i]) : grad;
      w = projSimplex(w.map((x, i) => x - lr * vel[i]));
    }
    return res(G, w.map((x, i) => (x + lam * wt[i]) / (1 + lam)));
  }

  // key, label, function, group, flags (random: depends on a random draw; state: first call only)
  const METHODS = [
    ['sum', 'Sum (TD3)', (G) => res(G, G.map(() => 1)), 'project'],
    ['mean', 'Mean', (G) => res(G, G.map(() => 1 / G.length)), 'project'],
    ['upgrad', 'UPGrad', (G) => ({ d: G.map((g) => projCone(g, G)).reduce(add), w: null }), 'project'],
    ['dualproj', 'DualProj', (G) => ({ d: projCone(G.reduce(add), G), w: null }), 'project'],
    ['pcgrad', 'PCGrad', pcgrad, 'project', 'order'],
    ['mgda', 'MGDA', mgda, 'project'],
    ['aligned_mtl', 'Aligned-MTL', alignedMtl, 'project'],
    ['svd_pga', 'SVD-PGA', svdPga, 'project'],
    ['osnmf_pga', 'OS-NMF-PGA', osnmfPga, 'project'],
    ['cagrad', 'CAGrad', cagrad, 'project'],
    ['imtlg', 'IMTL-G', imtlg, 'other'],
    ['config', 'ConFIG', config, 'other'],
    ['nash_mtl', 'Nash-MTL', nashMtl, 'other', 'state'],
    ['fairgrad', 'FairGrad', fairgrad, 'other'],
    ['gradvac', 'GradVac', gradvac, 'other', 'state order'],
    ['graddrop', 'GradDrop', graddrop, 'other', 'random'],
    ['random', 'Random', random, 'other', 'random'],
    ['krum', 'Krum', krum, 'other'],
    ['trimmed_mean', 'Trimmed mean', trimmedMean, 'other'],
    ['excess_mtl', 'ExcessMTL', excessMtl, 'other', 'state'],
    ['pcd', 'PCD', pcd, 'other', 'state'],
    ['modo', 'MoDo', modo, 'other', 'state'],
    ['sdmgrad', 'SDMGrad', sdmgrad, 'other', 'state'],
  ];
  const BY_KEY = Object.fromEntries(METHODS.map((x) => [x[0], x]));
  const DEFAULT_OPTS = { order: (i, list) => list, rand: W.rng(7), c: 0.5, alpha: 1, tau: 0.02, phiHat: 0 };
  // DocWidgets.aggregate[key](G, opts) -> update d (null when undefined); fixed visiting order by default
  W.aggregate = Object.fromEntries(METHODS.map(([k, , fn]) => [k, (G, o) => fn(G, Object.assign({}, DEFAULT_OPTS, o)).d]));
  W.aggregateFull = Object.fromEntries(METHODS.map(([k, , fn]) => [k, (G, o) => fn(G, Object.assign({}, DEFAULT_OPTS, o))]));

  // ---------------------------------------------------------------- the widget
  // styles: 8 series colors, then the same colors dashed, then dotted
  const DASH = ['', '7 4', '2 3'];
  const styleOf = (i) => ({ color: W.color(i), dash: DASH[Math.floor(i / 8) % 3] });
  const swatchSvg = (st) => `<svg width="20" height="8" viewBox="0 0 20 8" style="vertical-align:middle;display:inline-block;width:20px;overflow:visible"><line x1="1" y1="4" x2="19" y2="4" style="stroke:${st.color};stroke-width:3;stroke-linecap:round${st.dash ? ';stroke-dasharray:' + st.dash : ''}"/></svg>`;

  const PRESETS = {
    opposed: { label: 'Big vs small, opposed (crash vs smoothing)', g: [[1.6, 0.3], [-0.26, 0.05]], names: ['crash', 'smoothing'] },
    aligned: { label: 'Aligned (no conflict)', g: [[1.2, 0.4], [0.9, 0.9]], names: ['g1', 'g2'] },
    orthogonal: { label: 'Orthogonal', g: [[1.2, 0], [0, 0.8]], names: ['g1', 'g2'] },
    equal: { label: 'Opposed, same size', g: [[1.0, 0.25], [-1.0, 0.25]], names: ['g1', 'g2'] },
    three: { label: 'Three groups', g: [[1.4, 0.2], [-0.3, 0.7], [0.5, -0.6]], names: ['safety', 'precision', 'efficiency'] },
  };

  W.register('aggregator-playground', (root, opts) => {
    W.header(root, 'Aggregator playground', 'Gray arrows: the objectives\' gradients g<sub>k</sub> (each points the way its objective improves). Drag the dots, or focus one and use the arrow keys. Colored arrows: the update d each checked aggregator builds. Green wedge: the <b>dual cone</b>, the updates that improve every objective at once.');
    let preset = opts.preset && PRESETS[opts.preset] ? opts.preset : 'opposed';
    let G = PRESETS[preset].g.map((v) => v.slice());
    let names = PRESETS[preset].names.slice();
    const shown = new Set(['sum', 'upgrad', 'dualproj', 'svd_pga', 'osnmf_pga', 'cagrad']);
    let unit = false, seed = 1;
    const par = { c: 0.5, alpha: 1, tau: 0.02, phiHat: 0 };

    const ctl = W.controls(root);
    W.select(ctl, { label: 'Start from', options: Object.entries(PRESETS).map(([k, p]) => [k, p.label]), value: preset, onChange: (v) => { preset = v; G = PRESETS[v].g.map((x) => x.slice()); names = PRESETS[v].names.slice(); draw(); } });
    const tools = W.h('div', { class: 'row', style: 'align-self:end' });
    W.checkbox(tools, { label: 'Directions only', value: unit, onChange: (v) => { unit = v; draw(); } });
    tools.append(W.h('button', { class: 'w-btn', type: 'button', title: 'New random draw for PCGrad\'s and GradVac\'s order (3 objectives), GradDrop and Random', onclick: () => { seed += 1; draw(); } }, 'Draw again 🎲'));
    ctl.append(tools);

    const pick = W.h('div', { class: 'agg-pick' });
    const boxes = {};
    const group = (title, key) => {
      const div = W.h('div', { class: 'checks' });
      div.append(W.h('span', { class: 'agg-group' }, title));
      METHODS.forEach(([k, label, , g, flags], i) => {
        if (g !== key) return;
        const cb = W.checkbox(div, { label: label + (flags && flags.includes('random') ? ' 🎲' : ''), value: shown.has(k), onChange: (v) => { if (v) shown.add(k); else shown.delete(k); draw(); } });
        cb.input.parentElement.querySelector('.swatch')?.remove();
        cb.input.insertAdjacentHTML('afterend', swatchSvg(styleOf(i)));
        boxes[k] = cb.input;
      });
      return div;
    };
    const setAll = (keys) => { shown.clear(); keys.forEach((k) => shown.add(k)); Object.entries(boxes).forEach(([k, b]) => { b.checked = shown.has(k); }); draw(); };
    const quick = W.h('div', { class: 'row' },
      W.h('button', { class: 'w-btn', type: 'button', onclick: () => setAll(METHODS.filter((x) => x[3] === 'project').map((x) => x[0])) }, 'This project\'s'),
      W.h('button', { class: 'w-btn', type: 'button', onclick: () => setAll(METHODS.map((x) => x[0])) }, 'All'),
      W.h('button', { class: 'w-btn', type: 'button', onclick: () => setAll(['sum']) }, 'Only Sum'));
    pick.append(group('In this project (moo.py)', 'project'), group('Other TorchJD aggregators', 'other'), quick);
    root.append(pick);

    const settings = W.h('details', { class: 'agg-settings' }, W.h('summary', {}, 'Aggregator settings'));
    const sctl = W.controls(settings);
    W.slider(sctl, { label: 'CAGrad c (radius of the ball around the mean gradient)', min: 0, max: 2, step: 0.05, value: par.c, onInput: (v) => { par.c = v; draw(); } });
    W.slider(sctl, { label: 'FairGrad α (1: proportional fairness)', min: 0.25, max: 5, step: 0.25, value: par.alpha, onInput: (v) => { par.alpha = v; draw(); } });
    W.slider(sctl, { label: 'PCD τ (share each secondary objective must get)', min: 0, max: 1, step: 0.01, value: par.tau, onInput: (v) => { par.tau = v; draw(); } });
    W.slider(sctl, { label: 'GradVac target cosine φ̂ (0 at its first call)', min: -1, max: 1, step: 0.05, value: par.phiHat, onInput: (v) => { par.phiHat = v; draw(); } });
    root.append(settings);

    const R = 2, S = 420;
    const toPx = (v) => [S / 2 + (v[0] / R) * (S / 2), S / 2 - (v[1] / R) * (S / 2)];
    const stage = W.h('div', { class: 'agg-stage' });
    const svg = W.svgEl('svg', { viewBox: `0 0 ${S} ${S}`, class: 'agg-plot', role: 'img', 'aria-label': 'Gradients and aggregated updates' });
    const table = W.h('div', { class: 'readout agg-readout' });
    stage.append(svg, table);
    root.append(stage);

    function arrow(parent, v, st, widthPx, label) {
      const [x, y] = toPx(v);
      const [ox, oy] = toPx([0, 0]);
      const len = Math.hypot(x - ox, y - oy);
      parent.append(W.svgEl('line', { x1: ox, y1: oy, x2: x, y2: y, style: `stroke:${st.color};stroke-width:${widthPx};stroke-linecap:round${st.dash ? ';stroke-dasharray:' + st.dash : ''}` }));
      if (len > 6) {
        const ux = (x - ox) / len, uy = (y - oy) / len, s = 7 + widthPx;
        const p = `${x},${y} ${x - s * ux - s * 0.45 * uy},${y - s * uy + s * 0.45 * ux} ${x - s * ux + s * 0.45 * uy},${y - s * uy - s * 0.45 * ux}`;
        parent.append(W.svgEl('polygon', { points: p, style: `fill:${st.color}` }));
      }
      if (label) { const t = W.svgEl('text', { x: x + 8, y: y - 8, class: 'lbl-ink' }); t.textContent = label; parent.append(t); }
    }
    function conePolygon() {
      let poly = [[-R, -R], [R, -R], [R, R], [-R, R]];
      for (const g of G) {
        if (norm(g) < EPS) continue;
        const out = [];
        for (let i = 0; i < poly.length; i++) {
          const a = poly[i], b = poly[(i + 1) % poly.length];
          const da = dot(g, a), db = dot(g, b);
          if (da >= 0) out.push(a);
          if ((da >= 0) !== (db >= 0)) { const t = da / (da - db); out.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]); }
        }
        poly = out;
        if (!poly.length) break;
      }
      return poly;
    }
    function runOpts() {
      const r = W.rng(seed);
      const order = (i, list) => {
        const a = list.slice();
        for (let k = a.length - 1; k > 0; k--) { const j = Math.floor(r() * (k + 1)); [a[k], a[j]] = [a[j], a[k]]; }
        return a;
      };
      return Object.assign({}, par, { order, rand: W.rng(seed * 7919) });
    }
    function draw() {
      svg.innerHTML = '';
      svg.append(W.svgEl('rect', { x: 0, y: 0, width: S, height: S, style: 'fill:var(--chart-surface)' }));
      for (let k = -R; k <= R; k += 0.5) {
        const [x] = toPx([k, 0]); const [, y] = toPx([0, k]);
        svg.append(W.svgEl('line', { x1: x, x2: x, y1: 0, y2: S, style: `stroke:var(--grid);stroke-width:${k === 0 ? 1.5 : 1}` }));
        svg.append(W.svgEl('line', { x1: 0, x2: S, y1: y, y2: y, style: `stroke:var(--grid);stroke-width:${k === 0 ? 1.5 : 1}` }));
      }
      const poly = conePolygon();
      if (poly.length > 2) svg.append(W.svgEl('polygon', { points: poly.map((p) => toPx(p).join(',')).join(' '), style: 'fill:var(--good);opacity:0.12' }));
      const results = [];
      const o = runOpts();
      METHODS.forEach(([k, label, fn, , flags], i) => {
        if (!shown.has(k)) return;
        let r;
        try { r = fn(G, Object.assign({}, o, { order: o.order, rand: o.rand })); } catch (e) { r = none('failed: ' + e.message); }
        const st = styleOf(i);
        results.push(Object.assign({ k, label, st, flags: flags || '' }, r));
        if (!r.d || !r.d.every(isFinite)) return;
        const n = norm(r.d);
        let v = unit && n > EPS ? scale(r.d, 1.6 / n) : r.d;
        if (norm(v) > R * 1.4) v = scale(v, (R * 1.4) / norm(v)); // keep huge updates on the plot
        arrow(svg, v, st, 2.5, '');
      });
      G.forEach((g, i) => {
        arrow(svg, g, { color: 'var(--ink-2)' }, 2, names[i] || `g${i + 1}`);
        const [x, y] = toPx(g);
        const hnd = W.svgEl('circle', { cx: x, cy: y, r: 9, tabindex: 0, style: 'fill:var(--ink-2);fill-opacity:0.25;stroke:var(--ink-2);stroke-width:1.5;cursor:grab', 'aria-label': `Gradient ${names[i] || i + 1}: arrow keys rotate and resize` });
        // capture on the svg: the handle itself is redrawn on every move
        hnd.addEventListener('pointerdown', (e) => { e.preventDefault(); svg.setPointerCapture(e.pointerId); dragging = i; });
        hnd.addEventListener('keydown', (e) => {
          const a = Math.atan2(g[1], g[0]), r = norm(g);
          const step = { ArrowLeft: [0.087, 0], ArrowRight: [-0.087, 0], ArrowUp: [0, 0.05], ArrowDown: [0, -0.05] }[e.key];
          if (!step) return;
          e.preventDefault();
          const nr = Math.min(1.9, Math.max(0.05, r + step[1])), na = a + step[0];
          G[i] = [nr * Math.cos(na), nr * Math.sin(na)];
          focusAfter = i; draw();
        });
        svg.append(hnd);
        if (focusAfter === i) { hnd.focus(); }
      });
      focusAfter = -1;
      renderTable(results);
    }
    let dragging = -1, focusAfter = -1;
    svg.addEventListener('pointermove', (e) => {
      if (dragging < 0) return;
      const pt = svg.createSVGPoint(); pt.x = e.clientX; pt.y = e.clientY;
      const loc = pt.matrixTransform(svg.getScreenCTM().inverse());
      let v = [((loc.x - S / 2) / (S / 2)) * R, (-(loc.y - S / 2) / (S / 2)) * R];
      const n = norm(v);
      if (n > 1.9) v = scale(v, 1.9 / n);
      G[dragging] = v;
      draw();
    });
    const stop = () => { dragging = -1; };
    svg.addEventListener('pointerup', stop);
    svg.addEventListener('pointercancel', stop);

    function weightsOf(r) {
      if (r.w) return r.w;
      if (!r.d || G.length !== 2) return null; // with 3 gradients in a plane the weights are not unique
      const M = gram(G);
      return solve(M, G.map((g) => dot(g, r.d)));
    }
    function renderTable(results) {
      const nm = (i) => names[i] || 'g' + (i + 1);
      const cos = (a, b) => dot(a, b) / (norm(a) * norm(b) + EPS);
      const pairs = [];
      for (let i = 0; i < G.length; i++) for (let j = i + 1; j < G.length; j++) pairs.push(`cos(${nm(i)}, ${nm(j)}) = <b>${W.fmt(cos(G[i], G[j]), 2)}</b>`);
      const head = '<th>Method</th><th>‖d‖</th>' + G.map((_, i) => `<th>g<sub>${i + 1}</sub>·d</th>`).join('') + '<th>weights w</th>';
      const rows = results.map((r) => {
        const sw = swatchSvg(r.st);
        const tag = r.flags.includes('random') ? ' 🎲' : r.flags.includes('state') ? ' <span title="stateful: shown at its first call">¹</span>' : '';
        if (!r.d || !r.d.every(isFinite)) return `<tr><td>${sw} ${r.label}${tag}</td><td colspan="${G.length + 2}" style="color:var(--ink-2)">${r.note || 'undefined here'}</td></tr>`;
        const effects = G.map((g) => {
          const e = dot(g, r.d);
          const zero = Math.abs(e) < 1e-9 * (norm(g) * norm(r.d) + 1); // rounding, not a real effect
          return `<td>${zero ? '0 ·' : W.fmt(e, 3)} ${zero ? '' : e < 0 ? '<span style="color:var(--bad)">✗</span>' : '<span style="color:var(--good)">✓</span>'}</td>`;
        }).join('');
        const w = weightsOf(r);
        return `<tr><td>${sw} ${r.label}${tag}</td><td>${W.fmt(norm(r.d), 3)}</td>${effects}<td>${w ? w.map((x) => W.fmt(x, 2)).join(' / ') : '–'}</td></tr>`;
      }).join('');
      table.innerHTML = `<div>${G.map((g, i) => `g<sub>${i + 1}</sub> = ${nm(i)}, ‖g<sub>${i + 1}</sub>‖ = <b>${W.fmt(norm(g), 2)}</b>`).join('; ')}. ${pairs.join(', ')}.</div>` +
        `<div class="table-wrap" style="margin-top:6px"><table><thead><tr>${head}</tr></thead><tbody>${rows || '<tr><td>Check an aggregator above.</td></tr>'}</tbody></table></div>` +
        '<div class="w-sub" style="margin-top:6px"><b>‖d‖</b>: length of the update. <b>g<sub>k</sub>·d</b>: how fast the update changes objective k, to first order: above 0 (✓) it improves it, below 0 (✗) it makes it worse. <b>w</b>: the weights with d = Σ w<sub>k</sub> g<sub>k</sub> (Sum: all 1); "–" when the method does not combine whole gradients (GradDrop, Trimmed mean, ConFIG) or the weights are not unique (3 gradients in a plane). cos: cosine between two gradients (below 0: they conflict). ¹ stateful, shown at its first call; 🎲 depends on a random draw. With Adam, mostly the direction of d matters, so compare angles more than lengths.</div>';
    }
    draw();
  });
})();
