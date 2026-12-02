/* Widget "network": the project's neural networks drawn the way papers draw them: one column of
 * neurons per layer, every connection of a dense layer as a thin line, large layers shortened
 * with a vertical ellipsis, the layer size and activation under each column (05-policy-io.md,
 * 09-moo.md). data-net chooses the drawing:
 *
 *   actor           25 inputs (variant E) -> 64 -> 64 -> 4 motor commands
 *   critic          31 privileged observations + 4 actions -> 64 -> 64 -> Q (data-heads="4": one
 *                   value per reward group)
 *   critic-designs  the three multi-objective critic designs: shared trunk with 4 heads, towers
 *                   (shared first layer), split (one network per group)
 *
 * Sizes come from l2f/py/networks.py and the simulator module's dimensions (obs_dim 25,
 * obs_dim_privileged 31, action_dim 4); parameter counts are weights plus biases.
 */
(function () {
  'use strict';
  const W = window.DocWidgets;
  const S = (tag, attrs, text) => { const e = W.svgEl(tag, attrs); if (text !== undefined) e.textContent = text; return e; };
  const GROUP_COLORS = { time: 'var(--series-1)', precision: 'var(--series-2)', efficiency: 'var(--series-3)', safety: 'var(--series-4)' };
  const GROUPS = ['time', 'precision', 'efficiency', 'safety'];

  /**
   * Place a column of slots. slots: [{color, label, group}] or {dots: true}; gaps between groups
   * (a change of `group`) add half a spacing. Returns [{x, y, slot}] for every slot.
   */
  function column(x, yc, slots, spacing) {
    let h = 0;
    slots.forEach((s, i) => { if (i) h += spacing * (s.group !== slots[i - 1].group ? 1.6 : 1); });
    let y = yc - h / 2;
    return slots.map((s, i) => {
      if (i) y += spacing * (s.group !== slots[i - 1].group ? 1.6 : 1);
      return { x, y, slot: s };
    });
  }
  /** A hidden layer of n units shown as `top` neurons, an ellipsis and `bottom` neurons. */
  const hidden = (top = 6, bottom = 2, fill) => [...Array(top).fill(0).map(() => ({ fill })), { dots: true }, ...Array(bottom).fill(0).map(() => ({ fill }))];
  function edges(g, a, b, opacity = 0.16) {
    for (const p of a) {
      if (p.slot.dots) continue;
      for (const q of b) {
        if (q.slot.dots) continue;
        g.append(S('line', { x1: p.x, y1: p.y, x2: q.x, y2: q.y, style: `stroke:var(--ink-2);stroke-width:0.6;opacity:${opacity}` }));
      }
    }
  }
  function nodes(g, col, r) {
    for (const p of col) {
      if (p.slot.dots) { g.append(S('text', { x: p.x, y: p.y + 5, 'text-anchor': 'middle', class: 'nn-dots' }, '⋮')); continue; }
      const fill = p.slot.color || p.slot.fill || 'var(--chart-surface)';
      g.append(S('circle', { cx: p.x, cy: p.y, r, style: `fill:${fill};stroke:var(--ink-2);stroke-width:1${p.slot.color ? ';fill-opacity:0.85' : ''}` }));
    }
  }
  function caption(g, x, y, lines) {
    lines.forEach((t, i) => g.append(S('text', { x, y: y + i * 14, 'text-anchor': 'middle', class: i ? '' : 'lbl-ink nn-cap' }, t)));
  }
  /** Brace and label for each run of input slots that share a group name, on the left. */
  function groupLabels(g, col, x, r) {
    const runs = [];
    col.forEach((p) => {
      if (p.slot.dots) return;
      const last = runs[runs.length - 1];
      if (last && last.group === p.slot.group) last.y1 = p.y; else runs.push({ group: p.slot.group, label: p.slot.label, y0: p.y, y1: p.y, color: p.slot.color });
    });
    for (const run of runs) {
      const xb = x - r - 6;
      g.append(S('path', { d: `M${xb},${run.y0 - r + 1} h-4 V${run.y1 + r - 1} h4`, style: 'fill:none;stroke:var(--ink-2);stroke-width:1' }));
      g.append(S('text', { x: xb - 8, y: (run.y0 + run.y1) / 2 + 4, 'text-anchor': 'end', class: 'lbl-ink' }, run.label));
    }
  }
  function outLabels(g, col, x, r, labels) {
    col.filter((p) => !p.slot.dots).forEach((p, i) => g.append(S('text', { x: x + r + 8, y: p.y + 4, class: 'lbl-ink' }, labels[i])));
  }
  const inputs = (groups) => groups.flatMap(([label, n, color]) => Array(n).fill(0).map(() => ({ group: label, label, color })));
  const svgBox = (root, w, h, aria) => {
    const svg = S('svg', { viewBox: `0 0 ${w} ${h}`, role: 'img', 'aria-label': aria, class: 'nn' });
    root.append(svg);
    return svg;
  };

  function actor(root) {
    const Wd = 860, H = 440, r = 5.5;
    const svg = svgBox(root, Wd, H, 'Actor network: 25 inputs, two hidden layers of 64 units, 4 outputs');
    const yc = 205;
    const xs = [235, 425, 585, 720];
    const cols = [
      column(xs[0], yc, inputs([['position error  3', 3, 'var(--series-1)'], ['attitude (rotation matrix)  9', 9, 'var(--series-2)'], ['velocity error  3', 3, 'var(--series-3)'],
        ['angular velocity  3', 3, 'var(--series-4)'], ['measured rotor speeds  4', 4, 'var(--series-5)'], ['position-error integral  3', 3, 'var(--series-7)']]), 12.2),
      column(xs[1], yc, hidden(9, 3), 25),
      column(xs[2], yc, hidden(9, 3), 25),
      column(xs[3], yc, Array(4).fill(0).map(() => ({ fill: 'var(--series-6)' })), 34),
    ];
    const g = S('g'); svg.append(g);
    for (let i = 0; i < 3; i++) edges(g, cols[i], cols[i + 1]);
    cols.forEach((c) => nodes(g, c, r));
    groupLabels(g, cols[0], xs[0], r);
    outLabels(g, cols[3], xs[3], r, ['motor 1', 'motor 2', 'motor 3', 'motor 4']);
    const yb = 392;
    caption(g, xs[0], yb, ['Input', '25 numbers (variant E)']);
    caption(g, xs[1], yb, ['Hidden layer 1', '64 units, FAST_TANH']);
    caption(g, xs[2], yb, ['Hidden layer 2', '64 units, FAST_TANH']);
    caption(g, xs[3], yb, ['Output', '4 units, FAST_TANH', 'commands in [−1, 1]']);
    root.append(W.h('p', { class: 'w-sub nn-note' }, 'Every line is one weight; a unit adds a bias and applies its activation. Parameters: 25·64 + 64 + 64·64 + 64 + 64·4 + 4 = 6,084. One pass takes about 0.7 ms on the drone (STM32F405), 100 times a second.'));
  }

  function critic(root, opts) {
    const k = +(opts.heads || 1);
    const Wd = 860, H = 470, r = 4.6;
    const svg = svgBox(root, Wd, H, `Critic network: 35 inputs, two hidden layers of 64 units, ${k} output${k > 1 ? 's' : ''}`);
    const yc = 220;
    const xs = [255, 445, 600, 730];
    const outs = k > 1 ? GROUPS.map((gname) => ({ fill: GROUP_COLORS[gname] })) : [{ fill: 'var(--series-6)' }];
    const cols = [
      column(xs[0], yc, inputs([['position error  3', 3, 'var(--series-1)'], ['attitude (rotation matrix)  9', 9, 'var(--series-2)'], ['velocity error  3', 3, 'var(--series-3)'],
        ['angular velocity  3', 3, 'var(--series-4)'], ['random force and torque  6', 6, 'var(--series-8)'], ['true rotor speeds  4', 4, 'var(--series-5)'],
        ['position-error integral  3', 3, 'var(--series-7)'], ['action a  4', 4, 'var(--series-6)']]), 9.4),
      column(xs[1], yc, hidden(9, 3), 26),
      column(xs[2], yc, hidden(9, 3), 26),
      column(xs[3], yc, outs, 38),
    ];
    const g = S('g'); svg.append(g);
    for (let i = 0; i < 3; i++) edges(g, cols[i], cols[i + 1], 0.13);
    cols.forEach((c) => nodes(g, c, r + (c === cols[0] ? 0 : 1)));
    groupLabels(g, cols[0], xs[0], r);
    outLabels(g, cols[3], xs[3], r + 1, k > 1 ? GROUPS.map((x) => `Q_${x}(s, a)`) : ['Q(s, a)']);
    const yb = 425;
    caption(g, xs[0], yb, ['Input', '31 observations + 4 actions']);
    caption(g, xs[1], yb, ['Hidden layer 1', '64 units, FAST_TANH']);
    caption(g, xs[2], yb, ['Hidden layer 2', '64 units, FAST_TANH']);
    caption(g, xs[3], yb, ['Output', k > 1 ? `${k} linear units` : '1 linear unit']);
    const params = 35 * 64 + 64 + 64 * 64 + 64 + 64 * k + k;
    root.append(W.h('p', { class: 'w-sub nn-note' }, `The critic exists only in training, so it may see what the drone cannot: noise-free states, the episode's random force and torque, the true rotor speeds. Parameters: 35·64 + 64 + 64·64 + 64 + 64·${k} + ${k} = ${params.toLocaleString('en-US')}. TD3 trains two of them (the twins) plus a slow target copy of each.`));
  }

  function designs(root) {
    const Wd = 900, H = 400, r = 4.2;
    const svg = svgBox(root, Wd, H, 'Three critic designs: shared trunk with four heads, towers, split networks');
    const g = S('g'); svg.append(g);
    const panel = (x0, title, sub, params) => {
      g.append(S('rect', { x: x0, y: 6, width: 286, height: H - 12, rx: 10, style: 'fill:none;stroke:var(--border)' }));
      g.append(S('text', { x: x0 + 143, y: 28, 'text-anchor': 'middle', class: 'lbl-ink nn-cap' }, title));
      g.append(S('text', { x: x0 + 143, y: 44, 'text-anchor': 'middle' }, sub));
      params.forEach((t, i) => g.append(S('text', { x: x0 + 143, y: H - 34 + i * 14, 'text-anchor': 'middle' }, t)));
    };
    const inCol = (x, yc) => column(x, yc, [...Array(5).fill(0).map(() => ({ fill: 'var(--ink-2)' })), { dots: true }, ...Array(2).fill(0).map(() => ({ fill: 'var(--ink-2)' }))], 17);
    const heads = (x, yc, sp) => column(x, yc, GROUPS.map((n) => ({ fill: GROUP_COLORS[n], group: n })), sp);
    const lab = (x, y, t) => g.append(S('text', { x, y, 'text-anchor': 'middle' }, t));
    const yc = 205;

    // 1. shared trunk
    let x0 = 4;
    panel(x0, '1. Shared trunk', 'one network, 4 outputs (heads)', ['6,724 parameters (1.03× TD3\'s critic)', 'groups collapse into copies']);
    let c = [inCol(x0 + 40, yc), column(x0 + 110, yc, hidden(5, 2), 20), column(x0 + 180, yc, hidden(5, 2), 20), heads(x0 + 250, yc, 26)];
    for (let i = 0; i < 3; i++) edges(g, c[i], c[i + 1], 0.18);
    c.forEach((col) => nodes(g, col, r));
    lab(x0 + 40, 330, '35 in'); lab(x0 + 110, 330, '64'); lab(x0 + 180, 330, '64'); lab(x0 + 250, 330, '4 × 1');

    // 2. towers
    x0 = 307;
    panel(x0, '2. Towers (--critic-towers)', 'shared first layer, own second layer', ['19,204 parameters (2.9×)', 'still unreliable (8.9% crashes)']);
    const inT = inCol(x0 + 40, yc), h1 = column(x0 + 115, yc, hidden(5, 2), 20);
    edges(g, inT, h1, 0.18);
    const tys = [92, 166, 240, 314];
    GROUPS.forEach((n, k) => {
      const tw = column(x0 + 190, tys[k], [{}, {}, { dots: true }, {}], 14);
      const hd = column(x0 + 255, tys[k], [{ fill: GROUP_COLORS[n] }], 1);
      edges(g, h1, tw, 0.1); edges(g, tw, hd, 0.3);
      nodes(g, tw, r - 0.6); nodes(g, hd, r);
    });
    nodes(g, inT, r); nodes(g, h1, r);
    lab(x0 + 40, 330, '35 in'); lab(x0 + 115, 330, '64'); lab(x0 + 190, 350, '4 × 64'); lab(x0 + 255, 350, '4 × 1');

    // 3. split
    x0 = 610;
    panel(x0, '3. Split (--split-critic)', 'one separate network per group', ['4 × 6,529 = 26,116 at 64-64 (4×)', '4 × 865 = 3,460 at 16-16: works as well']);
    const inS = inCol(x0 + 40, yc);
    nodes(g, inS, r);
    GROUPS.forEach((n, k) => {
      const a = column(x0 + 120, tys[k], [{}, {}, { dots: true }, {}], 14);
      const b = column(x0 + 185, tys[k], [{}, {}, { dots: true }, {}], 14);
      const hd = column(x0 + 250, tys[k], [{ fill: GROUP_COLORS[n] }], 1);
      edges(g, inS, a, 0.07); edges(g, a, b, 0.3); edges(g, b, hd, 0.3);
      nodes(g, a, r - 0.6); nodes(g, b, r - 0.6); nodes(g, hd, r);
    });
    lab(x0 + 40, 330, '35 in'); lab(x0 + 152, 350, '4 × (64 → 64)'); lab(x0 + 250, 350, '4 × 1');

    const legend = W.h('div', { class: 'legend nn-note' });
    GROUPS.forEach((n) => legend.append(W.h('span', {}, W.h('span', { class: 'dot', style: `background:${GROUP_COLORS[n]}` }), ` Q_${n}`)));
    legend.append(W.h('span', {}, 'Gray: the 35 inputs (31 observations + 4 actions). Hidden units use FAST_TANH; outputs are linear. Parameter counts are per critic; TD3 trains two critics and their target copies. TD3\'s scalar critic has 6,529.'));
    root.append(legend);
  }

  W.register('network', (root, opts) => {
    const which = opts.net || 'actor';
    if (which === 'actor') actor(root, opts);
    else if (which === 'critic') critic(root, opts);
    else if (which === 'critic-designs') designs(root, opts);
    else root.append(W.h('p', { class: 'widget-error' }, `Unknown network "${which}"`));
  });
})();
