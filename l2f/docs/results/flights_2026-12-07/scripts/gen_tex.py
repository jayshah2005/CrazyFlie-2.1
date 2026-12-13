"""Write the flight-results LaTeX report from the ranking outputs (rank_obj.py obj, lh_cov.py).
Run from the repo root: python gen_tex.py OUT.tex"""
import re, sys, statistics as st, collections, datetime
S = __import__('os').path.dirname(__import__('os').path.abspath(__file__)) + '/'  # inputs: obj*.txt, lhcov_all.txt here

METHOD = {'OS-NMF': 'OS-NMF-PGA', 'Sum': 'Sum', 'PCGrad': 'PCGrad', 'CAGrad': 'CAGrad', 'DualProj': 'DualProj',
          'AMTL': 'Aligned-MTL', 'Aligned-MTL': 'Aligned-MTL', 'UPG': 'UPGrad', 'UPGrad': 'UPGrad', 'SVD': 'SVD-PGA',
          'SVD-PGA': 'SVD-PGA', 'Variant E': 'Variant E (TD3)'}
SEED = {'OS-NMF9': 75, 'OS-NMF9-1207': 75, 'Sum9': 76, 'Aligned-MTL9': 77, 'UPGrad9': 77, 'PCGrad9': 73, 'SVD-PGA9': 75,
        'Variant E': 77, 'CAGrad9': 73, 'DualProj9': 71, 'OS-NMF16b': 77, 'Sum16b': 77, 'PCGrad16b': 74, 'CAGrad16b': 71,
        'DualProj16b': 76, 'AMTL16b': 74, 'UPG16b': 74, 'SVD16b': 72, 'OS-NMF20': 77, 'Sum20': 73, 'PCGrad20': 74,
        'CAGrad20': 74, 'DualProj20': 77, 'AMTL20': 74, 'SVD20': 74}


def split(p):
    """'OS-NMF16b' -> ('OS-NMF-PGA', '16'); 'Variant E' -> ('Variant E (TD3)', '9')."""
    if p == 'Variant E': return METHOD[p], '9'
    if p == 'OS-NMF9-1207': return 'OS-NMF-PGA', '9, re-fly'
    m = re.match(r'(.+?)(9|16b|20)$', p)
    return METHOD[m[1]], m[2].replace('b', '')


def tex(s): return s.replace('%', r'\%').replace('_', r'\_').replace('&', r'\&')


def parse(fn):
    d = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
    ov, grp, task = {}, {}, None
    for l in open(fn):
        l = l.split('INFO | ')[-1]
        m = re.match(r'== (.+?)  \(', l)
        if m: task = m[1]; continue
        if l.startswith('== overall'): task = 'overall'; continue
        m = re.match(r'\s+\d+\. (\S+(?: E)?)\s+flights (\d+) crashes (\d+)(.*)', l)
        if m and task != 'overall':
            for k, v in re.findall(r'(\w+) ([\d.]+)', m[4].split('metric rank')[-1]): d[m[1]][task][k].append(float(v))
        m = re.match(r'\s+(\S+(?: E)?)\s+time ([\d.]+)\s+precision ([\d.]+)\s+efficiency ([\d.]+)\s+safety ([\d.]+)', l)
        if m and task == 'overall': grp[m[1]] = [float(x) for x in m.groups()[1:]]
        m = re.match(r'\s+(\S+(?: E)?)\s+rounds (\S*)\s+tasks (\d+)\s+flights (\d+)\s+crashes (\d+)\s+mean place ([\d.]+)\s+wins (\d+)\s+(.*)', l)
        if m and task == 'overall':
            ov[m[1]] = dict(tasks=int(m[3]), flights=int(m[4]), crashes=int(m[5]), score=float(m[6]), wins=int(m[7]),
                            places={t.strip(): (int(a), int(b)) for t, a, b in re.findall(r'([\w ]+?):(\d+)/(\d+)', m[8])})
    order = sorted(ov, key=lambda p: ov[p]['score'])
    return d, ov, grp, order


PAT = ['vcircle', 'dhelix', 'vsine', 'fast circle', 'lissa32', 'eight3d', 'helix 3x']; ALLT = PAT + ['waypoints']; WP = ['waypoints']
COLS = [('Lag (s)', 'lag', PAT, '%.2f'), ('WP arr. (s)', 'arrive_s', WP, '%.2f'), ('WP legs (%)', 'legs', WP, '%.0f'),
        ('Error (cm)', 'err', PAT, '%.1f'), ('Height (cm)', 'height_bias', ALLT, '%.1f'), ('WP final (cm)', 'end_err', WP, '%.1f'),
        ('WP overs. (cm)', 'overshoot', WP, '%.1f'),
        ('Jitter', 'jitter', ALLT, '%.3f'), ('Chatter (%)', 'chatter', ALLT, '%.1f'), ('Wobble (°)', 'wobble', ALLT, '%.2f'),
        ('Tilt rms (°)', 'tilt_rms', ALLT, '%.1f'), ('Tilt max (°)', 'tilt_max', ALLT, '%.1f'), ('Rot rms (°/s)', 'rot_rms', ALLT, '%.0f'),
        ('Rot max (°/s)', 'rot_max', ALLT, '%.0f'), ('Sat. (%)', 'saturation', ALLT, '%.1f'), ('Yaw (°)', 'yaw_off', ALLT, '%.1f')]


def avg(d, p, k, ts):
    v = [x for t in ts for x in d[p][t].get(k, [])]
    return st.mean(v) if v else None


def label(p, both):
    m, s = split(p)
    return f'{m} ({s})' if both else m


def ranking_table(fn, caption, lab, both=False):
    d, ov, grp, order = parse(fn)
    best = [min(grp[p][i] for p in order) for i in range(4)]
    out = [r'\begin{table}[H]\centering\small', r'\caption{' + caption + '}', r'\label{' + lab + '}',
           r'\begin{tabular}{rl' + ('c' if not both else 'c') + r'rrrr|rrrr}\toprule',
           r'\# & Policy & Seed & Score & Wins & Flights & Crashes & Time & Precision & Efficiency & Safety\\\midrule']
    for i, p in enumerate(order):
        o = ov[p]
        g = [(r'\textbf{%.2f}' if abs(v - best[j]) < 1e-9 else '%.2f') % v for j, v in enumerate(grp[p])]
        fl = f"{o['flights']}" + (r'$^\dagger$' if o['tasks'] < 8 else '')
        out.append(f"{i+1} & {tex(label(p, both))} & {SEED[p]} & {o['score']:.2f} & {o['wins']} & {fl} & {o['crashes']} & " + ' & '.join(g) + r'\\')
    out += [r'\bottomrule\end{tabular}', r'\end{table}']
    return '\n'.join(out)


def metrics_table(fn, caption, lab, both=False):
    d, ov, grp, order = parse(fn)
    halves = [(COLS[:7], 'time (T) and precision (P)'), (COLS[7:], 'efficiency (E) and safety (S)')]
    out = []
    for h, (cols, what) in enumerate(halves):
        heads = [('T: ' if c[1] in ('lag', 'arrive_s', 'legs') else 'P: ' if c[1] in ('err', 'height_bias', 'end_err', 'overshoot')
                  else 'E: ' if c[1] in ('jitter', 'chatter', 'wobble') else 'S: ') + c[0] for c in cols]
        vals = {p: [avg(d, p, k, ts) for _, k, ts, _ in cols] for p in order}
        best = []
        for j, (_, k, _, _) in enumerate(cols):
            v = [vals[p][j] for p in order if vals[p][j] is not None]
            best.append((max(v) if k == 'legs' else min(v)) if v else None)
        out += [r'\begin{table}[H]\centering\scriptsize', r'\caption{' + caption + f' ({what} metrics).' + '}',
                r'\label{' + lab + f'-{h+1}' + '}', r'\resizebox{\textwidth}{!}{%',
                r'\begin{tabular}{rl' + 'r' * len(cols) + r'}\toprule',
                r'\# & Policy & ' + ' & '.join(tex(x) for x in heads) + r'\\\midrule']
        for i, p in enumerate(order):
            cells = []
            for j, (_, k, _, fmt) in enumerate(cols):
                v = vals[p][j]
                if v is None: cells.append('--'); continue
                s = fmt % v
                cells.append(r'\textbf{' + s + '}' if best[j] is not None and s == fmt % best[j] else s)
            out.append(f"{i+1} & {tex(label(p, both))} & " + ' & '.join(cells) + r'\\')
        out += [r'\bottomrule\end{tabular}}', r'\end{table}', '']
    return '\n'.join(out)


def consistency():
    rows = collections.defaultdict(dict); crashes = collections.defaultdict(dict); n = {}
    for s in ('9', '16', '20'):
        d, ov, grp, order = parse(S + f'obj{s}.txt'); n[s] = len(order)
        for i, p in enumerate(order):
            m, _ = split(p); rows[m][s] = i + 1; crashes[m][s] = f"{ov[p]['crashes']}/{ov[p]['flights']}"
    out = [r'\begin{table}[H]\centering\small', r'\caption{Place of each method in the three objective sets (objective-grouped ranking) and crashes / flights per set. Methods flown on all three sets only; mean place over the three sets.}',
           r'\label{tab:consistency}', r'\begin{tabular}{lrrrr|rrr}\toprule',
           f'Method & 9 obj (of {n["9"]}) & 16 obj (of {n["16"]}) & 20 obj (of {n["20"]}) & Mean place & Crashes 9 & Crashes 16 & Crashes 20' + r'\\\midrule']
    full = sorted([m for m in rows if len(rows[m]) == 3], key=lambda m: st.mean(rows[m].values()))
    for m in full:
        r = rows[m]
        out.append(f"{tex(m)} & {r['9']} & {r['16']} & {r['20']} & {st.mean(r.values()):.2f} & {crashes[m]['9']} & {crashes[m]['16']} & {crashes[m]['20']}" + r'\\')
    out += [r'\bottomrule\end{tabular}', r'\end{table}']
    return '\n'.join(out)


def lh_table():
    out = [r'\begin{table}[H]\centering\small',
           r'\caption{Lighthouse coverage check (pattern tasks, completed flights). Dropout = share of pattern samples with no base station received. Covered error = tracking error over samples with a station in view for at least 0.3\,s. Re-acquisition jump = change of the logged error vector over the 0.3\,s after a station returns from a gap of at least 0.3\,s (median); normal change = the same quantity over fully covered stretches. All values in cm except the shares.}',
           r'\label{tab:lighthouse}', r'\begin{tabular}{lrrrrrrr}\toprule',
           r'Policy & Flights & Dropout (\%) & Error all & Error covered & Error in dropout & Re-acq. jump & Normal change\\\midrule']
    for l in open(S + 'lhcov_all.txt'):
        m = re.match(r'(\S+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+) \(\s*\d+fl\)\s+([\d.]+)\s+([\d.]+) \(\s*(\d+)\)\s+([\d.]+)', l)
        if not m: continue
        out.append(f"{tex(label(m[1], True))} & {m[2]} & {m[3]} & {m[5]} & {m[6]} & {m[7]} & {m[8]} ({m[9]}) & {m[10]}" + r'\\')
    out += [r'\bottomrule\end{tabular}', r'\end{table}']
    return '\n'.join(out)


PRE = r'''\documentclass[10pt]{article}
\usepackage[margin=2cm]{geometry}
\usepackage{booktabs,amsmath,amssymb,float,graphicx,array,textcomp}
\usepackage[T1]{fontenc}
\usepackage{gensymb}
\usepackage{hyperref}
\DeclareUnicodeCharacter{00B0}{\textdegree}
\title{Real-flight evaluation of multi-objective gradient aggregators\\for low-level quadrotor control (Crazyflie 2.1 Brushless)}
\author{}
\date{Flights 6--9 December 2026; report generated ''' + datetime.date.today().isoformat() + r'''}
\begin{document}
\maketitle

\section{Overview}
Each policy is an end-to-end low-level controller (TD3 actor, 25 inputs, four motor commands) trained in simulation
and flown zero-shot on a Crazyflie 2.1 Brushless with Lighthouse~V2 positioning. In the multi-objective arms every
reward term is its own objective (ungrouped: a separate critic network per objective), and the actor gradients
of all objectives are combined by a gradient aggregator. The baseline, Variant~E, is single-critic TD3 on the weighted
sum of the same terms. Three reward sets were trained and flown: 9, 16 and 20 objectives. For each method and set, one
seed was flown (chosen in simulation before flying). The policy flies the whole mission (take-off, hover, task,
return, landing); there is no PID controller in the loop.

Methods: OS-NMF-PGA (rank 4), SVD-PGA (rank 4), Sum (linear scalarisation of the per-objective gradients), PCGrad,
CAGrad, DualProj, Aligned-MTL, UPGrad, and Variant~E (TD3).

\section{Reward and objectives}
\label{sec:objectives}

\subsection{Notation}
The simulator runs at $\Delta t = 10$\,ms (100\,Hz control). At step $t$:
\begin{itemize}
\item $\delta_t = p_t - p^\star_t \in \mathbb{R}^3$ is the position of the drone relative to its target (the simulator
expresses the state relative to the target, so $\delta$ is the position error). The flight logs store the opposite
sign, $e = p^\star - \hat p$ (Section~\ref{sec:metrics}).
\item $v_t$ is the linear velocity and $v^\star_t$ the target velocity. A target is \emph{static} when
$v^\star = 0$ (hover, waypoints) and \emph{moving} otherwise (trajectories). $\hat v^\star = v^\star/\|v^\star\|$ is the
direction of target motion.
\item $q_t = (q_w, q_x, q_y, q_z)$ is the attitude quaternion and $\omega_t$ the body angular velocity (rad/s).
\item $a_t \in [-1, 1]^4$ is the actor output: one normalised rotor-speed command per motor ($-1$ = minimum, $+1$ =
maximum rotor speed). $a_\text{hover} = 0.288$ is the command that holds hover.
\item $\rho_{t,i} \in [0, 1]$ is the actual speed of rotor $i$ divided by the maximum rotor speed (the rotors follow the
command with a first-order lag).
\item Accelerations are finite differences: $\dot v_t = (v_{t+1} - v_t)/\Delta t$ and
$\dot\omega_t = (\omega_{t+1} - \omega_t)/\Delta t$.
\end{itemize}

\subsection{Reward structure}
Each objective $k$ has a non-negative cost $c_k(s_t, a_t, s_{t+1})$ and a weight $w_k$. Its reward is
\begin{equation}
r_{k,t} = -\lambda\, w_k\, c_k(s_t, a_t, s_{t+1}), \qquad \lambda = 0.5 .
\end{equation}
The survival objective is the exception: $r_{\text{surv},t} = -400$ on the step where the drone crashes and $0$
otherwise (there is no per-step survival bonus). On a crash step all other objectives are 0. The scalar reward used by
the single-critic baseline (Variant~E) is the sum
\begin{equation}
r_t = \sum_{k=1}^{K} r_{k,t}.
\end{equation}
A crash is any of: position error or speed beyond the arena limits, any body rate $|\omega_i| > 34.9$\,rad/s
($2000\,^\circ$/s), or the drone resting on the floor tilted more than $60^\circ$. An episode can also end by landing
(motor cut on the floor), which pays nothing.

Weights. The weights in Table~\ref{tab:objectives} are the final values. As in the original learning-to-fly recipe,
three weights follow a curriculum: position starts at 5, linear velocity and action at 0.01, and every 100k steps
they are multiplied by 1.2, 1.4 and 1.4 respectively until they reach 40, 1 and 1.

\subsection{Multi-objective training}
In the multi-objective arms every term with a non-zero weight is its own objective, so $K = 9$, 16 or 20. Each
objective has its own critic network $Q_k(s, a)$ (no shared layers; 16 hidden units per layer in the 16- and
20-objective runs), trained on $r_k$ with the TD3 target
\begin{equation}
y_k = r_k + \gamma\, Q'_k\big(s', \tilde a'\big), \qquad \gamma = 0.99,
\end{equation}
where $\tilde a'$ is the target actor's action with clipped noise and, of the two twin critics, the one with the
smaller summed value $\sum_k Q'_k$ is used. The summed target $\sum_k y_k$ is then exactly the scalar TD3 target. With
TD errors $\varepsilon_k = Q_k - y_k$, the critic loss per sample is
$\big(\sum_k \varepsilon_k\big)^2 + \sum_k \varepsilon_k^2$; the first part keeps the summed value consistent with the
scalar return.

For the actor (parameters $\theta$, policy $\pi_\theta$, batch of $B$ states) each objective gives its own gradient
\begin{equation}
g_k = \nabla_\theta \Big( -\frac{1}{B} \sum_{b=1}^{B} Q_k\big(s_b, \pi_\theta(s_b)\big) \Big),
\qquad J = \begin{bmatrix} g_1^\top \\ \vdots \\ g_K^\top \end{bmatrix} \in \mathbb{R}^{K \times P}.
\end{equation}
An aggregator $\mathcal{A}$ maps the Jacobian $J$ to one update direction $d = \mathcal{A}(J)$, which is applied with
Adam. With Sum, $d = \sum_k g_k$, the gradient of the summed value: the multi-objective code then reproduces plain TD3
on the scalar reward, only with per-objective critics. The other aggregators (PCGrad, CAGrad, DualProj, Aligned-MTL,
UPGrad, SVD-PGA, OS-NMF-PGA) change the direction and length of the step when the $g_k$ conflict. Variant~E uses one
critic on $r_t$ and no aggregator.

The critics see privileged inputs (the true state). In the 20-objective set they also see the three low-pass filter
states of the rocking, height-bias and yaw-bias terms below. The actor input is the same 25 values in every set, so
the firmware is unchanged.

\subsection{The objective terms}
\paragraph{The 9-objective set} (the hand-tuned reward of Variant~E).
\begin{description}
\item[Survival (crash).] $r = -400$ on the crash step. The only sparse term; it makes every other cost worth paying
compared with a crash.
\item[Time.] $c = \mathbb{1}\big[v^\star = 0 \;\wedge\; \neg\,\text{arrived}\big]$, where arrived means
$\|\delta\| < 0.05$\,m and $\|v\| < 0.2$\,m/s. Every step at a static target that is not yet reached and settled costs
the same, so reaching a waypoint sooner pays. $w = 0.5$.
\item[Position.] $c = \|\delta\|^2$. For a static target farther than $d_c = 0.2$\,m the cost grows linearly instead
(Huber): $c = d_c^2 + 2 d_c (\|\delta\| - d_c)$, and the velocity cost is switched off. A far waypoint then pulls with
constant strength and the drone may fly fast towards it. $w = 40$.
\item[Linear velocity.] $c = \|v - v^\star\|^2$: match the target's velocity (zero at a static target, which damps the
motion). $w = 1$.
\item[Orientation.] $c = 1 - q_w^2 = \sin^2(\theta/2)$, with $\theta$ the total rotation angle from level flight at
yaw 0. It penalises tilt and heading error together. $w = 5$.
\item[Action.] $c = \|a - a_\text{hover}\mathbf{1}\|^2$: control effort, the distance of the motor commands from
hover. $w = 1$.
\item[Action rate.] $c = \|a_t - a_{t-1}\|^2$: changing the motor commands between steps. $w = 1$.
\item[Angular acceleration.] $c = \|\dot\omega\|^2$: sudden changes of the body rates. The weight is small because the
raw values are large (rad/s$^2$, squared). $w = 2\cdot10^{-4}$.
\item[Landing speed.] $c = v_z^2$ when the drone is less than 0.1\,m above the floor and descending, 0 otherwise: a
gentle touchdown. $w = 5$.
\end{description}

\paragraph{Added in the 16-objective set.} Three penalties of the original learning-to-fly reward (off in the tuned
9-term recipe) and four new terms aimed at failure modes seen across the aggregators in the 9-objective flights (lag at speed,
overshoot at waypoints, attitude rocking).
\begin{description}
\item[Angular velocity.] $c = \|\omega\|^2$: fast body rotation. $w = 0.03$.
\item[Linear acceleration.] $c = \|\dot v\|^2$: hard accelerations. $w = 0.01$.
\item[Motor headroom.] $c = \sum_{i=1}^{4} \max\big(0, |a_i| - 0.8\big)^2$: commands in the outer 10\,\% of the range
at either end leave no authority for corrections. $w = 20$.
\item[Lag] (moving targets only). $c = \big(\delta \cdot \hat v^\star\big)^2$: the part of the position error along the
direction the target moves, i.e.\ how far the drone is behind (or ahead of) the target. The cross-track part stays in
the position term. $w = 18$.
\item[Acceleration matching] (moving targets only).
$c = \big\| (v_{t+1} - v_t) - (v^\star_{t+1} - v^\star_t) \big\|^2 / \Delta t^2$: the drone's acceleration should match
the trajectory's (for example the centripetal acceleration on a circle), so it follows the curvature instead of
reacting to the error after it appears. $w = 0.02$.
\item[Overshoot] (static targets only). $c = \max(0,\, \delta \cdot v)$. $\delta \cdot v > 0$ means the drone is moving
away from the target, which happens when it flies through a waypoint. $w = 23$.
\item[Rocking.] Let $b = \big(2(q_x q_z + q_w q_y),\; 2(q_y q_z - q_w q_x)\big)$ be the horizontal components of the
body $z$ axis (the thrust direction) in the world frame, a tilt vector. $b^\text{lp}$ is its first-order low-pass with
time constant $\tau = 0.25$\,s, $b^\text{lp}_{t+1} = b^\text{lp}_t + \tfrac{\Delta t}{\tau}(b_t - b^\text{lp}_t)$. Then
$c = \|b - b^\text{lp}\|^2$: fast tilt oscillation around the slowly varying mean tilt. Slow, deliberate tilting (needed
to accelerate) costs little. This is the reward counterpart of the wobble metric. $w = 3$.
\end{description}

\paragraph{Added in the 20-objective set.}
\begin{description}
\item[Zig-zag.] $c = \|a_t - 2a_{t-1} + a_{t-2}\|^2$, the second difference of the commands. It is zero for a steady
ramp and large when the commands reverse every step (chatter); action rate penalises any change, zig-zag only
reversals. $w = 0.11$.
\item[Power.] Rotor aerodynamic power grows with the cube of rotor speed: $P = \sum_i \rho_i^3$, and
$P_\text{hover} = 4\rho_\text{hover}^3$. $c = \max(0,\, P - P_\text{hover})$: only power above hover costs (a negative
cost would reward dropping). $w = 0.48$.
\item[Height bias.] $z^\text{lp}$ is the 1\,s low-pass of the height error clipped to $\pm0.2$\,m,
$z^\text{lp}_{t+1} = z^\text{lp}_t + \tfrac{\Delta t}{1\,\text{s}}\big(\text{clip}(\delta_z, \pm0.2) - z^\text{lp}_t\big)$;
$c = (z^\text{lp})^2$. A persistent height offset; quick up-and-down motion averages out. $w = 27$.
\item[Yaw bias.] $h = 2(q_x q_y + q_w q_z)$, the world $y$ component of the body $x$ axis ($= \sin\psi$ in level
flight, $\psi$ the yaw angle); $h^\text{lp}$ is its 1\,s low-pass and $c = (h^\text{lp})^2$. A persistent heading
offset. $w = 0.6$.
\end{description}

\begin{table}[H]\centering\small
\caption{Summary: reward terms, weights and the sets that use them.}
\label{tab:objectives}
\begin{tabular}{llrccc}\toprule
Term & Cost $c$ & Weight $w$ & 9 & 16 & 20\\\midrule
survival & crash: $r = -400$ & -- & \checkmark & \checkmark & \checkmark\\
time & $\mathbb{1}[\text{static target not reached}]$ & 0.5 & \checkmark & \checkmark & \checkmark\\
position & $\|\delta\|^2$ (Huber beyond 0.2\,m, static targets) & 40 & \checkmark & \checkmark & \checkmark\\
linear velocity & $\|v - v^\star\|^2$ & 1 & \checkmark & \checkmark & \checkmark\\
orientation & $1 - q_w^2$ & 5 & \checkmark & \checkmark & \checkmark\\
action & $\|a - a_\text{hover}\mathbf{1}\|^2$ & 1 & \checkmark & \checkmark & \checkmark\\
action rate & $\|a_t - a_{t-1}\|^2$ & 1 & \checkmark & \checkmark & \checkmark\\
angular acceleration & $\|\dot\omega\|^2$ & $2\cdot10^{-4}$ & \checkmark & \checkmark & \checkmark\\
landing speed & $v_z^2$ near the floor, descending & 5 & \checkmark & \checkmark & \checkmark\\\midrule
angular velocity & $\|\omega\|^2$ & 0.03 & & \checkmark & \checkmark\\
linear acceleration & $\|\dot v\|^2$ & 0.01 & & \checkmark & \checkmark\\
motor headroom & $\sum_i \max(0, |a_i| - 0.8)^2$ & 20 & & \checkmark & \checkmark\\
lag & $(\delta\cdot\hat v^\star)^2$ & 18 & & \checkmark & \checkmark\\
acceleration matching & $\|\Delta v - \Delta v^\star\|^2/\Delta t^2$ & 0.02 & & \checkmark & \checkmark\\
overshoot & $\max(0, \delta\cdot v)$ & 23 & & \checkmark & \checkmark\\
rocking & $\|b - b^\text{lp}\|^2$ & 3 & & \checkmark & \checkmark\\\midrule
zig-zag & $\|a_t - 2a_{t-1} + a_{t-2}\|^2$ & 0.11 & & & \checkmark\\
power & $\max(0, \sum_i \rho_i^3 - P_\text{hover})$ & 0.48 & & & \checkmark\\
height bias & $(z^\text{lp})^2$ & 27 & & & \checkmark\\
yaw bias & $(h^\text{lp})^2$ & 0.6 & & & \checkmark\\
\bottomrule\end{tabular}
\end{table}

\subsection{How the weights of the new terms were set}
The 9 base weights are the hand-tuned Variant~E recipe. The three penalties added in the 16-objective set (angular
velocity, linear acceleration, motor headroom) keep the weights of the first 16-objective design. The eight other new
terms (lag, acceleration matching, overshoot, rocking, zig-zag, power, height bias, yaw bias) were each weighted to
contribute 2\,\% of the existing per-step cost:
\begin{equation}
w_k = \frac{0.02\, \bar C}{\lambda\, \bar c_k},
\end{equation}
where $\bar C = 0.515$ is the mean per-step weighted cost of the existing reward and $\bar c_k$ the mean raw cost of
term $k$, both measured by running the flown 9-objective OS-NMF-PGA actor through the training episode mix at the full
curriculum (64 environments, 3000 steps, no crashes). Each new term then adds roughly 0.01 per step: large enough for
its critic to learn from, small enough not to change what the base reward optimises. The 2\,\% share is a design
choice and was not tuned. Every method was trained on the same set and weights. The flown
9-objective OS-NMF-PGA actor served only as a reference policy to measure each term's typical size: this calibration
fixes the scale of each term, not which method it favours.

\section{Flight protocol}
Eight tasks, each flown three times (rounds R1--R3) per policy, in mission mode (take-off to 0.8--1.0\,m, hover,
task, smooth return, hover, landing). Sizes and speeds are scale factors on the pattern definitions (size 1.5;
speed 1 $\approx$ 0.3\,m/s along the path).

\begin{table}[H]\centering\small
\caption{Tasks.}
\label{tab:tasks}
\begin{tabular}{lll}\toprule
Task & Shape & Size / speed\\\midrule
vcircle & vertical circle, radius 0.25\,m (x--z plane) & 1.5 / 1.5\\
dhelix & descending helix: circle r 0.4\,m, one turn down 0.5\,m, one back up & 1.5 / 1.5\\
vsine & forward 0.3\,m/s, height $0.15\sin(2\pi x/0.8)$ & 1.5 / 1.5\\
fast circle & horizontal circle r 0.4\,m, 2 laps & 1.5 / 2.5\\
lissa32 & Lissajous 3:2, $0.8\times0.6$\,m, 2 laps & 1.5 / 2.5\\
eight3d & 3D figure-eight ($x$ $0.4\sin a$, $y$ $0.2\sin 2a$, $z$ $0.15\sin a$), 2 laps & 1.5 / 2.5\\
helix 3x & circle r 0.4\,m with height wave $\pm0.15$\,m, 2 laps & 1.5 / 3\\
waypoints & 5 target jumps (0.5--0.7\,m), 3.5\,s dwell each & --\\
\bottomrule\end{tabular}
\end{table}

\section{How the metrics are calculated}
\label{sec:metrics}

\subsection{Data}
Each flight is logged on board at 50\,Hz (one sample every 20\,ms). For sample $i$ the log holds the position
estimate $\hat p_i$ of the onboard Kalman filter (Lighthouse~V2 + IMU), the current target $p^\star_i$ computed on board
by the mission, the error
\begin{equation}
e_i = p^\star_i - \hat p_i \qquad (\text{so } p^\star_i = \hat p_i + e_i),
\end{equation}
roll, pitch and yaw, the gyro rates $\omega_i$ and the four motor commands $m_{i,j} \in [0, 65535]$, written as
$u_{i,j} = m_{i,j}/65535 \in [0, 1]$. A metric is computed over the samples $i = 1, \dots, N$ of the task phase (the
pattern, or the waypoint legs) while the policy is active, unless stated otherwise.

\subsection{From flights to a table entry}
\begin{enumerate}
\item Each completed flight gives one value per metric.
\item The table entry for a policy and task is the mean over its completed flights of that task (normally three, one
per round). The per-policy values in the metric tables are the mean over tasks.
\item A flight that crashed, or was stopped by the operator before the pattern finished, gives no metric values. It
counts only through the crash rate (crashes / attempts) of that task.
\end{enumerate}

\subsection{Time (T)}
\begin{description}
\item[Lag] (patterns, s). The time shift between the drone and the target that brings them closest:
\begin{equation}
\tau^\ast = \arg\min_{\tau \in \{0, 0.04, \dots, 1.2\}\,\text{s}} \;\frac{1}{N - k}\sum_{i=k+1}^{N}
\big\| \hat p_i - p^\star_{i-k} \big\|, \qquad k = \tau / 20\,\text{ms}.
\end{equation}
A drone that flies the right path but late has a large tracking error and a large lag; a drone that is on time but
off the path has a large error and a small lag.
\item[WP arrival] (waypoints, s). The legs are the stretches between target jumps. For leg $\ell$, the target
$p^\star_\ell$ is the median of $p^\star_i$ over the leg (robust to the first samples, which can still carry the old
target), $d_i = \|\hat p_i - p^\star_\ell\|$, and the arrival time is the time from the jump to the first sample with
$d_i < 0.10$\,m. The flight value is the median over its legs.
\item[WP legs] (waypoints, \%). The share of legs that reach $d_i < 0.10$\,m before the next jump (higher is better).
\end{description}

\subsection{Precision (P)}
\begin{description}
\item[Tracking error] (patterns, cm). The mean 3D distance between the target and the drone at the same instant:
\begin{equation}
E = \frac{100}{N} \sum_{i=1}^{N} \|e_i\| = \frac{100}{N} \sum_{i=1}^{N} \sqrt{e_{x,i}^2 + e_{y,i}^2 + e_{z,i}^2}.
\end{equation}
The target is compared at the same time, so $E$ includes both distance from the path and delay along it. For example,
flying the exact path 0.2\,s late at 0.75\,m/s already gives $E \approx 15$\,cm. That is why lag is reported
separately.
\item[Height bias] (cm). $100\,\big|\tfrac{1}{N}\sum_i e_{z,i}\big|$: a constant offset above or below the target.
Up-and-down errors cancel; only a systematic offset remains.
\item[WP final error] (cm). Per leg, the mean of $d_i$ over the last 0.5\,s of the leg (where the drone should be
settled); median over legs.
\item[WP overshoot] (cm). Per leg, with $\hat u = (p^\star_\ell - \hat p_\text{start})/\|p^\star_\ell -
\hat p_\text{start}\|$ the direction of the jump, the largest distance past the target along that direction,
$100 \max\big(0, \max_i (\hat p_i - p^\star_\ell)\cdot \hat u\big)$; median over legs.
\end{description}

\subsection{Efficiency (E)}
\begin{description}
\item[Hover jitter.] Over the hover phases (before and after the task), the standard deviation of each motor command,
averaged over the four motors: $\tfrac{1}{4}\sum_j \operatorname{std}_i(u_{i,j})$. A steady hover holds the commands
nearly constant.
\item[Motor chatter] (\%). $100 \cdot \tfrac{1}{4(N-1)} \sum_{i=2}^{N}\sum_{j=1}^{4} |u_{i,j} - u_{i-1,j}|$: the mean
change of a motor command between consecutive samples, during the task.
\item[Wobble] ($^\circ$). Fast attitude oscillation. With $\bar\phi_i$ and $\bar\vartheta_i$ the centred 0.5\,s
(25-sample) moving averages of roll $\phi$ and pitch $\vartheta$,
\begin{equation}
W = \sqrt{\frac{1}{N'}\sum_i \Big[(\phi_i - \bar\phi_i)^2 + (\vartheta_i - \bar\vartheta_i)^2\Big]}.
\end{equation}
Slow tilting needed to follow the path stays in the moving average and is not counted.
\end{description}

\subsection{Safety (S)}
\begin{description}
\item[Tilt rms / max] ($^\circ$). Tilt $\alpha_i = \sqrt{\phi_i^2 + \vartheta_i^2}$; $\sqrt{\tfrac{1}{N}\sum_i
\alpha_i^2}$ and $\max_i \alpha_i$.
\item[Rotation rate rms / max] ($^\circ$/s). $\|\omega_i\|$ from the gyro; RMS and maximum.
\item[Motor saturation] (\%). The share of samples where any motor command is $u \le 0.05$ or $u \ge 0.95$: no room
left to correct.
\item[Yaw offset] ($^\circ$). $\tfrac{1}{N}\sum_i |\psi_i|$; the target yaw is 0.
\end{description}

\paragraph{Not used.} Battery sag and drain were measured but are left out: they depend on the pack and its charge, not
only on the policy.

\paragraph{Limits.} All position-based metrics use the onboard estimate $\hat p$, not an external ground truth. The
Lighthouse check in Section~\ref{sec:lighthouse} tests how much this matters.


\section{Ranking method}
\label{sec:ranking}
\begin{enumerate}
\item Per task, policies are first ordered by crash rate (crashes / attempts). Any crash places a policy below all
crash-free policies on that task.
\item Among equal crash rates, each metric is ranked across policies (place 1 = best; ties share the mean place). The
metrics are grouped by objective (time, precision, efficiency, safety; Section~\ref{sec:metrics}); a group's score is the
mean place of its metrics, and the task score is the mean of the four group scores. So each objective weighs one
quarter, regardless of how many metrics it has.
\item Overall score = mean task place over the eight tasks (lower is better). Wins = tasks placed first.
\end{enumerate}
The group columns of the ranking tables give each group's place averaged over the tasks (best in bold).
The metric grouping follows the reward groups of the earlier grouped study (time, precision, efficiency, safety); the
policies themselves were trained ungrouped.

'''

NOTES = r'''
\section{Data notes and caveats}
\label{sec:notes}
\begin{itemize}
\item \textbf{One seed per method and set.} Flight results compare single policies; seed-to-seed spread is only
available from simulation.
\item \textbf{Days and conditions.} The 9-objective set was flown on 6 December with the hard pattern return; the 16 and 20
sets on 7--9 December with the smooth return. The OS-NMF-PGA 9-objective policy was re-flown on 7 December under the
same conditions as the 16/20 sets (Table~\ref{tab:lighthouse}, ``9, re-fly''); the 9-objective ranking uses the
6 December flights, so the whole set is from one day.
\item \textbf{Stopped policies (not ranked).} Variant~E on 16 and 20 objectives, and UPGrad on 20 objectives, were stopped
under a rule fixed before flying (two crashes or brown-outs, or severe battery sag together with a motor near zero
more than 10\,\% of the time). In the 9-objective set, CAGrad, DualProj, SVD-PGA and Variant~E were stopped after
repeated crashes and flew fewer rounds; CAGrad and DualProj have no completed flight on some tasks, so their score is the mean over the tasks they have ($^\dagger$).
\item \textbf{Exclusions.} Two OS-NMF-PGA 16-objective lissa32 crashes caused by the old hard return (changed after
them), one Aligned-MTL 16-objective lissa32 flight (position-estimate drift into the desk), and drone condition-check
flights. Two flights stopped by the operator mid-pattern (SVD-PGA 16 lissa32, SVD-PGA 20 dhelix) count as crashes.
\item \textbf{Two airframes.} Part of the campaign used a second drone (drone B) after hardware issues. Its flights of
Aligned-MTL, UPGrad and SVD-PGA (16 objectives) had poor Lighthouse coverage. Table~\ref{tab:lighthouse} shows that
the error over covered samples differs from the all-sample error by about 1\,cm or less, and the estimate jumps on
re-acquisition are only 1--2\,cm above normal motion, so the dropouts did not visibly bias the scores. This is a
self-consistency check, not ground truth (no motion capture on these flights).
\item \textbf{Position-based metrics use the onboard estimate}, not external ground truth.
\end{itemize}

\end{document}
'''


def main(path):
    parts = [PRE]
    parts.append(r'\section{Results by objective set}')
    parts.append('Policies are compared only within their objective set. The sets are trained on different rewards, and the 9-objective set was flown on a different day with a different pattern return (Section~\\ref{sec:notes}), so there is no ranking across sets.')
    for s, n in (('9', '9'), ('16', '16'), ('20', '20')):
        parts.append(r'\subsection{' + n + ' objectives}')
        parts.append(ranking_table(S + f'obj{s}.txt', f'{n}-objective set: objective-grouped ranking. Score = mean task place; group columns = mean group place over tasks (lower is better).', f'tab:rank-{s}'))
        parts.append(metrics_table(S + f'obj{s}.txt', f'{n}-objective set: metric averages over completed flights, best in bold', f'tab:met-{s}'))
    parts.append(r'\section{Consistency across objective sets}')
    parts.append('A method that wins one set can do poorly on another. Table~\\ref{tab:consistency} lists each method\'s place in all three sets.')
    parts.append(consistency())
    parts.append(r'\section{Lighthouse coverage check}' + '\n' + r'\label{sec:lighthouse}')
    parts.append(lh_table())
    parts.append(NOTES)
    open(path, 'w').write('\n\n'.join(parts))


if __name__ == '__main__':
    main(sys.argv[1])
