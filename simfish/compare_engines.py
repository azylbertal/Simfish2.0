"""Compare behavioural statistics of two Simfish environment implementations.

Typical use: check that the pymunk-free physics core reproduces the statistics of the
original pymunk engine.

    python compare_engines.py --old /path/to/old/simfish --new /path/to/new/simfish \
        --config env_config/normal.yaml --actions actions_all_bouts_with_null.h5 \
        --episodes 20 --steps 1000

Each engine runs in its own subprocess (both trees contain a package called `simulation`),
with the same seeds and the same state-dependent policy: a simple prey-hunting heuristic
with random exploration, so captures, prey escapes, wall contacts and predator encounters
all occur. The policy only uses get_info(), so it works with both engines.

Per-episode metrics are compared with Welch's t-test (episodes are independent samples);
pooled per-step distributions are compared with a two-sample KS test.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np


# ----------------------------------------------------------------------------- worker
def read_config(path):
    import yaml
    with open(path) as f:
        cfg = yaml.safe_load(f)
    flat = {}
    for k, v in cfg.items():
        if isinstance(v, dict):
            for k2, v2 in v.items():
                flat[f"{k}_{k2}"] = v2
        else:
            flat[k] = v
    return flat


def synthetic_actions():
    rng = np.random.default_rng(0)
    acts = []
    for i in range(13):
        mean = np.array([rng.uniform(0.5, 3.0), rng.uniform(-1, 1)])
        acts.append(dict(name=f"a{i}", mean=mean, cov=np.diag([0.1, 0.05]), is_capture=i < 2))
    return acts


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def choose_action(info, actions, rng, eps):
    """Hunting heuristic: capture swim when a prey is close and ahead, otherwise turn towards
    the nearest prey; random action with probability eps."""
    n = len(actions)
    if rng.random() < eps:
        return int(rng.integers(n))
    fx, fy, fa = info['fish_x'][0], info['fish_y'][0], info['fish_angle'][0]
    px, py = np.asarray(info['prey_x'][0], float), np.asarray(info['prey_y'][0], float)
    if px.size == 0:
        return int(rng.integers(n))
    d = np.hypot(px - fx, py - fy)
    i = int(np.argmin(d))
    rel = wrap(np.arctan2(py[i] - fy, px[i] - fx) - fa)
    capture = [k for k, a in enumerate(actions) if a['is_capture']]
    other = [k for k, a in enumerate(actions) if not a['is_capture']]
    if d[i] < 25 and abs(rel) < 0.4 and capture:
        return int(capture[int(rng.integers(len(capture)))])
    if d[i] < 400:
        angles = np.array([actions[k]['mean'][1] for k in other])
        return int(other[int(np.argmin(np.abs(angles - rel)))])
    return int(rng.integers(n))


def run_worker(args):
    import contextlib
    import io
    sys.path.insert(0, args.worker)
    sys.path.insert(0, os.path.join(args.worker, 'simulation'))
    from simulation import BaseEnvironment, Actions

    cfg = read_config(args.config)
    if args.actions:
        acts = Actions()
        acts.from_hdf5(args.actions)
        actions = acts.get_all_actions()
    else:
        actions = synthetic_actions()

    W, H = cfg['arena_width'], cfg['arena_height']
    episodes = []
    pooled = {k: [] for k in ['fish_step_dist', 'fish_turn', 'prey_step_dist', 'prey_edge_dist']}
    total_time, total_steps = 0.0, 0
    for ep in range(args.episodes):
        env = BaseEnvironment(env_variables=cfg, actions=actions, seed=args.seed + ep)
        rng = np.random.default_rng(10_000 + args.seed + ep)
        m = dict(steps=0, captures=0, capture_attempts=0, wall_touches=0, pred_spawns=0,
                 pred_caught=0, pred_avoided=0, fish_dist=0.0, abs_turn=0.0, prey_speed=[],
                 prey_near_wall=[], prey_count=[], nearest_prey=[], cause=None)
        sink = io.StringIO()
        with contextlib.redirect_stdout(sink):
            env.reset()
            info = env.get_info()
            prev_ids = list(env.prey_identifiers)
            prev_xy = np.c_[info['prey_x'][0], info['prey_y'][0]]
            prev_wall = env.wall_associated_reward
            had_pred = False
            for t in range(args.steps):
                a = choose_action(info, actions, rng, args.eps)
                m['capture_attempts'] += int(actions[a]['is_capture'])
                t0 = time.perf_counter()
                ts = env.step(a)
                total_time += time.perf_counter() - t0
                total_steps += 1
                new = env.get_info()
                m['steps'] += 1
                m['captures'] += int(new['event_consumed_prey'][0])
                m['pred_caught'] += int(new['event_captured_by_predator'][0])
                m['pred_avoided'] += int(new['event_survived_predator'][0])
                if env.wall_associated_reward != prev_wall:
                    m['wall_touches'] += 1
                    prev_wall = env.wall_associated_reward
                has_pred = new['predator_x'][0] != 0
                m['pred_spawns'] += int(has_pred and not had_pred)
                had_pred = has_pred
                sd = float(np.hypot(new['fish_x'][0] - info['fish_x'][0], new['fish_y'][0] - info['fish_y'][0]))
                tr = float(abs(wrap(new['fish_angle'][0] - info['fish_angle'][0])))
                m['fish_dist'] += sd
                m['abs_turn'] += tr
                pooled['fish_step_dist'].append(sd)
                pooled['fish_turn'].append(tr)
                xy = np.c_[new['prey_x'][0], new['prey_y'][0]]
                ids = list(env.prey_identifiers)
                if len(ids):
                    pos = {pid: k for k, pid in enumerate(prev_ids)}
                    common = [(pos[pid], k) for k, pid in enumerate(ids) if pid in pos]
                    if common:
                        o, n_ = np.array(common).T
                        sp = np.hypot(*(xy[n_] - prev_xy[o]).T)
                        m['prey_speed'].append(float(sp.mean()))
                        if t % 10 == 0:
                            pooled['prey_step_dist'].extend(sp.tolist())
                    edge = np.minimum.reduce([xy[:, 0], W - xy[:, 0], xy[:, 1], H - xy[:, 1]])
                    m['prey_near_wall'].append(float((edge < 20).mean()))
                    if t % 10 == 0:
                        pooled['prey_edge_dist'].extend(edge.tolist())
                    m['nearest_prey'].append(float(np.hypot(xy[:, 0] - new['fish_x'][0], xy[:, 1] - new['fish_y'][0]).min()))
                m['prey_count'].append(len(ids))
                prev_ids, prev_xy, info = ids, xy, new
                if ts.last():
                    m['cause'] = env.recent_cause_of_death
                    break
        for k in ['prey_speed', 'prey_near_wall', 'prey_count', 'nearest_prey']:
            m[k] = float(np.mean(m[k])) if m[k] else float('nan')
        episodes.append(m)
        print(f"  [{os.path.basename(os.path.normpath(args.worker))}] episode {ep + 1}/{args.episodes}: "
              f"{m['steps']} steps, {m['captures']} captures, {m['wall_touches']} wall touches",
              file=sys.stderr, flush=True)
    with open(args.out, 'w') as f:
        json.dump(dict(episodes=episodes, pooled=pooled, ms_per_step=1000 * total_time / max(total_steps, 1)), f)


# ----------------------------------------------------------------------------- driver
PER_STEP = [  # (label, numerator key, normalise by steps?)
    ('captures / 1000 steps', 'captures', True),
    ('capture success rate', None, False),
    ('wall touches / 1000 steps', 'wall_touches', True),
    ('predator spawns / episode', 'pred_spawns', False),
    ('predator caught fish / episode', 'pred_caught', False),
    ('predator avoided / episode', 'pred_avoided', False),
    ('fish distance / step (px)', 'fish_dist', True),
    ('fish |turn| / step (rad)', 'abs_turn', True),
    ('prey speed (px/step)', 'prey_speed', False),
    ('prey within 20 px of wall (frac)', 'prey_near_wall', False),
    ('prey count', 'prey_count', False),
    ('nearest prey distance (px)', 'nearest_prey', False),
    ('episode length (steps)', 'steps', False),
]


def episode_values(eps, key, per_step):
    out = []
    for e in eps:
        if key is None:
            out.append(e['captures'] / e['capture_attempts'] if e['capture_attempts'] else np.nan)
        elif per_step:
            out.append(1000 * e[key] / e['steps'] if key in ('captures', 'wall_touches') else e[key] / e['steps'])
        else:
            out.append(e[key])
    return np.array(out, dtype=float)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--old', help='simfish directory of the reference engine')
    p.add_argument('--new', help='simfish directory of the engine under test')
    p.add_argument('--config', required=True, help='environment yaml')
    p.add_argument('--actions', default=None, help='actions .h5 (default: synthetic actions)')
    p.add_argument('--episodes', type=int, default=20)
    p.add_argument('--steps', type=int, default=1000)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--eps', type=float, default=0.3, help='random-action probability of the policy')
    p.add_argument('--alpha', type=float, default=0.01, help='significance level for flagging')
    p.add_argument('--worker', help=argparse.SUPPRESS)
    p.add_argument('--out', help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker:
        return run_worker(args)

    from scipy import stats
    if args.actions is None:
        print("note: no --actions given, using 13 synthetic actions", file=sys.stderr)
    tmp = tempfile.mkdtemp()
    procs, outs = [], {}
    for name, d in (('old', args.old), ('new', args.new)):
        outs[name] = os.path.join(tmp, name + '.json')
        cmd = [sys.executable, os.path.abspath(__file__), '--worker', os.path.abspath(d), '--out', outs[name],
               '--config', os.path.abspath(args.config), '--episodes', str(args.episodes),
               '--steps', str(args.steps), '--seed', str(args.seed), '--eps', str(args.eps)]
        if args.actions:
            cmd += ['--actions', os.path.abspath(args.actions)]
        procs.append(subprocess.Popen(cmd, cwd=tmp))   # cwd=tmp so neither tree shadows the other
    if any(pr.wait() for pr in procs):
        sys.exit("a worker failed")
    R = {k: json.load(open(v)) for k, v in outs.items()}

    print(f"\n{'metric':36s} {'old (mean ± sem)':>22s} {'new (mean ± sem)':>22s} {'p (Welch)':>10s}")
    print('-' * 94)
    for label, key, per_step in PER_STEP:
        a = episode_values(R['old']['episodes'], key, per_step)
        b = episode_values(R['new']['episodes'], key, per_step)
        a, b = a[~np.isnan(a)], b[~np.isnan(b)]
        sem = lambda x: x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
        pval = stats.ttest_ind(a, b, equal_var=False).pvalue if len(a) > 1 and len(b) > 1 else np.nan
        flag = '  <-- differs' if pval < args.alpha else ''
        print(f"{label:36s} {a.mean():12.4g} ± {sem(a):<8.3g} {b.mean():12.4g} ± {sem(b):<8.3g} {pval:10.3g}{flag}")
    print(f"\n{'distribution (pooled over steps)':36s} {'KS stat':>10s} {'p':>10s}")
    print('-' * 60)
    for k in R['old']['pooled']:
        a, b = np.array(R['old']['pooled'][k]), np.array(R['new']['pooled'][k])
        if len(a) and len(b):
            ks = stats.ks_2samp(a, b)
            print(f"{k:36s} {ks.statistic:10.4f} {ks.pvalue:10.3g}")
    causes = lambda r: {c: sum(e['cause'] == c for e in r['episodes']) for c in {e['cause'] for e in r['episodes']}}
    print(f"\nepisode end causes  old: {causes(R['old'])}   new: {causes(R['new'])}")
    print(f"env.step time       old: {R['old']['ms_per_step']:.2f} ms   new: {R['new']['ms_per_step']:.2f} ms   "
          f"speedup x{R['old']['ms_per_step'] / R['new']['ms_per_step']:.1f}")
    print("\nNote: the pooled KS tests treat steps as independent, so they over-state significance;"
          "\nthe per-episode Welch tests are the reliable ones.")


if __name__ == '__main__':
    main()
