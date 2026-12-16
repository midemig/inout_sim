"""Summary of the generated bench sequences (<out>/seq_XXX): per sequence, the ground-truth timeline and the error
of the simulated GNSS (/gps/fix against /gnss_sim/truth, the antenna's true position) per in / covered / out class.

    python3 bench/summarize.py [--out ~/inout_data/bench] [--md <out>/summary.md]
"""
import argparse
import glob
import os
import sys

import numpy as np
import yaml

GNSS_SIM = os.environ.get('GNSS_SIM', os.path.expanduser('~/gnss_sim_ws/src/gnss_sim'))
sys.path[:0] = [os.path.join(GNSS_SIM, 'gnss_sim_core'), os.path.join(GNSS_SIM, 'gnss_sim_tools')]
CLASSES = ('out', 'covered', 'in')


def gnss_errors(seq_dir, frame):
    """t, horizontal error (nan without fix), reported horizontal sigma per /gps/fix epoch."""
    from gnss_sim_tools.bagio import read_messages
    fix, truth = {}, {}
    for topic, _, m in read_messages(os.path.join(seq_dir, 'bag'), ['/gps/fix', '/gnss_sim/truth']):
        t = round(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, 3)
        if topic == '/gps/fix':
            fix[t] = m
        else:
            truth[t] = np.array([m.point.x, m.point.y, m.point.z])
    rows = []
    for t in sorted(set(fix) & set(truth)):
        m = fix[t]
        if m.status.status < 0:
            rows.append((t, np.nan, np.nan))
            continue
        enu = frame.geodetic2enu(m.latitude, m.longitude, m.altitude)
        rows.append((t, float(np.hypot(*(np.asarray(enu)[:2] - truth[t][:2]))),
                     float(np.sqrt(m.position_covariance[0] + m.position_covariance[4]))))
    return np.array(rows).reshape(-1, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.expanduser('~/inout_data/bench'))
    ap.add_argument('--md')
    a = ap.parse_args()
    from gnss_sim_core.config import load_config
    from gnss_sim_core.frames import LocalFrame
    o = load_config(os.path.join(GNSS_SIM, 'config', 'urjc.yaml'))['origin']
    frame = LocalFrame(o['lat'], o['lon'], o['h'])
    lines = ['# INOUT bench: generated sequences', '',
             'GNSS: simulated receiver (gnss_sim, ZED-F9P profile, navigation filter) vs the true antenna position. '
             'Horizontal error median / p95 [m] per class; fix: share of epochs with a fix; 1σ: share of epochs '
             'inside the reported horizontal sigma.', '',
             '| seq | category | date UTC | duration [s] | in / covered / out [s] | transitions | out: med / p95 | '
             'covered: med / p95 | in: med / p95 | fix in | 1σ | bag [MB] |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|']
    pooled = {c: [] for c in CLASSES}
    for d in sorted(glob.glob(os.path.join(a.out, 'seq_*'))):
        if not os.path.exists(os.path.join(d, 'meta.yaml')):
            continue
        m = yaml.safe_load(open(os.path.join(d, 'meta.yaml')))
        lab = np.genfromtxt(os.path.join(d, 'labels.csv'), delimiter=',', names=True, dtype=None, encoding=None)
        E = gnss_errors(d, frame)
        k = np.clip(np.searchsorted(lab['t'], E[:, 0]), 0, len(lab) - 1)
        cls = lab['class'][k]
        dur = {c: sum(b - a_ for k_, a_, b in m['segments_gt'] if k_ == c) for c in CLASSES}
        trans = sum(1 for x, y in zip(m['segments_gt'][:-1], m['segments_gt'][1:]) if 'in' in (x[0], y[0]))
        cells = []
        for c in CLASSES:
            e = E[cls == c, 1]
            pooled[c].append(E[cls == c])
            ok = e[np.isfinite(e)]
            cells.append('%.1f / %.1f' % (np.median(ok), np.percentile(ok, 95)) if len(ok) else '–')
        ein = E[cls == 'in', 1]
        fix_in = '%.0f %%' % (100 * np.mean(np.isfinite(ein))) if len(ein) else '–'
        okm = np.isfinite(E[:, 1])
        in1 = '%.0f %%' % (100 * np.mean(E[okm, 1] <= E[okm, 2])) if okm.any() else '–'
        lines.append('| %s | %s | %s | %.0f | %.0f / %.0f / %.0f | %d | %s | %s | %s | %s | %s | %.0f |' % (
            m['id'], m['category'], m['utc_start'][:16].replace('T', ' '), m['duration_s'], dur['in'],
            dur['covered'], dur['out'], trans, *cells, fix_in, in1, m['bag_size_mb']))
    lines += ['', '## Pooled', '', '| class | epochs | fix | median [m] | p95 [m] | inside 1σ |', '|---|---|---|---|---|---|']
    for c in CLASSES:
        E = np.concatenate(pooled[c]) if pooled[c] else np.zeros((0, 3))
        ok = np.isfinite(E[:, 1])
        if not len(E):
            continue
        lines.append('| %s | %d | %.0f %% | %.2f | %.1f | %.0f %% |' % (
            c, len(E), 100 * ok.mean(), np.median(E[ok, 1]), np.percentile(E[ok, 1], 95),
            100 * np.mean(E[ok, 1] <= E[ok, 2])))
    text = '\n'.join(lines) + '\n'
    open(a.md or os.path.join(a.out, 'summary.md'), 'w').write(text)
    print(text)


if __name__ == '__main__':
    main()
