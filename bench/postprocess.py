"""Post-process one raw bench recording into the final sequence:

    python3 bench/postprocess.py <raw bag dir> <route yaml> <out dir>

- /front_laser/points decimated to 10 Hz (the real Helios rate; the simulated sensor runs at 20 Hz);
- the first 5 s after the spawn are dropped (the robot is dropped onto the ground);
- absolute ground truth from /ground_truth (base_footprint in the Gazebo world = ENU at the world's
  spherical coordinates): gt_world.tum and gt_map.tum (the URJC map frame: UTM 30N - origin), plus meta.yaml;
- in/out labels along the ground truth (labels.csv: t, class in {in, covered, out}; segments in meta.yaml);
- GNSS: the gnss_sim receiver (ZED-F9P profile, navigation filter, ephemerides / weather / true orbit-clock errors
  of the sequence's date) along the GT antenna at 1 Hz, on /gps/fix (sensor_msgs/NavSatFix, filter covariance),
  /gnss_sim/satellites (per satellite diagnostics) and /gnss_sim/truth; the sequence's date and start time
  (route meta) map the simulation clock to UTC;
- written as one zstd-compressed MCAP bag in <out>/bag (metadata.yaml by ros2 bag reindex); /clock at 100 Hz.
"""
import calendar
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import yaml

GNSS_SIM = os.environ.get('GNSS_SIM', os.path.expanduser('~/gnss_sim_ws/src/gnss_sim'))
sys.path[:0] = [os.path.join(GNSS_SIM, 'gnss_sim_core'), os.path.join(GNSS_SIM, 'gnss_sim_tools'),
                os.path.dirname(os.path.abspath(__file__))]

ANTENNA = np.array([-0.24, 0.095, 0.383])        # base_footprint -> gps_link (URJC robot)
SETTLE_S = 5.0
DROP = ('/gps/urjc_data/fix', '/gps/urjc_data/emulator', '/gps/fix')
DECIMATE = {'/front_laser/points': 2, '/clock': 10}        # 20 -> 10 Hz, 1 kHz -> 100 Hz


def quat_to_R(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def read_gt(raw):
    from gnss_sim_tools.bagio import read_messages
    rows = []
    for _, _, m in read_messages(raw, ['/ground_truth']):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        rows.append((m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, p.x, p.y, p.z, q.x, q.y, q.z, q.w))
    a = np.array(rows)
    _, k = np.unique(a[:, 0], return_index=True)
    return a[k]


def world_to_map(gt):
    from gnss_sim_tools import urjc
    fr = urjc.frames()
    c, s = np.cos(fr['map2world_conv_rad']), np.sin(fr['map2world_conv_rad'])
    xy = gt[:, 1:3] @ np.array([[c, s], [-s, c]]) + np.array(fr['map2world_t0'])      # inverse of map2world_xy
    yaw_off = fr['map2world_conv_rad']
    out = gt.copy()
    out[:, 1:3] = xy
    h = np.array([quat_mul([0, 0, np.sin(yaw_off / 2), np.cos(yaw_off / 2)], q) for q in gt[:, 4:8]])
    out[:, 4:8] = h
    return out


def quat_mul(a, b):
    x1, y1, z1, w1 = a
    x2, y2, z2, w2 = b
    return [w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2]


def labels(gt):
    import plan_bench
    cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'plan', 'grid_cache.npz')
    if os.path.exists(cache):
        G = dict(np.load(cache))
    else:
        G = plan_bench.build_grid()
        np.savez_compressed(cache, **{k: G[k] for k in ('roof', 'covered', 'occ')})
    ny, nx = G['roof'].shape
    ij = np.array([plan_bench.cell(p) for p in gt[:, 1:3]])
    i, j = np.clip(ij[:, 0], 0, ny - 1), np.clip(ij[:, 1], 0, nx - 1)
    ind = np.where(G['roof'][i, j], 2, np.where(G['covered'][i, j], 1, 0))
    cls = np.array([plan_bench.LABEL[k] for k in ind])
    segs = plan_bench.segments(gt[:, 0] - gt[0, 0], ind)
    return cls, segs


def gnss(gt, meta):
    from gnss_sim_core.config import load_config
    from gnss_sim_core.navfilter import ReceiverFilter
    from gnss_sim_core.scene import Scene
    from gnss_sim_core.simulator import GnssSimulator
    from gnss_sim_tools import bag_sim
    cfg = load_config(os.path.join(GNSS_SIM, 'config', 'urjc.yaml'),
                      {'seed': int(meta['seed']) % 100000, 'atmosphere': {'session_seed': int(meta['seed']) % 100000}})
    sim = GnssSimulator(cfg, scene=Scene.load_npz(os.path.join(GNSS_SIM, 'data', 'urjc', 'urjc_scene_v2.npz')))
    bag_sim.m_frame = sim.frame
    rf = ReceiverFilter(sim)
    hh, mm = (int(x) for x in meta['start_utc'].split(':'))
    y, mo, d = (int(x) for x in meta['date'].split('-'))
    utc0 = calendar.timegm((y, mo, d, hh, mm, 0))
    t = gt[:, 0]
    out = []
    for te in np.arange(np.ceil(t[0]), t[-1], 1.0):
        k = int(np.clip(np.searchsorted(t, te), 1, len(t) - 1))
        w = (te - t[k - 1]) / max(t[k] - t[k - 1], 1e-9)
        pos = (1 - w) * gt[k - 1, 1:4] + w * gt[k, 1:4]
        R = quat_to_R(gt[k, 4:8])
        ant = pos + R @ ANTENNA
        k2 = int(np.clip(np.searchsorted(t, te + 0.5), 1, len(t) - 1))
        k1 = int(np.clip(np.searchsorted(t, te - 0.5), 0, len(t) - 2))
        vel = (gt[k2, 1:4] - gt[k1, 1:4]) / max(t[k2] - t[k1], 1e-3)
        m, fo = rf.step(utc0 + (te - t[0]), ant, vel, ground_z=pos[2])
        out.append((te, ant, m, fo))
    return out, utc0


def write_bag(raw, out_dir, t_start, gnss_out):
    from mcap.writer import CompressionType, Writer
    from rosbags.typesys import Stores, get_typestore
    from gnss_sim_tools import bag_sim
    from gnss_sim_tools.bagio import read_raw
    store = get_typestore(Stores.ROS2_JAZZY)
    bag_dir = os.path.join(out_dir, 'bag')
    shutil.rmtree(bag_dir, ignore_errors=True)
    os.makedirs(bag_dir)
    path = os.path.join(bag_dir, 'bag_0.mcap')
    with open(path, 'wb') as fh:
        w = Writer(fh, compression=CompressionType.ZSTD)
        w.start(profile='ros2', library='inout_sim bench')
        chans, schemas, nlidar = {}, {}, {}
        n = 0

        def channel(topic, mtype, mdef):
            if topic not in chans:
                if mtype not in schemas:
                    schemas[mtype] = w.register_schema(name=mtype, encoding='ros2msg', data=mdef.encode())
                chans[topic] = w.register_channel(topic=topic, message_encoding='cdr', schema_id=schemas[mtype])
            return chans[topic]

        t0_ns = int(t_start * 1e9)
        for topic, mtype, mdef, log, data in read_raw(raw):
            if topic == '/tf_static':                   # latched at start-up: kept, moved to the first instant
                log = max(log, t0_ns)
            elif topic in DROP or log < t0_ns:
                continue
            if topic in DECIMATE:
                nlidar[topic] = nlidar.get(topic, 0) + 1
                if nlidar[topic] % DECIMATE[topic]:
                    continue
            w.add_message(channel(topic, mtype, mdef), log_time=log, publish_time=log, data=data, sequence=n)
            n += 1
        for name in ('sensor_msgs/msg/NavSatFix', 'diagnostic_msgs/msg/DiagnosticArray',
                     'geometry_msgs/msg/PointStamped'):
            schemas[name] = w.register_schema(name=name, encoding='ros2msg',
                                              data=store.generate_msgdef(name, ros_version=2)[0].encode())
        cf = w.register_channel('/gps/fix', 'cdr', schemas['sensor_msgs/msg/NavSatFix'])
        cd = w.register_channel('/gnss_sim/satellites', 'cdr', schemas['diagnostic_msgs/msg/DiagnosticArray'])
        ct = w.register_channel('/gnss_sim/truth', 'cdr', schemas['geometry_msgs/msg/PointStamped'])
        for te, ant, m, fo in gnss_out:
            if te < t_start:
                continue
            st = int(round(te * 1e9))
            log = st + 45_000_000                       # the real driver's reception latency (~45 ms)
            fix, diag, truth = bag_sim.to_msgs(store, m, st, 'gps_link', ant, 'world', fo)
            for ch, msg, typ in ((cf, fix, 'sensor_msgs/msg/NavSatFix'), (cd, diag, 'diagnostic_msgs/msg/DiagnosticArray'),
                                 (ct, truth, 'geometry_msgs/msg/PointStamped')):
                w.add_message(ch, log_time=log, publish_time=log, data=store.serialize_cdr(msg, typ), sequence=n)
                n += 1
        w.finish()
    if shutil.which('ros2'):
        subprocess.run(['ros2', 'bag', 'reindex', bag_dir, '-s', 'mcap'], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
    return path


def main(argv=None):
    raw, route, out = (argv or sys.argv[1:])[:3]
    os.makedirs(out, exist_ok=True)
    R = yaml.safe_load(open(route))
    meta = R['meta']
    t0 = time.time()
    gt = read_gt(raw)
    t_start = gt[0, 0] + SETTLE_S
    gt = gt[gt[:, 0] >= t_start]
    fmt = '%.3f %.4f %.4f %.4f %.6f %.6f %.6f %.6f'
    np.savetxt(os.path.join(out, 'gt_world.tum'), gt, fmt=fmt,
               header='t x y z qx qy qz qw: base_footprint in the Gazebo world (ENU at 40.283644, -3.821479, '
                      'h 730.25 m ellipsoidal), from /ground_truth')
    np.savetxt(os.path.join(out, 'gt_map.tum'), world_to_map(gt), fmt=fmt,
               header='t x y z qx qy qz qw: base_footprint in the URJC map frame (UTM 30N - (430170, 4459530))')
    cls, segs = labels(gt)
    with open(os.path.join(out, 'labels.csv'), 'w') as fh:
        fh.write('t,class\n')
        for ti, c in zip(gt[:, 0], cls):
            fh.write('%.3f,%s\n' % (ti, c))
    g, utc0 = gnss(gt, meta)
    path = write_bag(raw, out, t_start, g)
    herr = np.array([np.hypot(*fo.error_enu[:2]) for _, _, _, fo in g if fo.ok])
    info = dict(meta, sim_start=float(gt[0, 0]), sim_end=float(gt[-1, 0]), duration_s=float(gt[-1, 0] - gt[0, 0]),
                utc_start=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(utc0)),
                segments_gt=[[k, round(a, 1), round(b, 1)] for k, a, b in segs],
                gnss=dict(epochs=len(g), fix_rate=float(np.mean([fo.ok for *_, fo in g])),
                          herr_median_m=float(np.median(herr)) if len(herr) else None,
                          herr_p95_m=float(np.percentile(herr, 95)) if len(herr) else None),
                bag_size_mb=round(os.path.getsize(path) / 1e6, 1), postprocess_s=round(time.time() - t0, 1))
    yaml.safe_dump(info, open(os.path.join(out, 'meta.yaml'), 'w'), sort_keys=False)
    print(yaml.safe_dump(dict((k, info[k]) for k in ('id', 'duration_s', 'gnss', 'bag_size_mb', 'postprocess_s'))))


if __name__ == '__main__':
    main()
