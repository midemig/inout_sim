#!/usr/bin/env python3
"""Adds an emulated GNSS receiver to a simulation bag after the fact, from its ground truth: the
data-driven profiles (inout_sim/gnss_model.py, as gnss_emulator does online), so that one Gazebo run
gives as many GNSS realizations (seeds, session biases) as wanted.

Copies the sqlite3 bag and inserts /gps/<profile>/fix (NavSatFix) and /gps/<profile>/emulator
(gnss_emulator's debug array) at 1 Hz of simulated time, from /ground_truth/odom.

usage: python3 -P add_gnss.py <bag dir> <out dir> [--profile urjc_data] [--seed 1]
         [--session-bias X Y] [--antenna -0.24 0.095 0.383] [--regions config/urjc_gi1_regions.yaml]
"""

import argparse
import shutil
import sqlite3
from pathlib import Path

import numpy as np
import yaml
from nav_msgs.msg import Odometry
from rclpy.serialization import deserialize_message, serialize_message
from sensor_msgs.msg import NavSatFix, NavSatStatus
from std_msgs.msg import Float64MultiArray

PKG = Path(__file__).resolve().parents[1]
import sys  # noqa: E402
sys.path.insert(0, str(PKG))
from inout_sim.gnss_emulator import MapFrame  # noqa: E402
from inout_sim.gnss_model import DataDrivenGnss, GnssEnvGrid  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('bag', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--profile', default='urjc_data')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--session-bias', type=float, nargs=2)
    ap.add_argument('--antenna', type=float, nargs=3, default=[-0.24, 0.095, 0.383])
    ap.add_argument('--regions', type=Path, default=PKG / 'config/urjc_gi1_regions.yaml')
    a = ap.parse_args()
    P = yaml.safe_load(open(PKG / 'config/gnss_profiles.yaml'))[a.profile]
    R = yaml.safe_load(open(a.regions))
    env = GnssEnvGrid(PKG / 'config' / R.get('env_grid', P['env_grid']))
    o = R['origin']
    mf = MapFrame(o['latitude'], o['longitude'], o['altitude'])
    model = DataDrivenGnss(P, np.random.default_rng(a.seed))
    if a.session_bias:
        model.b0 = np.array(a.session_bias, float)
    a.out.mkdir(parents=True, exist_ok=False)
    db = sorted(a.bag.glob('*.db3'))[0]
    shutil.copy(db, a.out / db.name)
    meta = yaml.safe_load(open(a.bag / 'metadata.yaml'))
    con = sqlite3.connect(str(a.out / db.name))
    ids = dict(con.execute('SELECT name, id FROM topics').fetchall())
    gt = []
    for ts, data in con.execute('SELECT timestamp, data FROM messages WHERE topic_id = ? ORDER BY timestamp',
                                (ids['/ground_truth/odom'],)):
        m = deserialize_message(data, Odometry)
        p, q = m.pose.pose.position, m.pose.pose.orientation
        yaw = np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        gt.append((ts, p.x, p.y, p.z, yaw))
    gt = np.array(gt)
    t = gt[:, 0] * 1e-9
    new = {}
    # the new topics take the ground truth's QoS (rosbag2 needs a list of profiles)
    qos_db = con.execute('SELECT offered_qos_profiles FROM topics WHERE name = ?', ('/ground_truth/odom',)).fetchone()[0]
    info = meta['rosbag2_bagfile_information']
    qos_meta = next(x['topic_metadata']['offered_qos_profiles'] for x in info['topics_with_message_count']
                    if x['topic_metadata']['name'] == '/ground_truth/odom')
    for name, typ in ((f'/gps/{a.profile}/fix', 'sensor_msgs/msg/NavSatFix'),
                      (f'/gps/{a.profile}/emulator', 'std_msgs/msg/Float64MultiArray')):
        cols = [r[1] for r in con.execute('PRAGMA table_info(topics)')]
        row = dict(name=name, type=typ, serialization_format='cdr', offered_qos_profiles=qos_db)
        if 'type_description_hash' in cols:
            row['type_description_hash'] = ''
        con.execute(f"INSERT INTO topics ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})", list(row.values()))
        new[name] = con.execute('SELECT id FROM topics WHERE name = ?', (name,)).fetchone()[0]
    rows, last = [], None
    for te in np.arange(t[0] + 1.0, t[-1], 1.0 / P['rate']):
        i = int(np.searchsorted(t, te))
        x, y, z = (np.interp(te, t, gt[:, k]) for k in (1, 2, 3))
        yaw = gt[min(i, len(gt) - 1), 4]
        ax = x + np.cos(yaw) * a.antenna[0] - np.sin(yaw) * a.antenna[1]
        ay = y + np.sin(yaw) * a.antenna[0] + np.cos(yaw) * a.antenna[1]
        roof, sky = env.at(ax, ay, z)
        err, sigma, b, e = model.step(1.0 / P['rate'] if last is None else te - last, roof, sky)
        last = te
        stamp = int(te * 1e9)
        f = NavSatFix()
        f.header.stamp.sec, f.header.stamp.nanosec = divmod(stamp, 1_000_000_000)
        f.header.frame_id = 'gps_link'
        f.latitude, f.longitude, f.altitude = mf.to_geo(ax + err[0], ay + err[1], z + a.antenna[2])
        f.status.status = NavSatStatus.STATUS_FIX
        f.status.service = NavSatStatus.SERVICE_GPS
        f.position_covariance = [sigma ** 2, 0.0, 0.0, 0.0, sigma ** 2, 0.0, 0.0, 0.0, (1.5 * sigma) ** 2]
        f.position_covariance_type = NavSatFix.COVARIANCE_TYPE_DIAGONAL_KNOWN
        rows.append((new[f'/gps/{a.profile}/fix'], stamp, serialize_message(f)))
        d = Float64MultiArray(data=[te, 1.0 if roof else 0.0, model.t_in if roof else 0.0, *b, *e,
                                    0.0, 0.0, 0.0, 0.0, sigma, 1.0, ax, ay])
        rows.append((new[f'/gps/{a.profile}/emulator'], stamp, serialize_message(d)))
    con.executemany('INSERT INTO messages (topic_id, timestamp, data) VALUES (?, ?, ?)', rows)
    con.commit()
    con.close()
    for name, typ in ((f'/gps/{a.profile}/fix', 'sensor_msgs/msg/NavSatFix'),
                      (f'/gps/{a.profile}/emulator', 'std_msgs/msg/Float64MultiArray')):
        info['topics_with_message_count'].append(dict(topic_metadata=dict(
            name=name, type=typ, serialization_format='cdr', offered_qos_profiles=qos_meta,
            type_description_hash=''), message_count=len(rows) // 2))
    info['message_count'] += len(rows)
    for f in info.get('files', []):
        f['message_count'] = info['message_count']
    yaml.safe_dump(meta, open(a.out / 'metadata.yaml', 'w'), sort_keys=False)
    print(f'{a.out}: {len(rows) // 2} fixes of {a.profile} (seed {a.seed}, session bias '
          f'({model.b0[0]:+.2f}, {model.b0[1]:+.2f}) m)')


if __name__ == '__main__':
    main()
