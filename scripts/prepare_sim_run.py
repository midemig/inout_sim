#!/usr/bin/env python3
"""Prepares a recorded INOUT simulation run (ros2 launch inout_sim sim.launch.py bag:=...) for
EasyNav and the analyses, as the datasets' sequences:

- <out>/<name>_gt.tum: ground truth of base_footprint in the map frame (= Gazebo's world)
- <out>/<name>_viewpoints.pcd: the LiDAR clouds at the ground-truth poses (0.1 m, with viewpoints),
  then the NavMap (ground only) and Bonxai maps with navmap_from_viewpoints (--maps)
- <out>/<name>_<profile>.npz: per GNSS profile, the fixes in the map frame with their reported
  deviations and the emulator's components (for gnss_transitions.py's 'sim' loader)

usage: prepare_sim_run.py --bag <bag dir> --name <name> --world <corridor|campus> --out <dir> [--maps]
"""

import argparse
import math
import os
import sqlite3
import subprocess
from pathlib import Path

import numpy as np
import yaml
from rosbags.typesys import Stores, get_typestore
from scipy.spatial.transform import Rotation

TS = get_typestore(Stores.LATEST)
LIDAR_IN_BASE = np.array([0.1, 0.0, 0.9])


def messages(db, topic, typ):
    rows = db.execute('SELECT m.timestamp, m.data FROM messages m JOIN topics t ON m.topic_id = t.id '
                      'WHERE t.name = ? ORDER BY m.timestamp', (topic,)).fetchall()
    for t, d in rows:
        yield t * 1e-9, TS.deserialize_cdr(d, typ)


def stamp(h):
    return h.stamp.sec + 1e-9 * h.stamp.nanosec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bag', required=True, type=Path)
    ap.add_argument('--name', required=True)
    ap.add_argument('--world', required=True)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--every', type=int, default=3)
    ap.add_argument('--maps', action='store_true')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(str(sorted(args.bag.glob('*.db3'))[0]))
    gt = []
    for _, m in messages(db, '/ground_truth/odom', 'nav_msgs/msg/Odometry'):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        gt.append((stamp(m.header), p.x, p.y, p.z, q.x, q.y, q.z, q.w))
    gt = np.array(gt)
    gt = gt[np.r_[True, np.diff(gt[:, 0]) > 0]]
    np.savetxt(args.out / f'{args.name}_gt.tum', gt, fmt='%.6f',
               header='t x y z qx qy qz qw: base_footprint in the map frame (simulation ground truth)')
    print(f'{args.name}: {len(gt)} ground-truth poses, {gt[-1, 0] - gt[0, 0]:.0f} s')

    # GNSS profiles
    topics = [r[0] for r in db.execute('SELECT name FROM topics')]
    for t in sorted(topics):
        if not (t.startswith('/gps/') and t.endswith('/emulator')):
            continue
        prof = t.split('/')[2]
        E = np.array([m.data for _, m in messages(db, t, 'std_msgs/msg/Float64MultiArray')])
        F = [(stamp(m.header), m.status.status, m.latitude, m.longitude, m.position_covariance[0],
              m.position_covariance[4]) for _, m in messages(db, f'/gps/{prof}/fix', 'sensor_msgs/msg/NavSatFix')]
        F = np.array(F)
        # the emulator's own truth and components (same epochs as the fixes, in order)
        n = min(len(E), len(F))
        E, F = E[:n], F[:n]
        err = E[:, 3:5] + E[:, 5:7] + E[:, 7:9] + E[:, 9:11]
        fix_xy = E[:, 13:15] + err
        valid = E[:, 12] > 0.5
        fix_xy[~valid] = np.nan
        sig = np.sqrt(F[:, 4:6])
        np.savez(args.out / f'{args.name}_{prof}.npz', t=F[:, 0], fix_xy=fix_xy, sig=sig, valid=valid,
                 truth=E[:, 13:15], c=E[:, 3:5], m=E[:, 5:7], d=E[:, 7:9], w=E[:, 9:11],
                 covered=E[:, 1], t_in=E[:, 2])
        print(f'  {prof}: {n} fixes, {valid.mean() * 100:.0f} % with a solution, '
              f'RMS {np.sqrt(np.nanmean(np.sum(err[valid] ** 2, 1))):.2f} m')

    # LiDAR clouds at the ground-truth poses
    pts, vps = [], []
    rot = Rotation.from_quat(gt[:, 4:8])
    for k, (_, m) in enumerate(messages(db, '/points', 'sensor_msgs/msg/PointCloud2')):
        if k % args.every:
            continue
        ts = stamp(m.header)
        if ts < gt[0, 0] or ts > gt[-1, 0]:
            continue
        n = m.width * m.height
        off = {f.name: f.offset for f in m.fields}
        a = np.frombuffer(m.data, dtype=np.uint8).reshape(n, m.point_step)
        xyz = np.stack([a[:, off[c]:off[c] + 4].copy().view('<f4')[:, 0] for c in 'xyz'], 1).astype(np.float64)
        r = np.linalg.norm(xyz, axis=1)
        xyz = xyz[np.isfinite(r) & (r > 0.5) & (r < 40)]
        i = np.searchsorted(gt[:, 0], ts).clip(1, len(gt) - 1)
        R = rot[i].as_matrix()
        p = gt[i, 1:4]
        w = (xyz + LIDAR_IN_BASE) @ R.T + p
        key = np.unique(np.floor(w / 0.1).astype(np.int64), axis=0, return_index=True)[1]
        pts.append(w[key].astype(np.float32))
        vps.append(np.tile(R @ LIDAR_IN_BASE + p, (len(key), 1)).astype(np.float32))
    pts, vps = np.concatenate(pts), np.concatenate(vps)
    key = np.unique(np.floor(pts / 0.1).astype(np.int64), axis=0, return_index=True)[1]
    data = np.concatenate([pts[key], vps[key]], 1).astype(np.float32)
    hdr = ('# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\nFIELDS x y z vp_x vp_y vp_z\n'
           'SIZE 4 4 4 4 4 4\nTYPE F F F F F F\nCOUNT 1 1 1 1 1 1\nWIDTH %d\nHEIGHT 1\n'
           'VIEWPOINT 0 0 0 1 0 0 0\nPOINTS %d\nDATA binary\n' % (len(data), len(data)))
    vp_file = args.out / f'{args.name}_viewpoints.pcd'
    with open(vp_file, 'wb') as f:
        f.write(hdr.encode())
        f.write(data.tobytes())
    print(f'  map cloud: {len(data)} points')

    if args.maps:
        ws = os.environ.get('INOUT_WS', '/home/migueldm/C_Easynav')
        tools = Path(ws) / 'src/easynav_inout_localization/tools/i2nav_tools'
        ground = args.out / f'{args.name}_ground.pcd'
        subprocess.run(['python3', '-P', str(tools / 'make_ground_cloud.py'), '--cloud', str(vp_file),
                        '--gt', str(args.out / f'{args.name}_gt.tum'), '--out', str(ground)],
                       check=True, env=dict(os.environ, PYTHONPATH=str(tools)))
        sh = ('set +u; source /opt/ros/rolling/setup.bash; source ' + ws + '/install/setup.bash; '
              f'ros2 run easynav_hybrid_localizer navmap_from_viewpoints --input {ground} '
              f'--navmap {args.out / (args.world + ".navmap")} && '
              f'ros2 run easynav_hybrid_localizer navmap_from_viewpoints --input {vp_file} '
              f'--bonxai {args.out / (args.world + "_bonxai.pcd")}')
        subprocess.run(['bash', '-c', sh], check=True)


if __name__ == '__main__':
    main()
