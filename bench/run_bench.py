"""Run bench sequences in Gazebo, record them and post-process them:

    python3 bench/run_bench.py [--seqs seq_001 seq_002 ... | --list plan/pilot.txt] [--jobs 2]
                               [--out ~/inout_data/bench] [--keep-raw]

Each job runs the campus with the route (gnss:=false: GNSS comes from gnss_sim in the post-process) in its own
ROS domain and Gazebo partition, records the raw topics in MCAP until the route is completed, and then runs
postprocess.py (final bag, ground truth, labels, GNSS) and deletes the raw bag. Already finished sequences
(meta.yaml in their folder) are skipped. Logs in <out>/logs.
"""
import argparse
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
TOPICS = ['/front_laser/points', '/imu/data', '/robotnik_base_control/odom', '/tf', '/tf_static', '/ground_truth',
          '/joint_states', '/clock']
PY = os.environ.get('GNSS_SIM_PYTHON', os.path.expanduser('~/gnss_sim_ws/.venv/bin/python'))


def stop(p, sig=signal.SIGINT, wait=30):
    if p.poll() is not None:
        return
    try:
        os.killpg(p.pid, sig)
        p.wait(wait)
    except (subprocess.TimeoutExpired, ProcessLookupError):
        try:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait(10)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            pass


def run_one(seq, slot, args):
    route = os.path.join(HERE, 'plan', seq + '.yaml')
    out = os.path.join(args.out, seq)
    if os.path.exists(os.path.join(out, 'meta.yaml')):
        return seq, 'skipped'
    meta = yaml.safe_load(open(route))['meta']
    raw = os.path.join(args.out, 'raw', seq)
    subprocess.run(['rm', '-rf', raw])
    os.makedirs(os.path.dirname(raw), exist_ok=True)
    logs = os.path.join(args.out, 'logs')
    os.makedirs(logs, exist_ok=True)
    env = dict(os.environ, ROS_DOMAIN_ID=str(100 + slot), GZ_PARTITION='bench%d' % slot, GZ_IP='127.0.0.1',
               ROS_LOG_DIR=os.path.join(logs, 'ros_' + seq))
    t0 = time.time()
    with open(os.path.join(logs, seq + '_launch.log'), 'w') as fl, open(os.path.join(logs, seq + '_rec.log'), 'w') as fr:
        launch = subprocess.Popen(['ros2', 'launch', 'inout_sim', 'campus_summit.launch.py', 'route:=' + route,
                                   'gnss:=false', 'seed:=%d' % (int(meta['seed']) % 1000)],
                                  env=env, stdout=fl, stderr=subprocess.STDOUT, start_new_session=True)
        rec = subprocess.Popen(['ros2', 'bag', 'record', '-s', 'mcap', '--storage-preset-profile', 'zstd_fast',
                                '--use-sim-time', '-o', raw, '--topics'] + TOPICS,
                               env=env, stdout=fr, stderr=subprocess.STDOUT, start_new_session=True)
        limit = 600 + 3 * meta['duration_s']
        while launch.poll() is None and time.time() - t0 < limit:
            time.sleep(2)
        timeout = launch.poll() is None
        stop(rec)
        stop(launch)
    if timeout:
        return seq, 'timeout after %.0f s (raw bag kept in %s)' % (time.time() - t0, raw)
    if 'ROUTE STUCK' in open(os.path.join(logs, seq + '_launch.log')).read():
        return seq, 'robot stuck (see logs/%s_launch.log; raw bag kept in %s)' % (seq, raw)
    t1 = time.time()
    with open(os.path.join(logs, seq + '_post.log'), 'w') as fp:
        r = subprocess.run([PY, os.path.join(HERE, 'postprocess.py'), raw, route, out], stdout=fp,
                           stderr=subprocess.STDOUT)
    if r.returncode != 0:
        return seq, 'postprocess failed (see logs/%s_post.log; raw bag kept)' % seq
    if not args.keep_raw:
        subprocess.run(['rm', '-rf', raw])
    return seq, 'ok: sim %.0f s, post %.0f s' % (t1 - t0, time.time() - t1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seqs', nargs='*')
    ap.add_argument('--list', default=os.path.join(HERE, 'plan', 'pilot.txt'))
    ap.add_argument('--jobs', type=int, default=2)
    ap.add_argument('--out', default=os.path.expanduser('~/inout_data/bench'))
    ap.add_argument('--keep-raw', action='store_true')
    args = ap.parse_args()
    seqs = args.seqs or open(args.list).read().split()
    # longest first so that the jobs end together
    seqs.sort(key=lambda s: -yaml.safe_load(open(os.path.join(HERE, 'plan', s + '.yaml')))['meta']['duration_s'])
    slots = list(range(args.jobs))
    free = list(slots)

    def job(seq):
        slot = free.pop()
        try:
            return run_one(seq, slot, args)
        finally:
            free.append(slot)

    with ThreadPoolExecutor(args.jobs) as ex:
        for seq, status in ex.map(job, seqs):
            print('%s %s %s' % (time.strftime('%H:%M:%S'), seq, status), flush=True)


if __name__ == '__main__':
    sys.exit(main())
