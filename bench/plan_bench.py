"""INOUT simulated test bench: plans N sequences on urjc_campus_scan.world covering the indoor/outdoor cases.

    PYTHONPATH=<gnss_sim>/gnss_sim_core python3 bench/plan_bench.py [--out bench/plan] [--n-scale 1.0]

Each sequence is a list of legs between named places (A* on the free space of the Gazebo world at robot height,
0.45 m clearance) with dwell actions (static waits, corridor shuttles, outdoor loops), a speed, a start time of
day and date (satellite geometry, real weather of that day for the GNSS simulator) and seeds. Output:
  plan/seq_XXX.yaml   route for route_follower (start, waypoints, waits, speed) + metadata (category, expected
                      indoor/outdoor timeline, transitions, duration)
  plan/summary.md     table per category and per sequence
  plan/map_*.png      all routes over the campus, per category
Indoor/outdoor labels: roofed per the GNSS scene (gnss_sim urjc_scene_v2: cadastre + IGN heights).
Free space: gnss_sim urjc_scene (the Gazebo world's meshes) + the tree trunks and street furniture collisions,
minus the ground the Summit cannot drive: slopes over MAX_SLOPE_DEG (the excavation pit north-east of building 3)
and cells with no ground, from the world's ground collision meshes.
With --keep-valid, existing plan/seq_XXX.yaml routes that are still drivable are kept as they are; the others
are composed again with a per-sequence random generator (seed, sequence number).
"""
import argparse
import heapq
import os

import numpy as np
import yaml
from scipy.ndimage import binary_dilation, distance_transform_edt

GNSS_SIM = os.environ.get('GNSS_SIM', os.path.expanduser('~/gnss_sim_ws/src/gnss_sim'))
WORLD = os.environ.get('URJC_WORLD', os.path.expanduser('~/inout_ws/src/urjc_campus_world'))
X0, X1, Y0, Y1, RES = -80.0, 95.0, -60.0, 110.0, 0.25
CLEAR = 0.45                         # robot half width + margin [m]
MAX_SLOPE_DEG = 8.0                  # steepest ground the routes may cross (campus paths: < 4 deg)
TURN_CLEAR = 0.8                     # clearance where the robot turns in place (route reversals, waits)
ROBOT_HALF_WIDTH = 0.36             # Summit XL: 0.61 m wide + 5 cm; kept routes must clear every collision by this
GROUND_MESHES = ['urjc_campus/meshes/terrain_collision.stl', 'urjc_excavation_campus/meshes/urjc_excavation_campus.stl']
FLOOR_MESHES = ['urjc_campus/meshes/concrete.obj', 'urjc_building_3_scan/meshes/building_3_floor_collision.stl']
B3_FLOOR_BOX = (3.0 - 28.0, 3.0 + 28.0, -5.5 - 72.5, -5.5 + 72.5)

# named places (world frame, m). I: indoor, D: just outside a door, O: outdoor
PLACES = {
    'H': (0.5, 54.0), 'CN': (0.0, 45.0), 'CM': (0.0, 20.0), 'CS': (0.0, -6.0),            # hall, corridor
    'DW': (-6.0, 55.0), 'DE': (8.0, 55.0), 'DS': (0.0, -14.0),                            # outside the doors
    'NSW': (-13.0, 56.0), 'NSE': (13.0, 56.0),                                             # north street (canyon)
    'WF': (-20.5, 20.0), 'EF': (23.0, 20.0),                                               # along the facades
    'SCW': (-12.0, -18.0), 'SCE': (12.0, -18.0), 'B': (0.0, -18.0),                        # south canyon, bridge
    'CNW': (-38.0, 52.0), 'CNE': (45.0, 52.0), 'CSW': (-38.0, -14.0), 'CSE': (45.0, -16.0),  # corners
    'WT': (-38.0, 20.0), 'ET': (46.0, 15.0),                                               # tree lines
    'OE': (72.0, 30.0), 'OEN': (80.0, 70.0), 'ON': (30.0, 70.0), 'OSE': (65.0, -45.0),     # open areas
}
INDOOR = {'H', 'CN', 'CM', 'CS'}
DOORS = {'DW': 'H', 'DE': 'H', 'DS': 'CS'}
OUT_LOOPS = [['CNW', 'WT', 'CSW'], ['CNE', 'ET', 'CSE'], ['CSW', 'SCW', 'B', 'SCE', 'CSE'], ['CNE', 'OE', 'OEN', 'ON'],
             ['CSE', 'OSE', 'OE', 'CNE'], ['NSW', 'CNW', 'WT', 'WF'], ['NSE', 'CNE', 'ET', 'EF']]
DATES = ['2026-11-13', '2026-11-20', '2026-11-27', '2026-12-02', '2026-12-05', '2026-12-08', '2026-12-10',
         '2026-12-12', '2026-12-14', '2026-12-15']

# category: (count, description)
CATEGORIES = {
    'A_in_out': (10, 'start inside, exit after a while, stay outside'),
    'B_out_in': (10, 'start outside, enter after a while, stay inside'),
    'C_in_out_in': (12, 'inside, out for a while, back in'),
    'D_out_in_out': (12, 'outside, in for a while, back out'),
    'E_out_quick_in': (10, 'outside, quick in-out (< 40 s inside): crossing the hall, door U-turn'),
    'F_in_quick_out': (10, 'inside, quick out-in (< 40 s outside)'),
    'G_long_multi': (8, 'long (12-20 min), start and end inside, 4-6 transitions'),
    'H_facade_canyon': (10, 'outside along facades, north street canyon, south canyon, under the bridge'),
    'I_trees': (6, 'outside under the tree lines'),
    'J_open_sky': (4, 'open sky control (far from buildings)'),
    'K_edge': (8, 'edge cases: stops on the door threshold, approach-and-turn at a door, static cold start '
                  'inside, very slow / fast'),
}


# ------------------------------------------------------------------ world grid
def build_grid():
    import sys
    sys.path.insert(0, os.path.join(GNSS_SIM, 'gnss_sim_core'))
    from gnss_sim_core.mesh_io import read_stl
    from gnss_sim_core.raycast import make_backend
    from gnss_sim_core.scene import GROUND, VEGETATION, Scene
    v1 = Scene.load_npz(os.path.join(GNSS_SIM, 'data', 'urjc', 'urjc_scene.npz'))
    obst = v1.subset((v1.materials != GROUND) & (v1.materials != VEGETATION))
    for v, fc in world_collisions():
        obst.add(v, fc, 0)
    nx, ny = int((X1 - X0) / RES), int((Y1 - Y0) / RES)
    X, Y = np.meshgrid(X0 + RES * (np.arange(nx) + 0.5), Y0 + RES * (np.arange(ny) + 0.5))
    ground, slope = ground_map(X, Y)
    g0 = np.nan_to_num(ground, nan=0.0)
    occ = np.zeros((ny, nx), bool)
    rng = np.random.default_rng(0)
    for t in obst.triangles():
        ij = np.clip(((t[:, :2] - [X0, Y0]) / RES).astype(int), 0, [nx - 1, ny - 1])
        gz = g0[ij[:, 1], ij[:, 0]].min()
        if t[:, 2].max() < gz + 0.15 or t[:, 2].min() > gz + 1.6:
            continue
        k = int(min(20000, max(1, 0.5 * np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0])) / 0.01)))
        a, b = rng.random((2, k))
        m = a + b > 1
        a[m], b[m] = 1 - a[m], 1 - b[m]
        p = t[0] + a[:, None] * (t[1] - t[0]) + b[:, None] * (t[2] - t[0])
        ij = ((p[:, :2] - [X0, Y0]) / RES).astype(int)
        ok = (ij[:, 0] >= 0) & (ij[:, 0] < nx) & (ij[:, 1] >= 0) & (ij[:, 1] < ny)
        p, ij = p[ok], ij[ok]
        h = p[:, 2] - g0[ij[:, 1], ij[:, 0]]                 # height over the local ground
        ij = ij[(h > 0.15) & (h < 1.6)]
        occ[ij[:, 1], ij[:, 0]] = True
    v2 = Scene.load_npz(os.path.join(GNSS_SIM, 'data', 'urjc', 'urjc_scene_v2.npz'))
    be = make_backend(v2)
    t, _ = be.first_opaque(np.c_[X.ravel(), Y.ravel(), np.full(X.size, 0.6)], np.tile([0, 0, 1.0], (X.size, 1)))
    roof = np.isfinite(t).reshape(X.shape)
    # Gazebo world has no building where the cadastre has one (NW excavation): keep out
    kr = int(np.ceil(4.0 / RES))
    ky, kx = np.mgrid[-kr:kr + 1, -kr:kr + 1]
    keepout = binary_dilation(roof & (X < -33) & (Y > 28), kx ** 2 + ky ** 2 <= kr * kr)
    r = int(np.ceil(CLEAR / RES))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    rough = ~np.isfinite(slope) | (np.nan_to_num(slope, nan=90.0) > MAX_SLOPE_DEG)
    rr = int(np.ceil((CLEAR + 0.3) / RES))
    ky2, kx2 = np.mgrid[-rr:rr + 1, -rr:rr + 1]
    rough = binary_dilation(rough, kx2 ** 2 + ky2 ** 2 <= rr * rr)
    blocked = binary_dilation(occ, xx ** 2 + yy ** 2 <= r * r) | keepout | rough
    # the walkway bridge south of building 3 (cadastre part30, raised): roofed but outdoors ("covered")
    sys.path.insert(0, os.path.join(GNSS_SIM, 'gnss_sim_tools'))
    from gnss_sim_core.pointcloud import point_in_polygon
    from gnss_sim_tools import catastro_scene, urjc
    fr = urjc.frames()
    part = [p for p in catastro_scene.read_parts(os.path.join(GNSS_SIM, 'data', 'urjc', 'sources',
                                                              'catastro_buildingparts.gml')) if p['id'].endswith('part30')][0]
    poly = urjc.map2world_xy(part['xy'] - np.array(fr['utm_origin'])) + np.array([-0.6, 3.2])
    covered = roof & point_in_polygon(np.c_[X.ravel(), Y.ravel()], poly).reshape(X.shape)
    roof = roof & ~covered
    dist = distance_transform_edt(~occ) * RES
    return dict(occ=occ, roof=roof, covered=covered, blocked=blocked, dist=dist, keepout=keepout, rough=rough,
                ground=ground)


def world_collisions():
    """(vertices, faces) of every collision mesh of the Gazebo world at the origin (the models included at the
    origin and the world's own static links), except the ground meshes (ground_map)."""
    import re
    from gnss_sim_core.mesh_io import read_mesh
    world = open(os.path.join(WORLD, 'worlds', 'urjc_campus_scan.world')).read()
    sdfs = [world]
    for inc in re.findall(r'<include>(.*?)</include>', world, re.S):
        uri = re.search(r'<uri>model://([^<]+)</uri>', inc).group(1)
        pose = re.search(r'<pose>([^<]+)</pose>', inc)
        if pose is None or np.allclose([float(x) for x in pose.group(1).split()], 0):
            sdfs.append(open(os.path.join(WORLD, 'models', uri, 'model.sdf')).read())
    out = []
    for sdf in sdfs:
        for col in re.findall(r'<collision.*?</collision>', sdf, re.S):
            m = re.search(r'<uri>model://([^<]+)</uri>', col)
            if m is None or m.group(1) in GROUND_MESHES + FLOOR_MESHES[1:] or re.search(r'<pose>', col):
                continue
            path = os.path.join(WORLD, 'models', m.group(1))
            if os.path.exists(path):
                out.append(read_mesh(path))
    return out


def ground_map(X, Y):
    """height of the surface the robot drives on, on the grid, and its slope (deg): the terrain and the
    excavation seen from above, then the highest of those, the concrete paving and building 3's floors within
    0.5 m over it (curbs and steps show up as slopes; anything higher is an obstacle in build_grid)."""
    import open3d as o3d
    from gnss_sim_core.mesh_io import read_mesh

    def scene(meshes):
        sc = o3d.t.geometry.RaycastingScene()
        for v, fc in meshes:
            sc.add_triangles(o3d.core.Tensor(np.asarray(v, np.float32)), o3d.core.Tensor(np.asarray(fc, np.uint32)))
        return sc

    def down(sc, z0):
        n = X.size
        rays = np.c_[X.ravel(), Y.ravel(), z0.ravel(), np.zeros(n), np.zeros(n), -np.ones(n)].astype(np.float32)
        t = sc.cast_rays(o3d.core.Tensor(rays))['t_hit'].numpy()
        return np.where(np.isfinite(t), z0.ravel() - t, np.nan).reshape(X.shape)

    base = [read_mesh(os.path.join(WORLD, 'models', f)) for f in GROUND_MESHES]
    Z0 = down(scene(base), np.full(X.shape, 50.0))
    x0, x1, y0, y1 = B3_FLOOR_BOX                   # building 3 floor (collision box b3_floor_0, top at z = 0)
    box = (np.array([[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0]]), np.array([[0, 1, 2], [0, 2, 3]]))
    floors = base + [read_mesh(os.path.join(WORLD, 'models', f)) for f in FLOOR_MESHES] + [box]
    Z = down(scene(floors), np.nan_to_num(Z0, nan=-50.0) + 0.5)
    Z[~np.isfinite(Z0)] = np.nan
    with np.errstate(invalid='ignore'):
        gy, gx = np.gradient(Z, RES)
    return Z, np.degrees(np.arctan(np.hypot(gx, gy)))


def cell(p):
    return int((p[1] - Y0) / RES), int((p[0] - X0) / RES)


def xy(c):
    return np.array([X0 + RES * (c[1] + 0.5), Y0 + RES * (c[0] + 0.5)])


def astar(G, a, b, wall_cost=1.5):
    blocked, dist = G['blocked'], G['dist']
    A, B = cell(a), cell(b)
    for c in (A, B):
        if blocked[c]:
            raise ValueError('place %s blocked' % (xy(c),))
    g = {A: 0.0}
    prev = {}
    pq = [(0.0, A)]
    while pq:
        _, u = heapq.heappop(pq)
        if u == B:
            break
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if not (dy or dx):
                    continue
                v = (u[0] + dy, u[1] + dx)
                if not (0 <= v[0] < blocked.shape[0] and 0 <= v[1] < blocked.shape[1]) or blocked[v]:
                    continue
                # mild preference for clearance (smooth paths), not enough to avoid narrow corridors
                nd = g[u] + np.hypot(dy, dx) * (1 + wall_cost / (1 + dist[v]))
                if nd < g.get(v, 1e18):
                    g[v] = nd
                    prev[v] = u
                    heapq.heappush(pq, (nd + np.hypot(v[0] - B[0], v[1] - B[1]), v))
    if B not in g:
        raise ValueError('no path %s -> %s' % (a, b))
    path = [B]
    while path[-1] != A:
        path.append(prev[path[-1]])
    pts = np.array([xy(c) for c in path[::-1]])
    # simplify: keep a point every ~0.5 m
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    keep = np.searchsorted(d, np.arange(0, d[-1], 0.5))
    return np.vstack([pts[keep], pts[-1:]])


# ------------------------------------------------------------------ sequence composition
class Seq:
    def __init__(self, sid, cat, rng, speed):
        self.id, self.cat, self.rng, self.speed = sid, cat, rng, speed
        self.legs = []          # list of (points (n,2)) ; waits as ('wait', seconds, point)
        self.pos = None
        self.notes = []

    def start(self, place):
        self.pos = place
        return self

    def go(self, G, place):
        pts = astar(G, PLACES[self.pos], PLACES[place])
        self.legs.append(('move', pts))
        self.pos = place
        return self

    def go_via(self, G, places):
        for p in places:
            self.go(G, p)
        return self

    def wait(self, s):
        self.legs.append(('wait', float(s), np.array(PLACES[self.pos])))
        return self

    def shuttle(self, G, n=1):
        """corridor back and forth (indoor dwell while moving)."""
        here = self.pos
        for _ in range(n):
            self.go(G, 'CS' if here in ('H', 'CN') else 'CN')
            self.go(G, here)
        return self


def compose(G, cat, k, rng):
    sp = float(np.round(rng.uniform(0.5, 1.1), 2))
    s = Seq(None, cat, rng, sp)
    door = rng.choice(['DW', 'DE', 'DS'])
    door2 = rng.choice(['DW', 'DE', 'DS'])
    loop = OUT_LOOPS[rng.integers(len(OUT_LOOPS))]
    inside_start = DOORS[door]

    def out_dwell(seq, short=False):
        if short:
            seq.go(G, rng.choice(['NSW', 'NSE', 'SCW', 'SCE', 'B']) if seq.pos in DOORS else seq.pos)
            return seq
        for p in loop:
            seq.go(G, p)
        if rng.random() < 0.4:
            seq.wait(rng.integers(20, 90))
        return seq

    def in_dwell(seq, short=False):
        if short:
            seq.wait(rng.integers(5, 25))
            return seq
        if rng.random() < 0.5:
            seq.wait(rng.integers(30, 180))
        seq.shuttle(G, int(rng.integers(1, 3)))
        return seq

    def door_of(pl):
        return min(DOORS, key=lambda d: np.hypot(*(np.array(PLACES[d]) - PLACES[pl])))

    if cat == 'A_in_out':
        s.start(inside_start)
        in_dwell(s).go(G, DOORS[door]).go(G, door)
        out_dwell(s)
    elif cat == 'B_out_in':
        s.start(loop[0])
        out_dwell(s).go(G, door).go(G, DOORS[door])
        in_dwell(s)
    elif cat == 'C_in_out_in':
        s.start(inside_start)
        in_dwell(s, short=rng.random() < 0.5).go(G, DOORS[door]).go(G, door)
        out_dwell(s).go(G, door2).go(G, DOORS[door2])
        in_dwell(s, short=rng.random() < 0.5)
    elif cat == 'D_out_in_out':
        s.start(loop[0])
        out_dwell(s, short=rng.random() < 0.5).go(G, door).go(G, DOORS[door])
        in_dwell(s).go(G, DOORS[door2]).go(G, door2)
        out_dwell(s, short=rng.random() < 0.5)
    elif cat == 'E_out_quick_in':
        s.start(loop[0])
        out_dwell(s)
        if rng.random() < 0.5:                      # cross the hall west <-> east
            a, b = ('DW', 'DE') if rng.random() < 0.5 else ('DE', 'DW')
            s.go(G, a).go(G, 'H').go(G, b)
            s.notes.append('hall crossing %s->%s' % (a, b))
        else:                                       # enter a door, turn round, leave
            s.go(G, door).go(G, DOORS[door]).wait(rng.integers(0, 15)).go(G, door)
            s.notes.append('in and straight out by %s' % door)
        out_dwell(s, short=True)
    elif cat == 'F_in_quick_out':
        s.start(inside_start)
        in_dwell(s).go(G, DOORS[door]).go(G, door)
        s.go(G, rng.choice(['NSW', 'NSE']) if door != 'DS' else 'B')
        s.go(G, door).go(G, DOORS[door])
        in_dwell(s, short=True)
    elif cat == 'G_long_multi':
        s.start('H')
        in_dwell(s)
        for _ in range(int(rng.integers(2, 4))):
            d1, d2 = rng.choice(list(DOORS), 2, replace=True)
            s.go(G, DOORS[d1]).go(G, d1)
            for p in OUT_LOOPS[rng.integers(len(OUT_LOOPS))]:
                s.go(G, p)
            s.go(G, d2).go(G, DOORS[d2])
            in_dwell(s, short=rng.random() < 0.4)
        s.go(G, 'H')
    elif cat == 'H_facade_canyon':
        routes = [['NSW', 'DW', 'NSW', 'CNW', 'WF', 'NSW'], ['NSE', 'DE', 'NSE', 'CNE', 'EF', 'NSE'],
                  ['SCW', 'B', 'SCE', 'B', 'SCW'], ['WF', 'CSW', 'SCW', 'B', 'SCE', 'CSE', 'EF'],
                  ['CNW', 'NSW', 'DW', 'DE', 'NSE', 'CNE']]
        r = routes[k % len(routes)]
        s.start(r[0]).go_via(G, r[1:])
        for _ in range(int(rng.integers(1, 4))):            # repeat (reversed) to 4-9 min
            s.go_via(G, r[::-1][1:] if s.pos == r[-1] else r[1:])
        if 'DW' in r and 'DE' in r:
            s.notes.append('passes in front of the hall doors (outside)')
    elif cat == 'I_trees':
        r = [['CNW', 'WT', 'CSW', 'WT', 'CNW'], ['CNE', 'ET', 'CSE', 'ET', 'CNE'], ['WT', 'CSW', 'SCW', 'WT']][k % 3]
        s.start(r[0]).go_via(G, r[1:])
        for _ in range(int(rng.integers(1, 3))):
            s.go_via(G, r[1:])
    elif cat == 'J_open_sky':
        r = [['OE', 'OEN', 'ON', 'OE'], ['OSE', 'OE', 'OSE'], ['ON', 'OEN', 'OE'], ['OE', 'OSE', 'OE']][k % 4]
        s.start(r[0]).go_via(G, r[1:])
        s.wait(int(rng.integers(30, 120)))                  # static open-sky period (GNSS reference)
        s.go_via(G, r[1:])
    elif cat == 'K_edge':
        kind = k % 4
        if kind == 0:                               # stop on the door threshold, then go out
            s.start(DOORS[door]).go(G, door).wait(0)
            s.legs[-2] = ('move', s.legs[-2][1][:max(2, len(s.legs[-2][1]) // 2)])   # stop half way: threshold
            s.pos = door
            s.legs[-1] = ('wait', float(rng.integers(60, 180)), s.legs[-2][1][-1])
            s.legs.append(('move', astar(G, s.legs[-2][1][-1], PLACES[door])))
            out_dwell(s)
            s.notes.append('long stop on the %s threshold' % door)
        elif kind == 1:                             # approach a door from outside, turn without entering
            s.start(loop[0]).go(G, door).go(G, rng.choice(['NSW', 'NSE', 'B']))
            out_dwell(s, short=True)
            s.notes.append('door approach and turn, not entering (%s)' % door)
        elif kind == 2:                             # static cold start inside, then out
            s.start('CM').wait(int(rng.integers(120, 300))).go(G, 'CS').go(G, 'DS')
            out_dwell(s)
            s.notes.append('static start in the corridor (cold start)')
        else:                                       # speed extremes
            s.speed = [0.3, 1.5][(k // 4) % 2]
            s.start('H').go(G, 'DW')
            out_dwell(s).go(G, 'DE').go(G, 'H')
            s.notes.append('speed %.1f m/s' % s.speed)
    return s


def timeline(G, s):
    """walk the legs at the sequence speed -> times, xy, indoor flags, waits (t0, duration)."""
    t, T, P, W = 0.0, [], [], []
    for leg in s.legs:
        if leg[0] == 'move':
            pts = leg[1]
            d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
            T += list(t + d / s.speed)
            P += list(pts)
            t += d[-1] / s.speed
        else:
            W.append((t, leg[1], len(P)))           # (time, duration, index of the waypoint where it waits)
            T += [t, t + leg[1]]
            P += [leg[2], leg[2]]
            t += leg[1]
    T, P = np.array(T), np.array(P)
    ind = np.array([2 if G['roof'][cell(p)] else (1 if G['covered'][cell(p)] else 0) for p in P])
    return T, P, ind, W


LABEL = {0: 'out', 1: 'covered', 2: 'in'}
TARGET_MIN = {'A_in_out': (4, 10), 'B_out_in': (4, 10), 'C_in_out_in': (5, 12), 'D_out_in_out': (5, 12),
              'E_out_quick_in': (3, 7), 'F_in_quick_out': (3, 7), 'G_long_multi': (12, 20), 'H_facade_canyon': (4, 9),
              'I_trees': (4, 8), 'J_open_sky': (4, 8), 'K_edge': (3, 10)}


def valid(cat, segs):
    """category-specific checks of the in/out timeline (quick = 8-40 s)."""
    kinds = [k for k, a, b in segs if k != 'covered']
    flips = sum(1 for x, y in zip(kinds[:-1], kinds[1:]) if x != y)
    mid = segs[1:-1]
    if cat == 'E_out_quick_in':
        ins = [b - a for k, a, b in mid if k == 'in']
        return segs[0][0] != 'in' and segs[-1][0] != 'in' and len(ins) >= 1 and all(8 <= d <= 40 for d in ins)
    if cat == 'F_in_quick_out':
        outs = [b - a for k, a, b in mid if k != 'in']
        return segs[0][0] == 'in' and segs[-1][0] == 'in' and len(outs) >= 1 and all(8 <= d <= 40 for d in outs)
    if cat == 'A_in_out':
        return segs[0][0] == 'in' and segs[-1][0] != 'in' and flips == 1
    if cat == 'B_out_in':
        return segs[0][0] != 'in' and segs[-1][0] == 'in' and flips == 1
    if cat == 'C_in_out_in':
        return segs[0][0] == 'in' and segs[-1][0] == 'in' and flips == 2
    if cat == 'D_out_in_out':
        return segs[0][0] != 'in' and segs[-1][0] != 'in' and flips == 2
    if cat == 'G_long_multi':
        return segs[0][0] == 'in' and segs[-1][0] == 'in' and flips >= 4
    if cat in ('H_facade_canyon', 'I_trees', 'J_open_sky'):
        return 'in' not in kinds
    return True


def segments(T, ind):
    out = []
    k0 = 0
    for k in range(1, len(T)):
        if ind[k] != ind[k0]:
            out.append((LABEL[ind[k0]], float(T[k0]), float(T[k])))
            k0 = k
    out.append((LABEL[ind[k0]], float(T[k0]), float(T[-1])))
    merged = []
    # segments under 6 s (door frames, brushing a footprint corner from outside) join the previous one
    for s in out:
        if merged and (s[2] - s[1] < 6.0 or s[0] == merged[-1][0]):
            merged[-1] = (merged[-1][0], merged[-1][1], s[2])
        else:
            merged.append(s)
    return merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'plan'))
    ap.add_argument('--n-scale', type=float, default=1.0)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--keep-valid', action='store_true',
                    help='keep the existing routes that are still drivable; compose only the others again')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    G = build_grid()
    for p, c in PLACES.items():
        if G['blocked'][cell(c)]:
            raise SystemExit('place %s %s is blocked' % (p, c))
    rng = np.random.default_rng(a.seed)
    seqs, n = [], 0
    for cat, (count, desc) in CATEGORIES.items():
        for k in range(max(1, int(round(count * a.n_scale)))):
            lo, hi = TARGET_MIN[cat]
            old = os.path.join(a.out, 'seq_%03d.yaml' % (n + 1))
            if a.keep_valid and os.path.exists(old):
                s = load_seq(G, old)
                if s is not None:
                    n += 1
                    s.T, s.P, s.ind, s.W = timeline(G, s)
                    seqs.append(s)
                    continue
                print('seq_%03d: not drivable any more, composed again' % (n + 1))
            srng = np.random.default_rng([a.seed, n + 1]) if a.keep_valid else rng
            for _ in range(200):
                s = compose(G, cat, k, srng)
                T_, _, ind_, _ = timeline(G, s)
                if lo <= T_[-1] / 60 <= hi and valid(cat, segments(T_, ind_)):
                    break
            else:
                print('warning: %s %d outside its targets' % (cat, k))
            n += 1
            s.id = n
            T, P, ind, W = timeline(G, s)
            segs = segments(T, ind)
            s.meta = dict(id='seq_%03d' % n, category=cat, description=desc, notes=s.notes, speed=s.speed,
                          duration_s=round(float(T[-1]), 1), length_m=round(float(np.sum(np.linalg.norm(np.diff(
                              P, axis=0), axis=1))), 1),
                          transitions=sum(1 for x, y_ in zip(segs[:-1], segs[1:]) if 'in' in (x[0], y_[0])),
                          covered_passes=sum(1 for x in segs if x[0] == 'covered'),
                          indoor_s=round(sum(b - a_ for k_, a_, b in segs if k_ == 'in'), 1),
                          segments=[[k_, round(a_, 1), round(b, 1)] for k_, a_, b in segs],
                          date=str(srng.choice(DATES)), start_utc='%02d:%02d' % (srng.integers(0, 24), srng.integers(0, 60)),
                          seed=int(srng.integers(0, 2 ** 31)))
            s.T, s.P, s.ind, s.W = T, P, ind, W
            seqs.append(s)
            route = dict(start=[float(P[0][0]), float(P[0][1]),
                                float(np.arctan2(*(P[min(3, len(P) - 1)] - P[0])[::-1]))],
                         waypoints=np.round(P, 2).tolist(),
                         waits=[[int(i), round(float(d), 1)] for t0, d, i in W], speed=s.speed,
                         meta=s.meta)
            with open(os.path.join(a.out, s.meta['id'] + '.yaml'), 'w') as fh:
                fh.write('# INOUT bench sequence (bench/plan_bench.py): %s\n' % desc)
                yaml.safe_dump(route, fh, default_flow_style=None, sort_keys=False)
    pilot = []
    for cat in CATEGORIES:                                  # 2 per category (1 for trees / open sky): 20
        q = [x.meta['id'] for x in seqs if x.cat == cat]
        pilot += q[:1 if cat in ('I_trees', 'J_open_sky') else 2]
    open(os.path.join(a.out, 'pilot.txt'), 'w').write('\n'.join(pilot) + '\n')
    write_summary(seqs, a.out, pilot)
    maps(G, seqs, a.out)


def turn_points(P, waits):
    """waypoint indices where the robot turns in place: the route's reversals and its waits."""
    out, prev = [i for i, _ in waits], None
    for k in range(len(P) - 1):
        d = P[k + 1] - P[k]
        if np.linalg.norm(d) < 1e-6:
            continue
        d = d / np.linalg.norm(d)
        if prev is not None and np.dot(prev[1], d) < np.cos(np.radians(100)):
            out.append(prev[0] + 1)
        prev = (k, d)
    return out


def load_seq(G, path):
    """an existing route as a Seq (legs rebuilt from its waypoints and waits), or None if it is not drivable."""
    R = yaml.safe_load(open(path))
    P = np.array(R['waypoints'], float)
    if any(G['rough'][cell(p)] or G['dist'][cell(p)] < ROBOT_HALF_WIDTH for p in P):
        return None
    if any(G['dist'][cell(P[i])] < TURN_CLEAR for i in turn_points(P, R['waits'])):
        return None
    m = R['meta']
    s = Seq(int(m['id'][4:]), m['category'], None, R['speed'])
    s.notes, s.meta = m['notes'], m
    k = 0
    for i, d in R['waits']:                         # a wait adds its place twice at waypoint index i
        if i > k:
            s.legs.append(('move', P[k:i]))
        s.legs.append(('wait', float(d), P[i]))
        k = i + 2
    if k < len(P):
        s.legs.append(('move', P[k:]))
    return s


def write_summary(seqs, out, pilot=()):
    L = ['# INOUT simulated bench: plan', '', '| category | n | duration min / median / max [min] | indoor share | '
         'transitions (median) | length [m] |', '|---|---|---|---|---|---|']
    tot = 0
    for cat in CATEGORIES:
        q = [s for s in seqs if s.cat == cat]
        d = np.array([s.meta['duration_s'] for s in q]) / 60
        tot += d.sum()
        L.append('| %s | %d | %.1f / %.1f / %.1f | %.0f %% | %d | %.0f |' % (
            cat, len(q), d.min(), np.median(d), d.max(),
            100 * np.mean([s.meta['indoor_s'] / s.meta['duration_s'] for s in q]),
            np.median([s.meta['transitions'] for s in q]), np.median([s.meta['length_m'] for s in q])))
    tp = sum(s.meta['duration_s'] for s in seqs if s.meta['id'] in pilot) / 60
    L += ['', 'Total: %d sequences, %.0f min (%.1f h) of simulated driving. Pilot (%d sequences, pilot.txt): %.0f min.'
          % (len(seqs), tot, tot / 60, len(pilot), tp), '',
          '| id | pilot | category | speed | duration [min] | indoor [min] | in/out transitions | bridge passes | '
          'date / start UTC | notes |', '|---|---|---|---|---|---|---|---|---|---|']
    for s in seqs:
        m = s.meta
        L.append('| %s | %s | %s | %.2f | %.1f | %.1f | %d | %d | %s %s | %s |' % (
            m['id'], 'x' if m['id'] in pilot else '', m['category'], m['speed'], m['duration_s'] / 60,
            m['indoor_s'] / 60, m['transitions'], m['covered_passes'], m['date'], m['start_utc'],
            '; '.join(m['notes'])))
    open(os.path.join(out, 'summary.md'), 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L[:len(CATEGORIES) + 6]))


def maps(G, seqs, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ext = [X0, X1, Y0, Y1]
    base = np.ones(G['occ'].shape + (3,))
    base[G['roof']] = [0.80, 0.86, 0.96]
    base[G['covered']] = [0.98, 0.85, 0.55]
    base[G['keepout'] & ~G['roof']] = [0.95, 0.92, 0.88]
    base[G['occ']] = [0.15, 0.15, 0.15]
    cmap = plt.get_cmap('tab20')
    cats = list(CATEGORIES)
    fig, axs = plt.subplots(3, 4, figsize=(22, 17))
    for ax, cat in zip(axs.ravel(), ['all'] + cats):
        ax.imshow(base, origin='lower', extent=ext)
        q = seqs if cat == 'all' else [s for s in seqs if s.cat == cat]
        for s in q:
            col = cmap(cats.index(s.cat) % 20) if cat == 'all' else cmap(s.id % 20)
            ax.plot(*s.P.T, color=col, lw=0.8 if cat == 'all' else 1.2, alpha=0.8)
            ax.plot(*s.P[0], 'o', color=col, ms=4)
            for t0, dur, _ in s.W:
                k = np.searchsorted(s.T, t0)
                ax.plot(*s.P[min(k, len(s.P) - 1)], 's', color=col, ms=5, mfc='none')
        for p, c in PLACES.items():
            ax.annotate(p, c, fontsize=6, color='#444')
        ax.set_title('%s (%d)' % (cat, len(q)) + ('' if cat == 'all' else ': ' + CATEGORIES[cat][1][:60]), fontsize=9)
        ax.set_xlim(-60, 95)
        ax.set_ylim(-55, 105)
        ax.set_aspect('equal')
    fig.suptitle('INOUT bench plan: blue = indoor, orange = walkway bridge (covered), dark = walls, beige = keep-out '
                 '(world/GNSS mismatch); '
                 'o start, square = wait', fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'map_all.png'), dpi=60)
    # timelines
    fig, ax = plt.subplots(figsize=(14, 0.16 * len(seqs) + 1))
    for i, s in enumerate(seqs):
        for k_, a_, b in s.meta['segments']:
            ax.barh(i, (b - a_) / 60, left=a_ / 60, height=0.8,
                    color={'in': '#52514e', 'covered': '#eda100', 'out': '#9ecae1'}[k_])
    ax.set_yticks(range(len(seqs)))
    ax.set_yticklabels(['%s %s' % (s.meta['id'][4:], s.cat[:1]) for s in seqs], fontsize=5)
    ax.invert_yaxis()
    ax.set_xlabel('minutes (dark: indoor, yellow: under the bridge, light: outdoor)')
    fig.savefig(os.path.join(out, 'timelines.png'), dpi=80, bbox_inches='tight')


if __name__ == '__main__':
    main()
