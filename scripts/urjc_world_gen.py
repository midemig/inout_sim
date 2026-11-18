#!/usr/bin/env python3
"""The URJC campus as a Gazebo world, from the maps built from the robot's own recordings
(two_floors' mapping run + the GPS sequences of 2026-11-13, see INOUT/01_bags_y_datasets.md):

  - ground: the campus NavMap's walkable surfaces (navmap_from_viewpoints --export-obj), with a
    1 m underlay 5 cm below them that fills the few holes;
  - structure (visual only: the LiDAR sees it): the campus Bonxai map's occupied points (free space
    already carved: no people or cars) in 0.3 m voxels except the floor's, closed (one-voxel gaps),
    meshed as their exposed faces merged into rectangles, in 40 m tiles;
  - robot: urjc_robot, inout_robot with the Summit XL's LiDAR (VLP-32C at 0.56 m: 32 channels
    -25..+15 deg); the launch puts the GNSS antenna at (-0.24, 0.095, 0.383) from base_footprint;
  - one world per recorded route (worlds/urjc_<route>.sdf, config/urjc_<route>_trajectory.txt: the
    reference trajectory that trajectory_player replays, config/urjc_<route>_route.yaml: its
    waypoints for route_follower, config/urjc_<route>_regions.yaml with the geographic origin and the GNSS
    environment grid used by the data-driven GNSS profile).

The world frame is the map frame of the URJC maps (UTM-aligned, origin 40.2833433, -3.8214683), so
EasyNav runs in simulation with the real maps.

usage: python3 -P scripts/urjc_world_gen.py <package dir> <bonxai.pcd> <ground.obj> <ref dir>
  (ref dir: $H/analysis, with <route>_ref_map.npz for gi1 gi2 gb1 gc1 p00 p01 p02)
"""

import re
import sys
from pathlib import Path

import numpy as np
import yaml

VOX = 0.3        # structure voxels (0.2 m: 1.85 M triangles, Gazebo far from real time)
TILE = 40.0
ORIGIN = dict(latitude=40.2833433, longitude=-3.8214683, altitude=737.3)
ROUTES = {'gi1': 'gps_inout_1', 'gi2': 'gps_inout_2', 'gb1': 'gps_inout_bridge_1',
          'gc1': 'gps_inout_canyon', 'p00': 'prueba_00', 'p01': 'prueba_01', 'p02': 'prueba_02'}


def read_pcd(path):
    raw = open(path, 'rb').read()
    i = raw.index(b'DATA binary\n') + len(b'DATA binary\n')
    return np.frombuffer(raw[i:], dtype='<f4').reshape(-1, 3).astype(np.float64)


def read_obj(path):
    v, f = [], []
    for line in open(path):
        if line.startswith('v '):
            v.append(line.split()[1:4])
        elif line.startswith('f '):
            f.append([int(x.split('/')[0]) for x in line.split()[1:4]])
    return np.array(v, float), np.array(f, int) - 1


def write_obj(path, verts, tris, name):
    """OBJ with per-vertex normals (area-weighted; DART drops collision meshes without them)."""
    fn = np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]])
    vn = np.zeros_like(verts)
    for k in range(3):
        np.add.at(vn, tris[:, k], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    with open(path, 'w') as out:
        out.write(f'# {name}: {len(tris)} triangles\no {name}\n')
        np.savetxt(out, verts, fmt='v %.3f %.3f %.3f')
        np.savetxt(out, vn, fmt='vn %.4f %.4f %.4f')
        np.savetxt(out, np.repeat(tris + 1, 2, axis=1), fmt='f %d//%d %d//%d %d//%d')


def ground_samples(V, F):
    """Points on the ground triangles (vertices, centroids, edge midpoints: they are ~0.3 m)."""
    T = V[F]
    return np.concatenate([V, T.mean(1), 0.5 * (T[:, 0] + T[:, 1]), 0.5 * (T[:, 1] + T[:, 2]),
                           0.5 * (T[:, 2] + T[:, 0])])


def greedy_faces(occ):
    """Exposed faces of an occupancy grid merged into rectangles: (axis, sign, i, b0, b1, c0, c1)
    in voxel indices, the face on the side `sign` of slice i, spanning [b0, b1) x [c0, c1) on the
    other two axes (in cyclic order a, b, c)."""
    out = []
    for a in range(3):
        b, c = (a + 1) % 3, (a + 2) % 3
        g = np.moveaxis(occ, (a, b, c), (0, 1, 2))
        for sign in (1, -1):
            nb = np.zeros_like(g)
            if sign > 0:
                nb[:-1] = g[1:]
            else:
                nb[1:] = g[:-1]
            exposed = g & ~nb
            for i in np.flatnonzero(exposed.any(axis=(1, 2))):
                m = exposed[i]
                active = {}
                for r in range(m.shape[0] + 1):
                    runs = set()
                    if r < m.shape[0] and m[r].any():
                        d = np.diff(np.r_[0, m[r].astype(np.int8), 0])
                        runs = set(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))
                    for key in list(active):
                        if key not in runs:
                            out.append((a, sign, i, active.pop(key), r, key[0], key[1]))
                    for key in runs:
                        active.setdefault(key, r)
    return out


def faces_to_mesh(faces, lo):
    verts, tris = [], []
    for a, sign, i, b0, b1, c0, c1 in faces:
        b, c = (a + 1) % 3, (a + 2) % 3
        plane = lo[a] + (i + (1 if sign > 0 else 0)) * VOX
        quad = []
        for bb, cc in ((b0, c0), (b1, c0), (b1, c1), (b0, c1)):
            p = np.zeros(3)
            p[a] = plane
            p[b] = lo[b] + bb * VOX
            p[c] = lo[c] + cc * VOX
            quad.append(p)
        k = len(verts)
        verts += quad
        # counter-clockwise seen from outside (e_b x e_c = e_a): the faces' normals point out
        tris += [(k, k + 1, k + 2), (k, k + 2, k + 3)] if sign > 0 else [(k, k + 2, k + 1), (k, k + 3, k + 2)]
    return np.array(verts).reshape(-1, 3), np.array(tris, int).reshape(-1, 3)


def underlay(G, cell=1.0, reach=3.0):
    """The lowest ground in 1 m cells, holes up to `reach` filled with the nearest, 5 cm below."""
    from scipy.spatial import cKDTree
    lo = np.floor(G[:, :2].min(0)) - reach
    ij = np.floor((G[:, :2] - lo) / cell).astype(int)
    shape = ij.max(0) + int(2 * reach) + 2
    z = np.full(shape, np.inf)
    np.minimum.at(z, (ij[:, 0], ij[:, 1]), G[:, 2])
    known = np.isfinite(z)
    ki = np.argwhere(known)
    tree = cKDTree(ki)
    allc = np.argwhere(np.ones(shape, bool))
    d, nn = tree.query(allc, distance_upper_bound=reach / cell)
    ok = np.isfinite(d)
    zz = np.full(shape, np.nan)
    zz[allc[ok, 0], allc[ok, 1]] = z[ki[nn[ok], 0], ki[nn[ok], 1]] - 0.05
    # vertices at cell corners: the cell's height (a terraced but closed surface)
    verts, tris = [], []
    for (i, j) in np.argwhere(np.isfinite(zz)):
        x0, y0 = lo + np.array([i, j]) * cell
        k = len(verts)
        h = zz[i, j]
        verts += [(x0, y0, h), (x0 + cell, y0, h), (x0 + cell, y0 + cell, h), (x0, y0 + cell, h)]
        tris += [(k, k + 1, k + 2), (k, k + 2, k + 3)]
    return np.array(verts), np.array(tris, int)


def robot_sdf(pkg):
    """inout_robot with the Summit XL's LiDAR: VLP-32C at front_laser_link (-0.118, 0, 0.559) from
    base_footprint, 32 channels evenly over -25..+15 deg (the real ones are denser near 0)."""
    s = (pkg / 'models/inout_robot/model.sdf').read_text()
    # static, moved by trajectory_player along a recorded trajectory (which also publishes the
    # ground truth): no wheels' physics, no OdometryPublisher
    s = s.replace('<model name="inout_robot">', '<model name="urjc_robot">\n  <static>true</static>')
    s = re.sub(r'\s*<plugin filename="gz-sim-(diff-drive|odometry-publisher)-system".*?</plugin>', '', s, flags=re.S)
    s = s.replace('<pose>0.1 0 0.9 0 0 0</pose>', '<pose>-0.118 0 0.559 0 0 0</pose>')
    # the 0.9 m mast would stand in front of the lower LiDAR
    s = s.replace('<visual name="v"><geometry><cylinder><radius>0.03</radius><length>0.6</length></cylinder></geometry></visual>', '')
    s = s.replace('<vertical><samples>16</samples><min_angle>-0.2618</min_angle><max_angle>0.2618</max_angle></vertical>',
                  '<vertical><samples>32</samples><min_angle>-0.4363</min_angle><max_angle>0.2618</max_angle></vertical>')
    assert '-0.118 0 0.559' in s and '<samples>32</samples>' in s, 'inout_robot changed: update robot_sdf()'
    return s.replace('<?xml version="1.0"?>', '<?xml version="1.0"?>\n<!-- Generated by scripts/urjc_world_gen.py '
                     'from inout_robot: the Summit XL\'s LiDAR -->', 1)


def world_sdf(name, start):
    x, y, z, yaw = start
    return f'''<?xml version="1.0"?>
<!-- Generated by scripts/urjc_world_gen.py: do not edit -->
<sdf version="1.9">
<world name="{name}">
  <physics name="4ms" type="ignored"><max_step_size>0.004</max_step_size><real_time_factor>1.0</real_time_factor></physics>
  <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
  <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
  <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
  <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"><render_engine>ogre2</render_engine></plugin>
  <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>
  <light type="directional" name="sun"><cast_shadows>false</cast_shadows><pose>0 0 30 0 0 0</pose>
    <diffuse>0.9 0.9 0.9 1</diffuse><direction>-0.5 0.2 -0.9</direction></light>
  <include><uri>model://urjc_campus</uri><name>campus</name><pose>0 0 0 0 0 0</pose></include>
  <include><uri>model://urjc_robot</uri><name>robot</name><pose>{x:.3f} {y:.3f} {z + 0.08:.3f} 0 0 {yaw:.4f}</pose></include>
</world>
</sdf>
'''


def main():
    pkg, bonxai, ground, refdir = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
    V, F = read_obj(ground)
    G = ground_samples(V, F)
    P = read_pcd(bonxai)
    lo = np.minimum(P.min(0), G.min(0)) - 2 * VOX
    idx = np.floor((P - lo) / VOX).astype(int)
    shape = idx.max(0) + 3
    occ = np.zeros(shape, bool)
    occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    n0 = occ.sum()
    # the floor's voxels: within -0.2 .. +0.2 m of a ground surface (cells around each ground sample)
    band = np.zeros(shape, bool)
    gi = np.floor((G - lo) / VOX).astype(int)
    for dz in ((-1, 0, 1) if VOX < 0.3 else (0,)):
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                band[np.clip(gi[:, 0] + dx, 0, shape[0] - 1), np.clip(gi[:, 1] + dy, 0, shape[1] - 1),
                     np.clip(gi[:, 2] + dz, 0, shape[2] - 1)] = True
    occ &= ~band
    # closing (fills the map's one-voxel gaps: flatter walls, 2-4 times fewer merged faces)
    from scipy import ndimage
    occ = ndimage.binary_closing(occ, structure=np.ones((3, 3, 3), bool)) & ~band
    # isolated voxels (no occupied 6-neighbour): noise
    nb = np.zeros(shape, np.int8)
    for a in range(3):
        for s in (1, -1):
            nb += np.roll(occ, s, axis=a)
    occ &= nb > 0
    print(f'voxels: {n0} occupied, {occ.sum()} structure after removing the floor and isolated ones', flush=True)
    faces = greedy_faces(occ)
    print(f'{len(faces)} merged faces', flush=True)
    mdir = pkg / 'models/urjc_campus'
    (mdir / 'meshes').mkdir(parents=True, exist_ok=True)
    for old in (mdir / 'meshes').glob('*.obj'):
        old.unlink()
    # tiles by the face's centre (x, y)
    cen = []
    for a, sign, i, b0, b1, c0, c1 in faces:
        b, c = (a + 1) % 3, (a + 2) % 3
        p = np.zeros(3)
        p[a] = i
        p[b] = 0.5 * (b0 + b1)
        p[c] = 0.5 * (c0 + c1)
        cen.append(lo + (p + 0.5) * VOX)
    cen = np.array(cen)
    key = np.floor(cen[:, :2] / TILE).astype(int)
    tiles = []
    for k in sorted(set(map(tuple, key))):
        sel = np.flatnonzero((key[:, 0] == k[0]) & (key[:, 1] == k[1]))
        v, t = faces_to_mesh([faces[i] for i in sel], lo)
        name = f'structure_{k[0]}_{k[1]}'.replace('-', 'm')
        write_obj(mdir / 'meshes' / f'{name}.obj', v, t, name)
        tiles.append(name)
    vg, tg = underlay(G)
    write_obj(mdir / 'meshes/underlay.obj', vg, tg, 'underlay')
    write_obj(mdir / 'meshes/ground.obj', V, F, 'ground')
    print(f'{len(tiles)} structure tiles, ground {len(F)} + underlay {len(tg)} triangles', flush=True)
    links = []
    # collisions only for the ground (the robot follows recorded routes, which go through no wall;
    # the structure as a collision mesh is far too heavy for the physics)
    for name, color in [('ground', '0.45 0.45 0.42'), ('underlay', '0.40 0.40 0.38')] + [(t, '0.75 0.73 0.70') for t in tiles]:
        col = (f'\n      <collision name="c"><geometry><mesh><uri>meshes/{name}.obj</uri></mesh></geometry></collision>'
               if name in ('ground', 'underlay') else '')
        links.append(f'''    <link name="{name}">{col}
      <visual name="v"><geometry><mesh><uri>meshes/{name}.obj</uri></mesh></geometry>
        <material><diffuse>{color} 1</diffuse><ambient>{color} 1</ambient></material></visual>
    </link>''')
    (mdir / 'model.sdf').write_text('<?xml version="1.0"?>\n<!-- Generated by scripts/urjc_world_gen.py: do not edit -->\n'
                                    '<sdf version="1.9">\n  <model name="urjc_campus">\n    <static>true</static>\n'
                                    + '\n'.join(links) + '\n  </model>\n</sdf>\n')
    (mdir / 'model.config').write_text('<?xml version="1.0"?>\n<model><name>urjc_campus</name><version>1.0</version>'
                                       '<sdf version="1.9">model.sdf</sdf><description>URJC campus (two_floors + '
                                       'the building north of it), from the robot\'s maps</description></model>\n')
    rdir = pkg / 'models/urjc_robot'
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / 'model.sdf').write_text(robot_sdf(pkg))
    (rdir / 'model.config').write_text('<?xml version="1.0"?>\n<model><name>urjc_robot</name><version>1.0</version>'
                                       '<sdf version="1.9">model.sdf</sdf><description>Summit XL sensors on '
                                       'a differential base</description></model>\n')
    # worlds, routes and regions per recorded route
    for r, bag in ROUTES.items():
        ref = refdir / f'{r}_ref_map.npz'
        if not ref.exists():
            continue
        Pm = np.load(ref)['poses']
        xy = Pm[:, :2, 3]
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        wp = xy[np.searchsorted(d, np.arange(1.0, d[-1], 1.0))]
        yaw0 = float(np.arctan2(Pm[0, 1, 0], Pm[0, 0, 0]))
        start = (float(xy[0, 0]), float(xy[0, 1]), float(Pm[0, 2, 3] - 0.11), yaw0)
        (pkg / 'worlds' / f'urjc_{r}.sdf').write_text(world_sdf(f'urjc_{r}', start))
        with open(pkg / 'config' / f'urjc_{r}_route.yaml', 'w') as f:
            f.write(f'# Generated by urjc_world_gen.py: the reference trajectory of {bag}, a waypoint per metre\n')
            yaml.safe_dump(dict(start=[round(start[0], 3), round(start[1], 3), round(yaw0, 4)],
                                waypoints=np.round(wp, 2).tolist()), f, default_flow_style=None)
        # the trajectory for trajectory_player: base_footprint (base_link 0.11 m down), t from 0
        from scipy.spatial.transform import Rotation
        st = np.load(ref)['stamps'] * 1e-9
        keep = np.r_[True, np.diff(st) > 0]
        q = Rotation.from_matrix(Pm[keep, :3, :3]).as_quat()
        bf = Pm[keep, :3, 3] - Pm[keep, :3, 2] * 0.11
        np.savetxt(pkg / 'config' / f'urjc_{r}_trajectory.txt', np.c_[st[keep] - st[keep][0], bf, q],
                   fmt='%.4f', header=f'{bag}: t x y z qx qy qz qw of base_footprint in the map frame')
        with open(pkg / 'config' / f'urjc_{r}_regions.yaml', 'w') as f:
            f.write('# Generated by urjc_world_gen.py: the URJC campus has no hand-drawn regions; the GNSS\n'
                    '# profile urjc_data reads the environment grid (config/urjc_gnss_env.npz) instead\n')
            yaml.safe_dump(dict(origin=ORIGIN, covered=[], buildings=[], trees=[],
                                env_grid='urjc_gnss_env.npz'), f, default_flow_style=None)
        print(f'world urjc_{r}: {len(wp)} waypoints, start {np.round(start, 2)}', flush=True)


if __name__ == '__main__':
    main()
