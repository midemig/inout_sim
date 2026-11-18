#!/usr/bin/env python3
"""GNSS receiver emulator: fixes (sensor_msgs/NavSatFix on /gps/fix) from the simulator's ground
truth with an error model fitted to real receivers (config/gnss_profiles.yaml): session bias,
multipath that depends on the surroundings (buildings, trees), degradation under cover with
outage, reacquisition and convergence after leaving, and the receiver's reported covariance
(honest or overconfident depending on the profile).

Also publishes /gps/emulator (std_msgs/Float64MultiArray), the error's components at each fix:
  [t, covered (0 no, 1 interior, 2 arcade), time under cover, c_x, c_y, m_x, m_y, d_x, d_y,
   w_x, w_y, reported sigma, fix (1/0), true antenna x, true antenna y]

Profiles of type "data" (urjc_data, urjc_data_jan: fitted to the URJC recordings) use
inout_sim/gnss_model.py instead: the surroundings from the 3D map's environment grid (roof, sky
blocked at the antenna); the debug array then carries the session bias in c, the local error in m
and zeros in d, w, and "covered" is the roof.

Parameters: profile (f9p, urjc, gq7, urjc_data, urjc_data_jan), profiles_file, regions_file
(world_gen.py's or urjc_world_gen.py's), seed, antenna (x, y, z of gps_link in base_footprint),
session_bias ([x, y] m: a given day's instead of a random one; data profiles), fix_topic,
debug_topic.
"""

import math
import os

import numpy as np
import rclpy
import yaml
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import NavSatFix, NavSatStatus
from std_msgs.msg import Float64MultiArray


class MapFrame:
    """UTM-aligned frame with origin at (lat0, lon0, alt0), as FusionLocalizer builds it."""

    def __init__(self, lat0, lon0, alt0):
        import pyproj
        zone = int((lon0 + 180) // 6) + 1
        epsg = (32600 if lat0 >= 0 else 32700) + zone
        self.tr = pyproj.Transformer.from_crs('EPSG:4326', f'EPSG:{epsg}', always_xy=True)
        self.inv = pyproj.Transformer.from_crs(f'EPSG:{epsg}', 'EPSG:4326', always_xy=True)
        self.e0, self.n0 = self.tr.transform(lon0, lat0)
        self.alt0 = alt0

    def to_geo(self, x, y, z=0.0):
        lon, lat = self.inv.transform(x + self.e0, y + self.n0)
        return lat, lon, z + self.alt0


def inside(poly, x, y):
    c = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            c = not c
    return c


def dist_poly(poly, x, y):
    if inside(poly, x, y):
        return 0.0
    best = 1e9
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        dx, dy = x2 - x1, y2 - y1
        t = max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / max(dx * dx + dy * dy, 1e-9)))
        best = min(best, math.hypot(x - x1 - t * dx, y - y1 - t * dy))
    return best


class GnssEmulator(Node):
    def __init__(self):
        super().__init__('gnss_emulator')
        prof_name = self.declare_parameter('profile', 'f9p').value
        P = yaml.safe_load(open(self.declare_parameter('profiles_file', '').value))[prof_name]
        R = yaml.safe_load(open(self.declare_parameter('regions_file', '').value))
        self.rng = np.random.default_rng(self.declare_parameter('seed', 0).value)
        self.ant = list(self.declare_parameter('antenna', [0.0, 0.0, 1.0]).value)
        self.P = P
        self.data_model = None
        if P.get('type') == 'data':
            from inout_sim.gnss_model import DataDrivenGnss, GnssEnvGrid
            cfg = os.path.dirname(self.get_parameter('profiles_file').value)
            self.env = GnssEnvGrid(os.path.join(cfg, R.get('env_grid', P['env_grid'])))
            self.data_model = DataDrivenGnss(P, self.rng)
            bias = list(self.declare_parameter('session_bias', [float('nan'), float('nan')]).value)
            if all(math.isfinite(b) for b in bias):
                self.data_model.b0 = np.array(bias, float)
        self.regions = R['covered']
        self.buildings = [b for b in R['buildings'] if b['height'] > 4.0]
        self.trees = R['trees']
        o = R['origin']
        self.mf = MapFrame(o['latitude'], o['longitude'], o['altitude'])
        self.c = self.rng.normal(0, P.get('session_bias_sigma', 0.0), 2)
        self.m = np.zeros(2)
        self.d = np.zeros(2)
        self.d_dir = self.rng.uniform(-math.pi, math.pi)
        self.region = None          # the region the robot is under
        self.t_entry = None
        self.ev = dict(degraded=False, reacq=False)   # this stay's draws and state
        self.outage = False
        self.exit_t = None          # time of leaving cover (for the reported deviation's decay)
        self.exit_sigma0 = None
        self.last_t = None
        self.pose = None
        self.create_subscription(Odometry, '/ground_truth/odom', self.on_gt, 10)
        self.pub = self.create_publisher(NavSatFix, self.declare_parameter('fix_topic', '/gps/fix').value, 10)
        self.pub_dbg = self.create_publisher(
            Float64MultiArray, self.declare_parameter('debug_topic', '/gps/emulator').value, 10)
        self.create_timer(1.0 / P['rate'], self.tick)
        c = self.data_model.b0 if self.data_model is not None else self.c
        self.get_logger().info(
            f"GNSS emulator: profile {prof_name}, session bias ({c[0]:+.2f}, {c[1]:+.2f}) m, "
            + ('environment grid' if self.data_model is not None else f"{len(self.regions)} covered regions"))

    def on_gt(self, msg):
        self.pose = msg

    def u(self, ab):
        return float(self.rng.uniform(ab[0], ab[1]))

    def env_sigma(self, x, y):
        P = self.P
        s = P['sigma_open']
        near = 0.0
        for b in self.buildings:
            d = dist_poly(b['polygon'], x, y)
            if d < 30:
                near = max(near, math.exp(-d / 10.0))
        s += P['sigma_wall'] * near
        if any(math.hypot(x - tx, y - ty) < r for tx, ty, r, h in self.trees):
            s += P['sigma_tree']
        return s

    def tick(self):
        if self.pose is None:
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        dt = 1.0 / self.P['rate'] if self.last_t is None else max(now - self.last_t, 1e-3)
        self.last_t = now
        P = self.P
        p = self.pose.pose.pose
        q = p.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        x = p.position.x + math.cos(yaw) * self.ant[0] - math.sin(yaw) * self.ant[1]
        y = p.position.y + math.sin(yaw) * self.ant[0] + math.cos(yaw) * self.ant[1]
        if self.data_model is not None:
            self.tick_data(now, dt, x, y, p.position.z)
            return

        # session bias and multipath
        self.c += self.rng.normal(0, P['session_bias_rw'] * math.sqrt(dt), 2)
        a = math.exp(-dt / P['tau'])
        self.m = self.m * a + math.sqrt(1 - a * a) * self.env_sigma(x, y) * self.rng.normal(0, 1, 2)
        w = self.rng.normal(0, P['sigma_white'], 2)

        # cover state machine
        reg = next((r for r in self.regions if inside(r['polygon'], x, y)), None)
        if reg is not None and self.region is None:
            self.region, self.t_entry = reg, now
            arcade = reg['kind'] == 'arcade'
            self.ev = dict(onset=P['arcade_onset'] if arcade else self.u(P['onset']),
                           lost=None if (P['lost'] is None or arcade) else self.u(P['lost']),
                           cap=self.u(P['cap']), growth=self.u(P['growth']),
                           degraded=False, reacq=False)
        elif reg is None and self.region is not None:
            # leaving cover: a lost solution comes back now (if it did not near a door)
            if self.outage:
                self.reacquire(now)
            elif self.ev['degraded'] and not self.ev['reacq']:
                self.exit_t, self.exit_sigma0 = now, P['exit_sigma']
            self.region = None
        t_in = now - self.t_entry if self.region is not None else 0.0
        sigma_out = P['sigma_base']
        ev = self.ev
        if self.region is not None and not ev['reacq']:
            if t_in > ev['onset'] and not self.outage:
                ev['degraded'] = True
                self.d_dir += self.rng.normal(0, 0.15 * math.sqrt(dt))
                self.d += ev['growth'] * dt * np.array([math.cos(self.d_dir), math.sin(self.d_dir)])
                n = np.linalg.norm(self.d)
                if n > ev['cap']:
                    self.d *= ev['cap'] / n
            if ev['lost'] is not None and t_in > ev['lost'] and not self.outage:
                self.outage = True
            if self.outage and P['reacquire_dist'] > 0 and any(
                    math.hypot(x - dx_, y - dy_) < P['reacquire_dist']
                    for dx_, dy_ in self.region.get('doors', [])):
                self.reacquire(now)
            # reported deviation: rises lead s before the error (the expected size of d then)
            expect = min(max(0.0, t_in + P['lead'] - ev['onset']) * ev['growth'], ev['cap'])
            sigma = sigma_out + P['sigma_factor'] * max(expect, float(np.linalg.norm(self.d)))
        else:
            # after the degradation (outside, or reacquired near a door): d decays, and the
            # reported deviation decays from its value at reacquisition or is proportional to d
            self.d *= math.exp(-dt / P['exit_tau'])
            if self.exit_t is not None and self.exit_sigma0 is not None:
                k = math.exp(-(now - self.exit_t) / P['exit_sigma_tau'])
                sigma = sigma_out + (self.exit_sigma0 - sigma_out) * k
            else:
                sigma = sigma_out + P['sigma_factor'] * float(np.linalg.norm(self.d))
        err = self.c + self.m + self.d + w
        fix = not self.outage
        msg = NavSatFix()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'gps_link'
        if fix:
            lat, lon, alt = self.mf.to_geo(x + err[0], y + err[1], self.ant[2])
            msg.status.status = NavSatStatus.STATUS_FIX
            var = sigma * sigma
            msg.position_covariance = [var, 0.0, 0.0, 0.0, var, 0.0, 0.0, 0.0, (1.5 * sigma) ** 2]
        else:
            lat, lon, alt = self.mf.to_geo(x + err[0] + self.rng.normal(0, 50), y + err[1] + self.rng.normal(0, 50), self.ant[2])
            msg.status.status = NavSatStatus.STATUS_NO_FIX
            msg.position_covariance = [1e4, 0.0, 0.0, 0.0, 1e4, 0.0, 0.0, 0.0, 1e4]
            sigma = 100.0
        msg.status.service = NavSatStatus.SERVICE_GPS
        msg.latitude, msg.longitude, msg.altitude = lat, lon, alt
        msg.position_covariance_type = NavSatFix.COVARIANCE_TYPE_DIAGONAL_KNOWN
        self.pub.publish(msg)
        kind = 0 if self.region is None else (2 if self.region['kind'] == 'arcade' else 1)
        self.pub_dbg.publish(Float64MultiArray(data=[
            now, float(kind), t_in, *self.c, *self.m, *self.d, *w, sigma, 1.0 if fix else 0.0, x, y]))

    def tick_data(self, now, dt, x, y, z_ground):
        roof, sky = self.env.at(x, y, z_ground)
        err, sigma, b, e = self.data_model.step(dt, roof, sky)
        msg = NavSatFix()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'gps_link'
        msg.latitude, msg.longitude, msg.altitude = self.mf.to_geo(x + err[0], y + err[1], z_ground + self.ant[2])
        msg.status.status = NavSatStatus.STATUS_FIX
        msg.status.service = NavSatStatus.SERVICE_GPS
        var = sigma * sigma
        msg.position_covariance = [var, 0.0, 0.0, 0.0, var, 0.0, 0.0, 0.0, (1.5 * sigma) ** 2]
        msg.position_covariance_type = NavSatFix.COVARIANCE_TYPE_DIAGONAL_KNOWN
        self.pub.publish(msg)
        t_in = self.data_model.t_in if roof else 0.0
        self.pub_dbg.publish(Float64MultiArray(data=[
            now, 1.0 if roof else 0.0, t_in, *b, *e, 0.0, 0.0, 0.0, 0.0, sigma, 1.0, x, y]))

    def reacquire(self, now):
        P = self.P
        ang = self.rng.uniform(-math.pi, math.pi)
        self.d = self.u(P['reacquire_err']) * np.array([math.cos(ang), math.sin(ang)])
        self.outage = False
        self.ev['reacq'] = True
        self.exit_t, self.exit_sigma0 = now, P['exit_sigma']


def main():
    rclpy.init()
    rclpy.spin(GnssEmulator())


if __name__ == '__main__':
    main()
