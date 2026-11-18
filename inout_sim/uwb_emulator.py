#!/usr/bin/env python3
"""UWB positioning emulator: the tag's position (geometry_msgs/PoseWithCovarianceStamped, map
frame, on /uwb/pose) under cover (the world's covered regions, where the anchors are), from the
simulator's ground truth: a permanent offset (the anchors' survey against the map), NLOS multipath
(Gauss-Markov bursts) and white noise; the reported deviation rises during NLOS (as a solver's
residual does), less than the error.

Also publishes /uwb/emulator (std_msgs/Float64MultiArray): [t, nlos (1/0), offset x, y,
multipath x, y, true tag x, y].

Parameters: regions_file (world_gen.py's), seed, rate (Hz), offset [x, y] (m), white (m),
nlos_rate (episodes per second), nlos_duration [min, max] (s), nlos_sigma (m), nlos_tau (s),
los_sigma (m), tag [x, y] (in base_footprint), pose_topic, debug_topic.
"""

import math

import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray

from inout_sim.gnss_emulator import inside


class UwbEmulator(Node):
    def __init__(self):
        super().__init__('uwb_emulator')
        R = yaml.safe_load(open(self.declare_parameter('regions_file', '').value))
        self.regions = R['covered']
        self.rng = np.random.default_rng(self.declare_parameter('seed', 0).value)
        self.rate = self.declare_parameter('rate', 5.0).value
        self.offset = np.array(self.declare_parameter('offset', [0.30, -0.20]).value)
        self.white = self.declare_parameter('white', 0.08).value
        self.nlos_rate = self.declare_parameter('nlos_rate', 1.0 / 60.0).value
        self.nlos_dur = list(self.declare_parameter('nlos_duration', [5.0, 15.0]).value)
        self.nlos_sigma = self.declare_parameter('nlos_sigma', 0.5).value
        self.nlos_tau = self.declare_parameter('nlos_tau', 3.0).value
        self.los_sigma = self.declare_parameter('los_sigma', 0.05).value
        self.tag = list(self.declare_parameter('tag', [0.0, 0.0]).value)
        self.mp = np.zeros(2)
        self.nlos_until = -1.0
        self.pose = None
        self.create_subscription(Odometry, '/ground_truth/odom', self.on_gt, 10)
        self.pub = self.create_publisher(
            PoseWithCovarianceStamped, self.declare_parameter('pose_topic', '/uwb/pose').value, 10)
        self.pub_dbg = self.create_publisher(
            Float64MultiArray, self.declare_parameter('debug_topic', '/uwb/emulator').value, 10)
        self.create_timer(1.0 / self.rate, self.tick)
        self.get_logger().info(
            f'UWB emulator: offset ({self.offset[0]:+.2f}, {self.offset[1]:+.2f}) m, '
            f'{len(self.regions)} covered regions')

    def on_gt(self, msg):
        self.pose = msg

    def tick(self):
        if self.pose is None:
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        p = self.pose.pose.pose
        q = p.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        x = p.position.x + math.cos(yaw) * self.tag[0] - math.sin(yaw) * self.tag[1]
        y = p.position.y + math.sin(yaw) * self.tag[0] + math.cos(yaw) * self.tag[1]
        if not any(inside(r['polygon'], x, y) for r in self.regions):
            self.nlos_until = -1.0
            return
        if now >= self.nlos_until and self.rng.random() < self.nlos_rate / self.rate:
            self.nlos_until = now + self.rng.uniform(*self.nlos_dur)
        nlos = now < self.nlos_until
        phi = math.exp(-1.0 / (self.rate * self.nlos_tau))
        s = self.nlos_sigma if nlos else self.los_sigma
        self.mp = phi * self.mp + s * math.sqrt(1 - phi * phi) * self.rng.standard_normal(2)
        meas = np.array([x, y]) + self.offset + self.mp + self.white * self.rng.standard_normal(2)
        sig = 0.25 if nlos else 0.1
        msg = PoseWithCovarianceStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        msg.pose.pose.position.x = float(meas[0])
        msg.pose.pose.position.y = float(meas[1])
        msg.pose.pose.orientation.w = 1.0
        c = [0.0] * 36
        c[0] = c[7] = sig * sig
        c[14] = c[21] = c[28] = c[35] = 1e6
        msg.pose.covariance = c
        self.pub.publish(msg)
        dbg = Float64MultiArray()
        dbg.data = [now, float(nlos), *map(float, self.offset), *map(float, self.mp), x, y]
        self.pub_dbg.publish(dbg)


def main():
    rclpy.init()
    rclpy.spin(UwbEmulator())


if __name__ == '__main__':
    main()
