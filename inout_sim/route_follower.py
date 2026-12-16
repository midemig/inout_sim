#!/usr/bin/env python3
"""Drives the simulated robot along the world's route (config/<world>_route.yaml) with a pure
pursuit controller on the ground truth, and exits when it reaches the last waypoint (the launch
file then shuts the simulation down).

Parameters: route_file, speed (m/s, 1.0), lookahead (m, 1.5)
"""

import math

import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node


class RouteFollower(Node):
    def __init__(self):
        super().__init__('route_follower')
        R = yaml.safe_load(open(self.declare_parameter('route_file', '').value))
        self.v = self.declare_parameter('speed', 1.0).value
        self.L = self.declare_parameter('lookahead', 1.5).value
        wp = np.array(R['waypoints'], float)
        pts = [wp[0]]
        for a, b in zip(wp[:-1], wp[1:]):          # densify every 0.25 m
            n = max(1, int(np.linalg.norm(b - a) / 0.25))
            pts += [a + (b - a) * k / n for k in range(1, n + 1)]
        self.path = np.array(pts)
        self.i = 0
        self.done = False
        self.pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.create_subscription(Odometry, '/ground_truth/odom', self.on_gt, 10)
        self.get_logger().info(f'route of {len(self.path)} points, {self.length():.0f} m')

    def length(self):
        return float(np.sum(np.linalg.norm(np.diff(self.path, axis=0), axis=1)))

    def on_gt(self, m):
        if self.done:
            return
        p = m.pose.pose
        q = p.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        pos = np.array([p.position.x, p.position.y])
        # advance along the path: the first point farther than the lookahead
        while self.i < len(self.path) - 1 and np.linalg.norm(self.path[self.i] - pos) < self.L:
            self.i += 1
        tgt = self.path[self.i]
        if self.i == len(self.path) - 1 and np.linalg.norm(tgt - pos) < 0.5:
            self.pub.publish(Twist())
            self.done = True
            self.get_logger().info('route completed')
            raise SystemExit
        dx, dy = tgt - pos
        lx = math.cos(yaw) * dx + math.sin(yaw) * dy
        ly = -math.sin(yaw) * dx + math.cos(yaw) * dy
        d2 = lx * lx + ly * ly
        curv = 2 * ly / max(d2, 1e-6)
        cmd = Twist()
        if lx < 0.2 and (abs(ly) > 0.3 or lx < 0):   # beside or behind (a U-turn): turn in place
            cmd.angular.z = 0.8 * math.copysign(1, ly)
        else:
            v = self.v / (1 + 2.0 * abs(curv))
            cmd.linear.x = v
            cmd.angular.z = max(-1.0, min(1.0, v * curv))
        self.pub.publish(cmd)


def main():
    rclpy.init()
    node = RouteFollower()
    try:
        rclpy.spin(node)
    except SystemExit:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
