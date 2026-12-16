#!/usr/bin/env python3
"""Drives the simulated robot along the world's route (config/<world>_route.yaml) with a pure
pursuit controller on the ground truth, and exits when it reaches the last waypoint (the launch
file then shuts the simulation down).

Parameters: route_file, speed (m/s, 1.0; overridden by the route's 'speed' when use_route_speed), lookahead (m, 1.5),
stuck_timeout (s, 60: with no 0.3 m of progress while driving, the follower logs 'ROUTE STUCK' and exits)
Route file: start [x, y, yaw], waypoints [[x, y], ...], optional waits [[waypoint index, seconds], ...] (the robot
stops at that waypoint for that long, in ROS time: sim time in Gazebo) and speed.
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
        if self.declare_parameter('use_route_speed', True).value and 'speed' in R:
            self.v = float(R['speed'])
        self.L = self.declare_parameter('lookahead', 1.5).value
        self.stuck_timeout = self.declare_parameter('stuck_timeout', 60.0).value
        self.progress = None                       # (time, position) of the last 0.3 m of progress
        wp = np.array(R['waypoints'], float)
        waits = {int(i): float(d) for i, d in R.get('waits', [])}
        pts = [wp[0]]
        self.waits = {}                            # densified index -> seconds
        if 0 in waits:
            self.waits[0] = waits[0]
        for j, (a, b) in enumerate(zip(wp[:-1], wp[1:])):          # densify every 0.25 m
            n = max(1, int(np.linalg.norm(b - a) / 0.25))
            pts += [a + (b - a) * k / n for k in range(1, n + 1)]
            if j + 1 in waits:
                self.waits[len(pts) - 1] = self.waits.get(len(pts) - 1, 0.0) + waits[j + 1]
        self.path = np.array(pts)
        for k in self.cusps():                     # reversals: reach them before turning (no lookahead shortcut)
            self.waits.setdefault(k, 0.0)
        self.i = 0
        self.wait_until = None
        self.done = False
        self.pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.create_subscription(Odometry, '/ground_truth/odom', self.on_gt, 10)
        self.get_logger().info(f'route of {len(self.path)} points, {self.length():.0f} m')

    def cusps(self, min_turn_deg=100.0):
        """indices of the densified path where the route turns back (direction change over min_turn_deg)."""
        out, prev = [], None
        for k in range(len(self.path) - 1):
            d = self.path[k + 1] - self.path[k]
            if np.linalg.norm(d) < 1e-6:
                continue
            d = d / np.linalg.norm(d)
            if prev is not None and np.dot(prev[1], d) < math.cos(math.radians(min_turn_deg)):
                out.append(prev[0] + 1)
            prev = (k, d)
        return out

    def length(self):
        return float(np.sum(np.linalg.norm(np.diff(self.path, axis=0), axis=1)))

    def on_gt(self, m):
        if self.done:
            return
        p = m.pose.pose
        q = p.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        pos = np.array([p.position.x, p.position.y])
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.wait_until is not None:            # stopped at a wait point
            if now < self.wait_until:
                self.pub.publish(Twist())
                return
            self.wait_until = None
            self.progress = None
        if self.progress is None or np.linalg.norm(pos - self.progress[1]) > 0.3:
            self.progress = (now, pos)
        elif now - self.progress[0] > self.stuck_timeout:
            self.pub.publish(Twist())
            self.done = True
            self.get_logger().error('ROUTE STUCK at (%.2f, %.2f), path index %d of %d'
                                    % (pos[0], pos[1], self.i, len(self.path)))
            raise SystemExit
        # advance along the path: the first point farther than the lookahead, but stop at wait points
        while self.i < len(self.path) - 1 and np.linalg.norm(self.path[self.i] - pos) < self.L:
            if self.i in self.waits:
                if np.linalg.norm(self.path[self.i] - pos) < 0.4:
                    self.wait_until = now + self.waits.pop(self.i)
                    self.progress = None
                    if self.wait_until > now:
                        self.get_logger().info('waiting %.0f s' % (self.wait_until - now))
                    self.pub.publish(Twist())
                    return
                break                              # approach the wait point itself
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
