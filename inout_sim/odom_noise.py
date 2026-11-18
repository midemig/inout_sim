#!/usr/bin/env python3
"""Wheel odometry with realistic errors, from the simulator's ground truth: the travelled distance
with a scale error and noise, the turn with a scale error, a gyro bias and noise. Publishes
/odom (nav_msgs/Odometry, odom -> base_footprint) and the odom -> base_footprint transform.

Parameters (defaults like a skid-steer robot whose yaw comes from a good gyro):
  scale_error 0.01, dist_noise 0.01 (m / sqrt(m)), yaw_scale_error 0.005,
  gyro_bias 0.0003 (rad/s), yaw_noise 0.002 (rad / sqrt(rad)), seed
"""

import math

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from tf2_ros import TransformBroadcaster


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class OdomNoise(Node):
    def __init__(self):
        super().__init__('odom_noise')
        g = lambda n, v: self.declare_parameter(n, v).value  # noqa: E731
        self.k_s = g('scale_error', 0.01)
        self.n_s = g('dist_noise', 0.01)
        self.k_y = g('yaw_scale_error', 0.005)
        self.b_g = g('gyro_bias', 0.0003)
        self.n_y = g('yaw_noise', 0.002)
        self.rng = np.random.default_rng(g('seed', 0) + 1000)
        self.prev = None
        self.x = self.y = self.th = 0.0
        self.pub = self.create_publisher(Odometry, '/odom', 10)
        self.tf = TransformBroadcaster(self)
        self.create_subscription(Odometry, '/ground_truth/odom', self.on_gt, 50)

    def on_gt(self, m):
        p = m.pose.pose
        t = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
        cur = (t, p.position.x, p.position.y, yaw_of(p.orientation))
        if self.prev is None:
            self.prev = cur
            return
        t0, x0, y0, th0 = self.prev
        dt = t - t0
        if dt <= 0:
            return
        self.prev = cur
        dx, dy = cur[1] - x0, cur[2] - y0
        ds = dx * math.cos(th0) + dy * math.sin(th0)          # signed, along the heading
        dth = math.atan2(math.sin(cur[3] - th0), math.cos(cur[3] - th0))
        ds = ds * (1 + self.k_s) + self.rng.normal(0, self.n_s * math.sqrt(abs(ds)) + 1e-9)
        dth = dth * (1 + self.k_y) + self.b_g * dt + self.rng.normal(0, self.n_y * math.sqrt(abs(dth)) + 1e-9)
        self.x += ds * math.cos(self.th + dth / 2)
        self.y += ds * math.sin(self.th + dth / 2)
        self.th += dth
        o = Odometry()
        o.header = m.header
        o.header.frame_id = 'odom'
        o.child_frame_id = 'base_footprint'
        o.pose.pose.position.x, o.pose.pose.position.y = self.x, self.y
        o.pose.pose.orientation.z, o.pose.pose.orientation.w = math.sin(self.th / 2), math.cos(self.th / 2)
        o.twist.twist.linear.x = ds / dt
        o.twist.twist.angular.z = dth / dt
        cov = [0.0] * 36
        cov[0] = cov[7] = 0.01
        cov[35] = 0.01
        o.pose.covariance = cov
        o.twist.covariance = cov
        self.pub.publish(o)
        tr = TransformStamped()
        tr.header = o.header
        tr.child_frame_id = 'base_footprint'
        tr.transform.translation.x, tr.transform.translation.y = self.x, self.y
        tr.transform.rotation = o.pose.pose.orientation
        self.tf.sendTransform(tr)


def main():
    rclpy.init()
    rclpy.spin(OdomNoise())


if __name__ == '__main__':
    main()
