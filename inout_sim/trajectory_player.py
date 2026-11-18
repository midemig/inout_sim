#!/usr/bin/env python3
"""Moves the robot along a recorded trajectory (the reference trajectory of a real bag), with its
timing, height and attitude, instead of driving it: the simulated sensors then see the world from
the same poses as the real robot did, so simulation and recording compare pose by pose (and no
curb or step of the real terrain stops a small simulated base).

Sets the pose of the (static) model through Gazebo's /world/<world>/set_pose and publishes the
ground truth (/ground_truth/odom: map -> base_footprint, with velocities) that the other nodes
(odom_noise, gnss_emulator) use. Exits at the end of the trajectory (the launch shuts down).

Parameters: trajectory_file (text: t x y z qx qy qz qw of base_footprint in the world frame, t from
0), world, model (robot), rate (Hz, 25), start_delay (s of simulated time before moving, 2).
"""

import numpy as np
import rclpy
from gz.msgs.boolean_pb2 import Boolean
from gz.msgs.pose_pb2 import Pose
from gz.transport import Node as GzNode
from nav_msgs.msg import Odometry
from rclpy.node import Node
from scipy.spatial.transform import Rotation, Slerp


class TrajectoryPlayer(Node):
    def __init__(self):
        super().__init__('trajectory_player')
        T = np.loadtxt(self.declare_parameter('trajectory_file', '').value)
        self.world = self.declare_parameter('world', '').value
        self.model = self.declare_parameter('model', 'robot').value
        self.delay = self.declare_parameter('start_delay', 2.0).value
        rate = self.declare_parameter('rate', 25.0).value
        self.t, self.p = T[:, 0], T[:, 1:4]
        self.rot = Slerp(self.t, Rotation.from_quat(T[:, 4:8]))
        self.gz = GzNode()
        self.service = f'/world/{self.world}/set_pose'
        self.pub = self.create_publisher(Odometry, '/ground_truth/odom', 10)
        self.t0 = None
        self.last = None
        self.create_timer(1.0 / rate, self.tick)
        self.get_logger().info(f'trajectory player: {len(T)} poses, {self.t[-1]:.0f} s, model {self.model} in {self.world}')

    def pose_at(self, s):
        s = min(max(s, self.t[0]), self.t[-1])
        p = np.array([np.interp(s, self.t, self.p[:, k]) for k in range(3)])
        return p, self.rot(s)

    def tick(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        if now <= 0.0:
            return
        if self.t0 is None:
            self.t0 = now + self.delay
        s = now - self.t0
        if s > self.t[-1]:
            self.get_logger().info('trajectory completed')
            raise SystemExit
        p, R = self.pose_at(s)
        q = R.as_quat()
        req = Pose()
        req.name = self.model
        req.position.x, req.position.y, req.position.z = p
        req.orientation.x, req.orientation.y, req.orientation.z, req.orientation.w = q
        self.gz.request(self.service, req, Pose, Boolean, 200)
        msg = Odometry()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        msg.child_frame_id = 'base_footprint'
        o = msg.pose.pose
        o.position.x, o.position.y, o.position.z = p
        o.orientation.x, o.orientation.y, o.orientation.z, o.orientation.w = q
        if self.last is not None and s > self.last[0]:
            dt = s - self.last[0]
            v = R.inv().apply((p - self.last[1]) / dt)       # in the body frame
            w = (self.last[2].inv() * R).as_rotvec() / dt
            msg.twist.twist.linear.x, msg.twist.twist.linear.y, msg.twist.twist.linear.z = v
            msg.twist.twist.angular.x, msg.twist.twist.angular.y, msg.twist.twist.angular.z = w
        self.last = (s, p, R)
        self.pub.publish(msg)


def main():
    rclpy.init()
    node = TrajectoryPlayer()
    try:
        rclpy.spin(node)
    except SystemExit:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
