#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Int64
from sensor_msgs.msg import Joy
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Vector3
import numpy as np
from robot_rodeo_gym.srv import GetGoal
from std_srvs.srv import Empty


class PolicyTeleopNode(Node):
    def __init__(self):
        super().__init__('policy_teleop_node')
        self.teleop_camera_pub = self.create_publisher(Vector3, '/teleop_camera_toggle', 1)
        self.reset_robot_client = self.create_client(Empty, '/reset_robot')
        self.goal_pub = self.create_publisher(PoseStamped, '/goal_pose', 1)
        self.reset_goal_pub = self.create_publisher(PoseStamped, '/goal_reset', 1)
        self.joy_sub = self.create_subscription(Joy, '/joy', self.joy_callback, 1)
        self.odom_sub = self.create_subscription(Odometry, '/ground_truth_odom', self.odom_callback, 1)
        self.obstacle_id_sub = self.create_subscription(Int64, '/obstacle_id', self.obstacle_id_callback, 1)
        self.goal_srv = self.create_client(GetGoal, '/get_goal')
        self.current_position = None
        self.current_orientation = None
        self.orientation_quaternion = None
        self.current_obstacle_id = -1
        self.curr_goal_id = -1
        self.go_to_goal = False
        self.num_goals = 0
        self.last_goal = [0.0, 0.0]


    def joy_callback(self, msg):
        if len(msg.buttons)<11 or len(msg.axes)<8:
            return
        
        if msg.buttons[1] == 1:#B
            self.go_to_goal = not self.go_to_goal
            if not self.go_to_goal:
                self.reset_goal()
                self.curr_goal_id = -1
                self.get_logger().info("Stopped going to goals and reset.")
            else:
                msg_odom = Odometry()
                msg_odom.header.stamp = self.get_clock().now().to_msg()
                msg_odom.header.frame_id = "map"
                msg_odom.pose.pose.position.x = self.current_position[0] if self.current_position else 0.0
                msg_odom.pose.pose.position.y = self.current_position[1] if self.current_position else 0.0
                msg_odom.pose.pose.position.z = self.current_position[2] if self.current_position else 0.0
                msg_odom.pose.pose.orientation.x = self.orientation_quaternion[0] if self.orientation_quaternion else 0.0
                msg_odom.pose.pose.orientation.y = self.orientation_quaternion[1] if self.orientation_quaternion else 0.0
                msg_odom.pose.pose.orientation.z = self.orientation_quaternion[2] if self.orientation_quaternion else 0.0
                msg_odom.pose.pose.orientation.w = self.orientation_quaternion[3] if self.orientation_quaternion else 1.0
                self.odom_callback(msg_odom)

        if msg.buttons[2] == 1: #X
            camera_msg = Vector3()
            camera_msg.x = 0.0
            camera_msg.y = 0.0
            camera_msg.z = 0.0
            self.teleop_camera_pub.publish(camera_msg)
            self.get_logger().info("Published camera toggle command.")

        if msg.buttons[3] == 1: #Y
            request = Empty.Request()
            future = self.reset_robot_client.call_async(request)
            self.get_logger().info("Published reset robot command.")

        if len(msg.axes)>6:
            idx1 = 6
            idx2 = 7
        else:
            idx1 = 4
            idx2 = 5
        if msg.axes[idx1] != 0.0 or msg.axes[idx2] != 0.0: #Crosspad
            camera_msg = Vector3()
            camera_msg.x = msg.axes[idx1] * 2
            camera_msg.y = msg.axes[idx2] * 2
            camera_msg.z = 2.0
            self.teleop_camera_pub.publish(camera_msg)


    def odom_callback(self, msg):
        self.current_position = (msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z)
        x = msg.pose.pose.orientation.x
        y = msg.pose.pose.orientation.y
        z = msg.pose.pose.orientation.z
        w = msg.pose.pose.orientation.w
        self.orientation_quaternion = (x, y, z, w)
        self.current_orientation = self.from_quaternion_to_euler(x, y, z, w)

    def obstacle_id_callback(self, msg):
        self.current_obstacle_id = msg.data

        if self.go_to_goal:
            if self.current_obstacle_id == 0 and self.curr_goal_id == -1:
                self.curr_goal_id = 0
                request = GetGoal.Request()
                request.goal_id = self.curr_goal_id
                future = self.goal_srv.call_async(request)
                future.add_done_callback(self.goal_srv_response_callback)
            elif self.current_obstacle_id > 0 and self.curr_goal_id == -1:
                self.curr_goal_id = self.current_obstacle_id
                request = GetGoal.Request()
                request.goal_id = self.curr_goal_id
                future = self.goal_srv.call_async(request)
                future.add_done_callback(self.goal_srv_response_callback)
            elif self.dist(self.last_goal, self.current_position) < 0.25:
                self.curr_goal_id += 1
                if self.curr_goal_id < self.num_goals:
                    request = GetGoal.Request()
                    request.goal_id = self.curr_goal_id
                    future = self.goal_srv.call_async(request)
                    future.add_done_callback(self.goal_srv_response_callback)
                else:
                    self.get_logger().info("Reached final goal.")
                    self.go_to_goal = False
                    self.reset_goal()
                    self.curr_goal_id = 0
                    
    def goal_srv_response_callback(self, future):
        try:
            response = future.result()
            self.num_goals = response.num_goals
            if response.is_goal:
                self.set_goal(response.x, response.y)
        except Exception as e:
            self.get_logger().error(f"Service call failed: {e}")

    def set_goal(self, x, y, z=0.0):
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "map"
        msg.pose.position.x = x
        msg.pose.position.y = y
        msg.pose.position.z = z
        msg.pose.orientation.x = 0.0
        msg.pose.orientation.y = 0.0
        msg.pose.orientation.z = 0.0
        msg.pose.orientation.w = 1.0
        self.goal_pub.publish(msg)
        self.last_goal = [x, y]

    def reset_goal(self):
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "map"
        msg.pose.position.x = 0.0
        msg.pose.position.y = 0.0
        msg.pose.position.z = 0.0
        msg.pose.orientation.x = 0.0
        msg.pose.orientation.y = 0.0
        msg.pose.orientation.z = 0.0
        msg.pose.orientation.w = 1.0
        self.reset_goal_pub.publish(msg)
        self.go_to_goal = False

    def dist(self, goal, position):
        return np.sqrt((goal[0]-position[0])**2 + (goal[1]-position[1])**2)


    def from_quaternion_to_euler(self, x, y, z, w):
        import math
        t0 = +2.0 * (w * x + y * z)
        t1 = +1.0 - 2.0 * (x * x + y * y)
        roll_x = math.atan2(t0, t1)

        t2 = +2.0 * (w * y - z * x)
        t2 = +1.0 if t2 > +1.0 else t2
        t2 = -1.0 if t2 < -1.0 else t2
        pitch_y = math.asin(t2)

        t3 = +2.0 * (w * z + x * y)
        t4 = +1.0 - 2.0 * (y * y + z * z)
        yaw_z = math.atan2(t3, t4)
        return roll_x, pitch_y, yaw_z  # in radians

    def calculate_goal_pose(self, angle):
        goal_x = np.cos(angle)
        goal_y = np.sin(angle)
        return goal_x, goal_y

def main(args=None):
    rclpy.init(args=args)
    node = PolicyTeleopNode()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Quitting...")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()