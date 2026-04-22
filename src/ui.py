#!/usr/bin/env python3
import sys
import os
import signal
# PySide6 lives in ~/.venv, not in system Python — inject it before importing
_venv_site = os.path.expanduser('~/.venv/lib/python3.12/site-packages')
if _venv_site not in sys.path:
    sys.path.insert(0, _venv_site)
from PySide6 import QtCore, QtWidgets, QtGui
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QPlainTextEdit
import time
import rclpy
from rclpy.node import Node
from rclpy.parameter_client import AsyncParameterClient
from ament_index_python.packages import get_package_share_directory
from std_msgs.msg import Float64, Int64, Int64MultiArray
from sensor_msgs.msg import JointState
from robot_rodeo_gym.srv import SetCameraFollow, SetEntityPose, GetName
import math
from geometry_msgs.msg import Quaternion, Twist, Vector3
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from std_srvs.srv import Empty


class MyWidget(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Robot Rodeo Gym UI")
        self.resize(600, 200)

        # --- Init ROS ---
        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node('ui_controller_node')

        # --- Timers ---
        # Main ROS loop (keeps callbacks alive)
        self.ros_timer = QtCore.QTimer()
        self.ros_timer.timeout.connect(self.spin_ros_node)
        self.ros_timer.start(10)

        # --- ROS Clients ---
        self.setup_ros_publishers_and_subscribers()

        # Connection Poller (Tries to connect every 1s )
        self.connect_timer = QtCore.QTimer()
        self.connect_timer.timeout.connect(self.attempt_connection)

        self.connect_timer.start(1000) 
        # --- UI State ---
        self.robot_name = None
        self.following = False
        self.shutting_down = False
        
        self.last_joint_state_update = 0
        self.obstacle_id = 0

        # --- Widgets ---
        self.status_label = QtWidgets.QLabel("Status: Searching for Simulation...")
        self.status_label.setStyleSheet("color: orange; font-weight: bold;")
        
        self.robot_name_label = QtWidgets.QLabel("Robot: ???")
        self.world_name_label = QtWidgets.QLabel("World: ???")
        
        self.camera_cords = QtWidgets.QLineEdit("1.0, 1.0, 1.0")
        self.camera_cords.setPlaceholderText("x, y, z")
        
        self.camera_button = QtWidgets.QPushButton("Set Camera Follow")
        self.camera_button.setEnabled(False) # Disable until connected
        
        self.reset_position_label = QtWidgets.QLabel("Robot origin Position (x, y, z):")

        self.reset_position = QtWidgets.QLineEdit("-6.0, -4.0, 0.12")
        self.reset_position.setPlaceholderText("x, y, z")

        self.reset_button = QtWidgets.QPushButton("Reset Robot")
        self.reset_button.setEnabled(False) # Disable until connected

        # --- Layout ---
        layout = QtWidgets.QVBoxLayout(self)
        
        # Row 1: Status Info
        layout.addWidget(self.status_label)
        info_layout = QtWidgets.QHBoxLayout()
        info_layout.addWidget(self.robot_name_label)
        info_layout.addWidget(self.world_name_label)
        layout.addLayout(info_layout)

        # Row 2: Camera Controls
        cam_layout = QtWidgets.QHBoxLayout()
        cam_layout.addWidget(QtWidgets.QLabel("Offset:"))
        cam_layout.addWidget(self.camera_cords, 1)
        cam_layout.addWidget(self.camera_button)
        layout.addLayout(cam_layout)
        
        # Row 3: Reset
        reset_layout = QtWidgets.QHBoxLayout()
        reset_layout.addWidget(self.reset_position_label)
        reset_layout.addWidget(self.reset_position, 1)
        reset_layout.addWidget(self.reset_button)
        layout.addLayout(reset_layout)

        # Row 4: Visual Flipper Controls
        line = QtWidgets.QFrame()
        line.setFrameShape(QtWidgets.QFrame.HLine)
        line.setFrameShadow(QtWidgets.QFrame.Sunken)
        layout.addWidget(line)

        # Build the Visual Control Panel
        self.setup_visual_controls(layout)

        # Row 5: Score Box
        self.obstacle_id_label = QtWidgets.QLabel("Current obstacle ID: N/A")
        self.score_box = QPlainTextEdit()
        self.score_box.setReadOnly(True)
        layout.addWidget(self.obstacle_id_label)
        layout.addWidget(self.score_box)

        # --- Connections ---
        self.camera_button.clicked.connect(self.toggle_flw_button)
        self.reset_button.clicked.connect(self.reset_robot)
        self.camera_cords.editingFinished.connect(self.update_offset_if_active)

    def setup_ros_publishers_and_subscribers(self):
        self.set_cam_client = self.node.create_client(SetCameraFollow, '/set_camera_follow')
        self.stop_cam_client = self.node.create_client(SetCameraFollow, '/stop_camera_follow')
        self.set_pose_client = self.node.create_client(SetEntityPose, '/set_entity_pose')

        self.pub_fl = self.node.create_publisher(Float64, '/flippers_cmd_pos/front_left', 1)
        self.pub_fr = self.node.create_publisher(Float64, '/flippers_cmd_pos/front_right', 1)
        self.pub_rl = self.node.create_publisher(Float64, '/flippers_cmd_pos/rear_left', 1)
        self.pub_rr = self.node.create_publisher(Float64, '/flippers_cmd_pos/rear_right', 1)
        self.pub_fl_vel = self.node.create_publisher(Float64, '/flippers_cmd_vel/front_left', 1)
        self.pub_fr_vel = self.node.create_publisher(Float64, '/flippers_cmd_vel/front_right', 1)
        self.pub_rl_vel = self.node.create_publisher(Float64, '/flippers_cmd_vel/rear_left', 1)
        self.pub_rr_vel = self.node.create_publisher(Float64, '/flippers_cmd_vel/rear_right', 1)
        self.pub_vel = self.node.create_publisher(Twist, '/cmd_vel', 1)
        
        self.joint_state_sub = self.node.create_subscription(JointState,'/joint_state', self.joint_state_callback, 1)

        self.obstacle_score_sub = self.node.create_subscription(Int64MultiArray, '/obstacle_score', self.obstacle_score_callback, 1)
        self.obstacle_id_sub = self.node.create_subscription(Int64,'/obstacle_id', self.obstacle_id_callback, 1)

        self.teleop_camera_sub = self.node.create_subscription(Vector3, '/teleop_camera_toggle', self.teleop_camera_callback, 1)
        self.reset_client = self.node.create_client(Empty, '/reset_robot')

        self.param_client = AsyncParameterClient(self.node, '/ground_truth_publisher')
        self.arena_name_client = self.node.create_client(GetName, '/get_arena_name')

    def setup_visual_controls(self, parent_layout):
        """Creates the diagram-based control layout."""
        
        # 1. Front Input (Top Center)
        front_layout = QtWidgets.QHBoxLayout()
        front_layout.addStretch()
        front_layout.addWidget(QtWidgets.QLabel("Front Vel:"))
        self.front_vel_edit = QtWidgets.QLineEdit("0.0")
        self.front_vel_edit.setFixedWidth(60)
        self.front_vel_edit.setAlignment(QtCore.Qt.AlignCenter)
        front_layout.addWidget(self.front_vel_edit)
        front_layout.addStretch()
        parent_layout.addLayout(front_layout)

        # 2. Middle Section (Left Controls - Image - Right Controls)
        mid_layout = QtWidgets.QHBoxLayout()

        # --- Left Side Controls (FL & RL) ---
        left_col = QtWidgets.QVBoxLayout()
        
        # FL Controls
        fl_pos_layout = QtWidgets.QHBoxLayout()
        fl_pos_layout.addStretch()
        fl_pos_layout.addWidget(QtWidgets.QLabel("Position (set/current):"))
        self.fl_pos = QtWidgets.QLineEdit("0.0")
        self.fl_pos.setFixedWidth(50)
        self.fl_pos_cur = QtWidgets.QLineEdit("0.0")
        self.fl_pos_cur.setFixedWidth(50)
        self.fl_pos_cur.setReadOnly(True)
        fl_pos_layout.addWidget(self.fl_pos)
        fl_pos_layout.addWidget(self.fl_pos_cur)
        left_col.addLayout(fl_pos_layout)
        
        fl_vel_layout = QtWidgets.QHBoxLayout()
        fl_vel_layout.addStretch()
        fl_vel_layout.addWidget(QtWidgets.QLabel("Velocity (set/current):"))
        self.fl_vel = QtWidgets.QLineEdit("0.0")
        self.fl_vel.setFixedWidth(50)
        self.fl_vel_cur = QtWidgets.QLineEdit("0.0")
        self.fl_vel_cur.setFixedWidth(50)
        self.fl_vel_cur.setReadOnly(True)
        fl_vel_layout.addWidget(self.fl_vel)
        fl_vel_layout.addWidget(self.fl_vel_cur)
        left_col.addLayout(fl_vel_layout)

        left_col.addStretch() # Space between Front and Rear

        # RL Controls
        rl_pos_layout = QtWidgets.QHBoxLayout()
        rl_pos_layout.addStretch()
        rl_pos_layout.addWidget(QtWidgets.QLabel("Position (set/current):"))
        self.rl_pos = QtWidgets.QLineEdit("0.0")
        self.rl_pos.setFixedWidth(50)
        self.rl_pos_cur = QtWidgets.QLineEdit("0.0")
        self.rl_pos_cur.setFixedWidth(50)
        self.rl_pos_cur.setReadOnly(True)
        rl_pos_layout.addWidget(self.rl_pos)
        rl_pos_layout.addWidget(self.rl_pos_cur)
        left_col.addLayout(rl_pos_layout)

        rl_vel_layout = QtWidgets.QHBoxLayout()
        rl_vel_layout.addStretch()
        rl_vel_layout.addWidget(QtWidgets.QLabel("Velocity (set/current):"))
        self.rl_vel = QtWidgets.QLineEdit("0.0")
        self.rl_vel.setFixedWidth(50)
        self.rl_vel_cur = QtWidgets.QLineEdit("0.0")
        self.rl_vel_cur.setFixedWidth(50)
        self.rl_vel_cur.setReadOnly(True)
        rl_vel_layout.addWidget(self.rl_vel)
        rl_vel_layout.addWidget(self.rl_vel_cur)
        left_col.addLayout(rl_vel_layout)

        # --- Center Image ---
        self.image_label = QtWidgets.QLabel()
        robot_name = self.robot_name if self.robot_name is not None else "marv"
        
        # Use ROS package share directory for proper path resolution in both dev and installed modes
        try:
            robot_rodeo_gym_path = get_package_share_directory('robot_rodeo_gym')
            img_path = os.path.join(robot_rodeo_gym_path, "robots", robot_name, "ui_img", "robot.png")
        except Exception as e:
            print(f"Warning: Could not locate package share directory: {e}")
            # Fallback to relative path for development
            script_dir = os.path.dirname(os.path.abspath(__file__))
            img_path = os.path.join(script_dir, "..", "robots", robot_name, "ui_img", "robot.png")
            img_path = os.path.abspath(img_path)
        
        print(f"Loading robot image from: {img_path}")
        if os.path.exists(img_path):
            pixmap = QtGui.QPixmap(img_path)
            self.image_label.setPixmap(pixmap.scaledToHeight(300, QtCore.Qt.SmoothTransformation))
        else:
            self.image_label.setText("[robot.png not found]")
            self.image_label.setStyleSheet("border: 1px dashed grey; padding: 20px;")
            self.image_label.setAlignment(QtCore.Qt.AlignCenter)
        
        # --- Right Side Controls (FR & RR) ---
        right_col = QtWidgets.QVBoxLayout()

        # FR Controls
        fr_pos_layout = QtWidgets.QHBoxLayout()
        self.fr_pos = QtWidgets.QLineEdit("0.0")
        self.fr_pos.setFixedWidth(50)
        self.fr_pos_cur = QtWidgets.QLineEdit("0.0")
        self.fr_pos_cur.setFixedWidth(50)
        self.fr_pos_cur.setReadOnly(True)
        fr_pos_layout.addWidget(self.fr_pos_cur)
        fr_pos_layout.addWidget(self.fr_pos)
        fr_pos_layout.addWidget(QtWidgets.QLabel(":Position (current/set)"))
        fr_pos_layout.addStretch()
        right_col.addLayout(fr_pos_layout)
        
        fr_vel_layout = QtWidgets.QHBoxLayout()
        self.fr_vel = QtWidgets.QLineEdit("0.0")
        self.fr_vel.setFixedWidth(50)
        self.fr_vel_cur = QtWidgets.QLineEdit("0.0")
        self.fr_vel_cur.setFixedWidth(50)
        self.fr_vel_cur.setReadOnly(True)
        fr_vel_layout.addWidget(self.fr_vel_cur)
        fr_vel_layout.addWidget(self.fr_vel)
        fr_vel_layout.addWidget(QtWidgets.QLabel(":Velocity (current/set)"))
        fr_vel_layout.addStretch()
        right_col.addLayout(fr_vel_layout)

        right_col.addStretch()

        # RR Controls
        rr_pos_layout = QtWidgets.QHBoxLayout()
        self.rr_pos = QtWidgets.QLineEdit("0.0")
        self.rr_pos.setFixedWidth(50)
        self.rr_pos_cur = QtWidgets.QLineEdit("0.0")
        self.rr_pos_cur.setFixedWidth(50)
        self.rr_pos_cur.setReadOnly(True)
        rr_pos_layout.addWidget(self.rr_pos_cur)
        rr_pos_layout.addWidget(self.rr_pos)
        rr_pos_layout.addWidget(QtWidgets.QLabel(":Position (current/set)"))
        rr_pos_layout.addStretch()
        right_col.addLayout(rr_pos_layout)

        rr_vel_layout = QtWidgets.QHBoxLayout()
        self.rr_vel = QtWidgets.QLineEdit("0.0")
        self.rr_vel.setFixedWidth(50)
        self.rr_vel_cur = QtWidgets.QLineEdit("0.0")
        self.rr_vel_cur.setFixedWidth(50)
        self.rr_vel_cur.setReadOnly(True)
        rr_vel_layout.addWidget(self.rr_vel_cur)
        rr_vel_layout.addWidget(self.rr_vel)
        rr_vel_layout.addWidget(QtWidgets.QLabel(":Velocity (current/set)"))
        rr_vel_layout.addStretch()
        right_col.addLayout(rr_vel_layout)

        # Assemble Middle
        mid_layout.addLayout(left_col)
        mid_layout.addWidget(self.image_label)
        mid_layout.addLayout(right_col)
        parent_layout.addLayout(mid_layout)

        # 3. Apply Button
        self.apply_flippers_btn = QtWidgets.QPushButton("Apply Configuration")
        self.apply_flippers_btn.clicked.connect(self.apply_visual_commands)
        parent_layout.addWidget(self.apply_flippers_btn)

    def apply_visual_commands(self):
        """Reads all 9 LineEdits and publishes to ROS."""
        try:
            # Helper to safely parse float
            def get_val(line_edit):
                txt = line_edit.text().strip()
                return float(txt) if txt else 0.0

            # 1. Front (Body) Velocity
            f_vel = get_val(self.front_vel_edit)
            twist = Twist()
            twist.linear.x = f_vel
            self.pub_vel.publish(twist)

            # 2. Flippers
            # Front Left
            fl_p = get_val(self.fl_pos)
            fl_v = get_val(self.fl_vel)
            self.pub_fl.publish(Float64(data=fl_p))
            self.pub_fl_vel.publish(Float64(data=fl_v))

            # Front Right
            fr_p = get_val(self.fr_pos)
            fr_v = get_val(self.fr_vel)
            self.pub_fr.publish(Float64(data=fr_p))
            self.pub_fr_vel.publish(Float64(data=fr_v))

            # Rear Left
            rl_p = get_val(self.rl_pos)
            rl_v = get_val(self.rl_vel)
            self.pub_rl.publish(Float64(data=rl_p))
            self.pub_rl_vel.publish(Float64(data=rl_v))

            # Rear Right
            rr_p = get_val(self.rr_pos)
            rr_v = get_val(self.rr_vel)
            self.pub_rr.publish(Float64(data=rr_p))
            self.pub_rr_vel.publish(Float64(data=rr_v))

            print(f"Applied: Front={f_vel}, FL={fl_p}/{fl_v}, FR={fr_p}/{fr_v}, RL={rl_p}/{rl_v}, RR={rr_p}/{rr_v}")

        except ValueError:
            print("Error: Please enter valid numbers in all fields.")

    def joint_state_callback(self, msg):
        now = time.time()
        if now - self.last_joint_state_update < 0.2: # 5 Hz update limit
            return
        self.last_joint_state_update = now

        name_to_index = {name: i for i, name in enumerate(msg.name)}
        
        def update_flipper(pos_LE, vel_LE, joint_name):
            if joint_name in name_to_index:
                idx = name_to_index[joint_name]
                position = msg.position[idx]
                vel = msg.velocity[idx]
                pos_LE.setText(f"{position:.2f}")
                vel_LE.setText(f"{vel:.2f}")

        update_flipper(self.fl_pos_cur, self.fl_vel_cur, 'front_left_flipper_j')
        update_flipper(self.fr_pos_cur, self.fr_vel_cur, 'front_right_flipper_j')
        update_flipper(self.rl_pos_cur, self.rl_vel_cur, 'rear_left_flipper_j')
        update_flipper(self.rr_pos_cur, self.rr_vel_cur, 'rear_right_flipper_j')

    def spin_ros_node(self):
        # Avoid spinning during shutdown or if rclpy has been shut down
        if getattr(self, "shutting_down", False):
            return
        if not rclpy.ok() or self.node is None:
            return
        try:
            rclpy.spin_once(self.node, timeout_sec=0)
        except TypeError as e:
            print(f"Ignoring spin error during shutdown: {e}")
        except Exception as e:
            print(f"Unexpected error in spin_ros_node: {e}")

    # --- Connection ---
    def attempt_connection(self):
        if not self.param_client.wait_for_services(timeout_sec=0.1):
            self.status_label.setStyleSheet("color: orange; font-weight: bold;")
            self.status_label.setText("Status: Searching for Simulation...")
            self.reset_button.setEnabled(False)
            self.camera_button.setEnabled(False)
            return 
        
        future = self.param_client.get_parameters(['robot_name'])
        future.add_done_callback(self.connection_callback)

        req = GetName.Request()
        future1 = self.arena_name_client.call_async(req)
        future1.add_done_callback(self.get_arena_name_callback)

    def connection_callback(self, future):
        try:
            response = future.result()
            
            if hasattr(response, 'values') and len(response.values) >= 1:
                self.robot_name = response.values[0].string_value
                
                # Update UI
                self.robot_name_label.setText(f"Robot: {self.robot_name}")
                self.status_label.setText("Status: Connected")
                self.status_label.setStyleSheet("color: green; font-weight: bold;")
                
                # Enable Buttons
                self.camera_button.setEnabled(True)
                self.reset_button.setEnabled(True)                
            else:
                print("Received incomplete parameter response.")
                self.status_label.setText("Status: Connection failed")
                self.status_label.setStyleSheet("color: red; font-weight: bold;")
                
        except Exception as e:
            print(f"Connection error: {e}")
            self.status_label.setText("Status: Connection failed")
            self.status_label.setStyleSheet("color: red; font-weight: bold;")

    def get_arena_name_callback(self, future):
        try:
            response = future.result()
            self.world_name_label.setText(f"World: {response.name}")
        except Exception as e:
            print(e)

    # --- Services  ---
    def toggle_flw_button(self):
        self.toggle_follow(None)

    def toggle_follow(self,offset=None):
        if self.following:
            self.stop_follow()
        else:
            self.start_follow(offset)

    def start_follow(self,offset=None):
        if offset is None:
            try:
                coords = [float(x.strip()) for x in self.camera_cords.text().split(',')]
            except ValueError:
                print("Invalid coordinates format")
                return

            if not self.set_cam_client.service_is_ready():
                print("Service /set_camera_follow not ready")
                return
        else:
            coords = offset

        req = SetCameraFollow.Request()
        req.robot_name.data = self.robot_name
        req.offset.x, req.offset.y, req.offset.z = coords

        future = self.set_cam_client.call_async(req)
        future.add_done_callback(self.service_response_callback)
        
        self.camera_button.setText("Stop Camera Follow")
        self.following = True

    def stop_follow(self):
        if not self.stop_cam_client.service_is_ready():
            return

        req = SetCameraFollow.Request()
        req.robot_name.data = self.robot_name
        req.offset.x, req.offset.y, req.offset.z = 1.0, 1.0, 1.0

        future = self.stop_cam_client.call_async(req)
        future.add_done_callback(self.service_response_callback)
        
        self.camera_button.setText("Set Camera Follow")
        self.following = False

    def update_offset_if_active(self):
        """Updates camera position live if user hits enter while following."""
        if self.following:
            self.start_follow()

    def reset_robot(self):
        """
        1. Resets flippers to 0.0
        2. Waits 4 seconds (non-blocking)
        3. Resets robot pose
        """
        req = Empty.Request()
        self.reset_client.call_async(req)
        QTimer.singleShot(4000, self._perform_pose_reset)

    def _perform_pose_reset(self):
        if not self.set_pose_client.wait_for_service(timeout_sec=1.0):
            print("Service /set_entity_pose not available")
            return
        try:
            coords = [float(x.strip()) for x in self.reset_position.text().split(',')]
        except ValueError:
            print("Invalid coordinates format")
            return
        roll, pitch, yaw = 0.0, 0.0, 0.0
        if len(coords) == 3:
            x, y, z = coords
        else:
            print("Invalid reset position format")
            return
        # Create Service Request
        req = SetEntityPose.Request()
        req.pose.name = getattr(self, 'robot_name', 'marv')
        req.pose.id = getattr(self, 'robot_id', 0)
        
        req.pose.pose.position.x = x
        req.pose.pose.position.y = y
        req.pose.pose.position.z = z
        req.pose.pose.orientation = self.euler_to_quaternion(roll, pitch, yaw)

        print(f"Resetting robot pose to {x}, {y}, {z}")
        future = self.set_pose_client.call_async(req)
        future.add_done_callback(self.reset_robot_callback)

    def reset_robot_callback(self, future):
        try:
            response = future.result()
            if response.success:
                print("Reset Pose: SUCCESS")
            else:
                print("Reset Pose: FAILED")
        except Exception as e:
            print(f"Reset Pose service call failed: {e}")
            
    def euler_to_quaternion(self, roll, pitch, yaw):
        cy = math.cos(yaw * 0.5)
        sy = math.sin(yaw * 0.5)
        cp = math.cos(pitch * 0.5)
        sp = math.sin(pitch * 0.5)
        cr = math.cos(roll * 0.5)
        sr = math.sin(roll * 0.5)

        q = Quaternion()
        q.w = cr * cp * cy + sr * sp * sy
        q.x = sr * cp * cy - cr * sp * sy
        q.y = cr * sp * cy + sr * cp * sy
        q.z = cr * cp * sy - sr * sp * cy
        return q

    def service_response_callback(self, future):
        """Generic callback to print if a service call succeeded."""
        try:
            response = future.result()
            if hasattr(response, 'success'):
                if response.success:
                    print("Service call SUCCESS")
                else:
                    print("Service call FAILED (Server returned False)")
            else:
                print("Service call finished (No success field in response)")
        except Exception as e:
            print(f"Service call failed: {e}")

    def obstacle_score_callback(self, msg):
        # Final per-obstacle score published as [obstacle_id, score]
        try:
            if hasattr(msg, 'data') and len(msg.data) >= 2:
                obstacle_id = int(msg.data[0])
                score = int(msg.data[1])
                self.score_box.appendPlainText(f"Obstacle id: {obstacle_id}; Score: {score}")
        except Exception as e:
            print(f"Error decoding obstacle_score message: {e}")

    def obstacle_id_callback(self, msg):
        self.obstacle_id = msg.data
        self.obstacle_id_label.setText(f"Current obstacle ID: {self.obstacle_id}")

    def teleop_camera_callback(self, msg):
        if msg.x == 0.0 and msg.y == 0.0 and msg.z == 0.0:
            self.toggle_follow()
        else:
            offset = [msg.x, msg.y, msg.z]
            self.start_follow(offset)

    def closeEvent(self, event):
        # Prevent any further spins and connection attempts
        self.shutting_down = True
        self.connect_timer.stop()
        self.ros_timer.stop()

        # Flush pending Qt events so timers won't fire after stop
        QtWidgets.QApplication.processEvents()

        # Safely destroy node and shutdown rclpy
        try:
            if hasattr(self, "node") and self.node is not None:
                self.node.destroy_node()
        except Exception as e:
            print(f"Error destroying node: {e}")

        try:
            if rclpy.ok():
                rclpy.shutdown()
        except Exception as e:
            print(f"Error shutting down rclpy: {e}")

        event.accept()

if __name__ == "__main__":
    app = QtWidgets.QApplication([])
    widget = MyWidget()
    widget.show()
    
    # Handle Ctrl+C gracefully
    def signal_handler(sig, frame):
        widget.close()
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    
    # Timer to allow signals to be processed
    timer = QtCore.QTimer()
    timer.timeout.connect(lambda: None)
    timer.start(100)
    
    sys.exit(app.exec())