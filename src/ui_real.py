#!/usr/bin/env python3
"""
Real-robot debug UI for monitoring the flipper policy during experiments.

Runs on a remote computer with ROS2 topic access only.
Opens three windows:
  - Main window   : goal control + joint state display
  - Actions window: time-series plots of policy actions and odometry
  - Sensors window: time-series plots of flipper angles and IMU
  - Maps window   : live heightmap image and lidar bird's-eye-view
"""
import sys
import os
import math
import struct
import signal
from collections import deque

_venv_site = os.path.expanduser('~/.venv/lib/python3.12/site-packages')
if _venv_site not in sys.path:
    sys.path.insert(0, _venv_site)

import numpy as np
import rclpy
from rclpy.node import Node

from PySide6 import QtCore, QtWidgets, QtGui
from PySide6.QtCore import QTimer

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt

from std_msgs.msg import Float64, Float32MultiArray
from sensor_msgs.msg import JointState, Imu, PointCloud2, Image as RosImage
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist, PoseStamped

# ─── Constants ────────────────────────────────────────────────────────────────

N_HISTORY = 300       # ~30 s at 10 Hz
PLOT_HZ   = 10        # plot refresh rate
LIDAR_TOPIC = "/policy_heightmap_debug"

# ─── Shared state (updated by ROS callbacks, read by plot timers) ──────────────

class SharedState:
    def __init__(self):
        t0 = 0.0
        mk = lambda: deque([0.0], maxlen=N_HISTORY)
        self.t = deque([0.0], maxlen=N_HISTORY)

        # action debug  [v, w, fl, fr, rl, rr]  or  [tl, tr, tl2, tr2, fl, fr, rl, rr]
        self.action_raw: list[float] = []
        self.action_t   = deque([0.0], maxlen=N_HISTORY)
        self.action_v   = deque([0.0], maxlen=N_HISTORY)   # linear cmd (policy units)
        self.action_w   = deque([0.0], maxlen=N_HISTORY)   # angular cmd
        self.action_fl  = deque([0.0], maxlen=N_HISTORY)
        self.action_fr  = deque([0.0], maxlen=N_HISTORY)
        self.action_rl  = deque([0.0], maxlen=N_HISTORY)
        self.action_rr  = deque([0.0], maxlen=N_HISTORY)
        self.action_dirty = False

        # cmd_vel (final issued command post-scaling)
        self.cmd_t      = deque([0.0], maxlen=N_HISTORY)
        self.cmd_v      = deque([0.0], maxlen=N_HISTORY)
        self.cmd_w      = deque([0.0], maxlen=N_HISTORY)
        self.cmd_dirty  = False

        # odometry
        self.odom_t     = deque([0.0], maxlen=N_HISTORY)
        self.odom_vx    = deque([0.0], maxlen=N_HISTORY)
        self.odom_wz    = deque([0.0], maxlen=N_HISTORY)
        self.odom_x     = deque([0.0], maxlen=N_HISTORY)
        self.odom_y     = deque([0.0], maxlen=N_HISTORY)
        self.odom_qx    = deque([0.0], maxlen=N_HISTORY)
        self.odom_qy    = deque([0.0], maxlen=N_HISTORY)
        self.odom_qz    = deque([0.0], maxlen=N_HISTORY)
        self.odom_qw    = deque([1.0], maxlen=N_HISTORY)
        self.odom_dirty = False
        self.robot_x    = 0.0
        self.robot_y    = 0.0
        self.robot_yaw  = 0.0

        # joint states
        self.joint_t    = deque([0.0], maxlen=N_HISTORY)
        self.joint_fl   = deque([0.0], maxlen=N_HISTORY)
        self.joint_fr   = deque([0.0], maxlen=N_HISTORY)
        self.joint_rl   = deque([0.0], maxlen=N_HISTORY)
        self.joint_rr   = deque([0.0], maxlen=N_HISTORY)
        self.joint_dirty = False

        # imu
        self.imu_t      = deque([0.0], maxlen=N_HISTORY)
        self.imu_roll   = deque([0.0], maxlen=N_HISTORY)
        self.imu_pitch  = deque([0.0], maxlen=N_HISTORY)
        self.imu_ax     = deque([0.0], maxlen=N_HISTORY)
        self.imu_ay     = deque([0.0], maxlen=N_HISTORY)
        self.imu_dirty  = False

        # heightmap (latest mono8 array H×W)
        self.heightmap: np.ndarray | None = None
        self.heightmap_dirty = False

        # lidar (latest x,y,z arrays)
        self.lidar_x: np.ndarray | None = None
        self.lidar_y: np.ndarray | None = None
        self.lidar_z: np.ndarray | None = None
        self.lidar_dirty = False

        # active goal (world frame)
        self.goal_x: float | None = None
        self.goal_y: float | None = None


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _now_sec(node: Node) -> float:
    return node.get_clock().now().nanoseconds * 1e-9


def _quat_to_rpy(x, y, z, w):
    """Return (roll, pitch, yaw) in radians."""
    roll  = math.atan2(2*(w*x + y*z), 1 - 2*(x*x + y*y))
    pitch = math.asin(max(-1.0, min(1.0, 2*(w*y - z*x))))
    yaw   = math.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
    return roll, pitch, yaw


def _make_time_series_axes(fig, nrows, ncols, titles, ylabels=None):
    """Create subplots and return (axes, lines) with pre-created Line2D objects."""
    axes = []
    lines = []
    for i, title in enumerate(titles):
        ax = fig.add_subplot(nrows, ncols, i + 1)
        ax.set_title(title, fontsize=9)
        ax.tick_params(labelsize=7)
        if ylabels:
            ax.set_ylabel(ylabels[i], fontsize=7)
        line, = ax.plot([], [], lw=1.2)
        axes.append(ax)
        lines.append(line)
    fig.tight_layout(pad=1.2)
    return axes, lines


def _update_line(ax, line, ts, ys, window_sec=20.0):
    if len(ts) < 2:
        return
    t = np.array(ts)
    y = np.array(ys)
    t_rel = t - t[-1]   # seconds ago
    mask = t_rel >= -window_sec
    line.set_data(t_rel[mask], y[mask])
    ax.relim()
    ax.autoscale_view()


# ─── ROS subscriber setup ─────────────────────────────────────────────────────

def setup_subscribers(node: Node, state: SharedState):

    def on_action(msg: Float32MultiArray):
        d = msg.data
        if not d:
            return
        t = _now_sec(node)
        state.action_raw = list(d)
        state.action_t.append(t)
        if len(d) >= 6:
            # FTR 6D or last 6 of native 8D
            if len(d) == 8:
                # native: derive v/w from track vels
                tl, tr = d[0], d[1]
                state.action_v.append((tl + tr) / 2.0)
                state.action_w.append((tr - tl) / 0.36)
                state.action_fl.append(d[4])
                state.action_fr.append(d[5])
                state.action_rl.append(d[6])
                state.action_rr.append(d[7])
            else:
                state.action_v.append(d[0])
                state.action_w.append(d[1])
                state.action_fl.append(d[2])
                state.action_fr.append(d[3])
                state.action_rl.append(d[4])
                state.action_rr.append(d[5])
        state.action_dirty = True

    def on_cmd_vel(msg: Twist):
        t = _now_sec(node)
        state.cmd_t.append(t)
        state.cmd_v.append(msg.linear.x)
        state.cmd_w.append(msg.angular.z)
        state.cmd_dirty = True

    def on_odom(msg: Odometry):
        t = _now_sec(node)
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        _, _, yaw = _quat_to_rpy(q.x, q.y, q.z, q.w)
        state.robot_x = x
        state.robot_y = y
        state.robot_yaw = yaw

        # Prefer twist if populated, otherwise derive from successive poses
        vx = msg.twist.twist.linear.x
        wz = msg.twist.twist.angular.z
        if len(state.odom_t) >= 1:
            dt = t - state.odom_t[-1]
            if dt > 1e-3 and (vx == 0.0 and wz == 0.0):
                dx = x - state.odom_x[-1]
                dy = y - state.odom_y[-1]
                prev_yaw = math.atan2(
                    2 * (state.odom_qw[-1] * state.odom_qz[-1] + state.odom_qx[-1] * state.odom_qy[-1]),
                    1 - 2 * (state.odom_qy[-1]**2 + state.odom_qz[-1]**2),
                )
                # Project world-frame displacement to robot-forward speed
                vx = (dx * math.cos(yaw) + dy * math.sin(yaw)) / dt
                dyaw = yaw - prev_yaw
                # Wrap to [-π, π]
                dyaw = (dyaw + math.pi) % (2 * math.pi) - math.pi
                wz = dyaw / dt

        state.odom_t.append(t)
        state.odom_vx.append(vx)
        state.odom_wz.append(wz)
        state.odom_x.append(x)
        state.odom_y.append(y)
        state.odom_qx.append(q.x)
        state.odom_qy.append(q.y)
        state.odom_qz.append(q.z)
        state.odom_qw.append(q.w)
        state.odom_dirty = True

    def on_joint(msg: JointState):
        t = _now_sec(node)
        name_idx = {n: i for i, n in enumerate(msg.name)}
        def get_pos(joint):
            idx = name_idx.get(joint)
            return msg.position[idx] if idx is not None and idx < len(msg.position) else 0.0
        def deg_half(joint):
            return round(math.degrees(get_pos(joint)) * 2) / 2
        state.joint_t.append(t)
        state.joint_fl.append(deg_half("front_left_flipper_j"))
        state.joint_fr.append(deg_half("front_right_flipper_j"))
        state.joint_rl.append(deg_half("rear_left_flipper_j"))
        state.joint_rr.append(deg_half("rear_right_flipper_j"))
        state.joint_dirty = True

    def on_imu(msg: Imu):
        t = _now_sec(node)
        q = msg.orientation
        roll, pitch, _ = _quat_to_rpy(q.x, q.y, q.z, q.w)
        state.imu_t.append(t)
        state.imu_roll.append(round(math.degrees(roll) * 2) / 2)
        state.imu_pitch.append(round(math.degrees(pitch) * 2) / 2)
        state.imu_ax.append(msg.linear_acceleration.x)
        state.imu_ay.append(msg.linear_acceleration.y)
        state.imu_dirty = True

    def on_heightmap_img(msg: RosImage):
        arr = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(msg.height, msg.width)
        state.heightmap = arr.copy()
        state.heightmap_dirty = True

    def on_lidar(msg: PointCloud2):
        # Parse XYZ from PointCloud2 binary data
        fmt = msg.point_step
        # find field offsets for x,y,z
        off = {f.name: f.offset for f in msg.fields}
        xs, ys, zs = [], [], []
        data = bytes(msg.data)
        step = 10  # subsample
        for i in range(0, msg.width * msg.height, step):
            base = i * fmt
            try:
                x = struct.unpack_from('f', data, base + off['x'])[0]
                y = struct.unpack_from('f', data, base + off['y'])[0]
                z = struct.unpack_from('f', data, base + off['z'])[0]
                if math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
                    xs.append(x); ys.append(y); zs.append(z)
            except Exception:
                pass
        state.lidar_x = np.array(xs, dtype=np.float32)
        state.lidar_y = np.array(ys, dtype=np.float32)
        state.lidar_z = np.array(zs, dtype=np.float32)
        state.lidar_dirty = True

    node.create_subscription(Float32MultiArray, "/policy_action_debug", on_action, 10)
    node.create_subscription(Twist,             "/cmd_vel",             on_cmd_vel, 10)
    node.create_subscription(Odometry,          "/ground_truth_odom",  on_odom,    10)
    node.create_subscription(JointState,        "/joint_state",        on_joint,   10)
    node.create_subscription(Imu,               "/imu/data",           on_imu,     10)
    node.create_subscription(RosImage,          "/policy_heightmap_img", on_heightmap_img, 10)
    node.create_subscription(PointCloud2,       LIDAR_TOPIC,           on_lidar,   1)


# ─── Window A: Actions & Odometry ─────────────────────────────────────────────

class ActionsOdomWindow(QtWidgets.QWidget):
    def __init__(self, state: SharedState):
        super().__init__()
        self.state = state
        self.setWindowTitle("Actions & Odometry")
        self.resize(1200, 680)

        fig = Figure(figsize=(12, 6.5), facecolor='#1e1e1e')
        fig.patch.set_facecolor('#1e1e1e')
        canvas = FigureCanvas(fig)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.addWidget(canvas)

        titles = [
            "Policy: linear cmd (raw)",
            "Policy: angular cmd (raw)",
            "Policy: FL & RL flipper cmd",
            "Policy: FR & RR flipper cmd",
            "Odom: linear speed (m/s)",
            "Odom: yaw rate (rad/s)",
        ]
        self._axes = []
        self._lines = []
        self._extra_lines = {}   # for dual-line plots

        for i, title in enumerate(titles):
            ax = fig.add_subplot(3, 2, i + 1)
            ax.set_title(title, fontsize=8, color='white')
            ax.set_facecolor('#2b2b2b')
            ax.tick_params(colors='#aaaaaa', labelsize=7)
            ax.ticklabel_format(useOffset=False, style='plain')
            for spine in ax.spines.values():
                spine.set_edgecolor('#555555')
            line, = ax.plot([], [], lw=1.3, color='#4fc3f7')
            self._axes.append(ax)
            self._lines.append(line)

        # Overlaid cmd_vel on top of raw policy action (rows 0 and 1)
        self._cmd_v_line, = self._axes[0].plot([], [], lw=1.0, color='#ef9a9a', ls='--', label='cmd_vel')
        self._cmd_w_line, = self._axes[1].plot([], [], lw=1.0, color='#ef9a9a', ls='--', label='cmd_vel')
        self._axes[0].legend(fontsize=6, facecolor='#2b2b2b', labelcolor='white')
        self._axes[1].legend(fontsize=6, facecolor='#2b2b2b', labelcolor='white')

        # Dual lines for FL+RL and FR+RR
        self._rl_line, = self._axes[2].plot([], [], lw=1.0, color='#a5d6a7', label='RL')
        self._rr_line, = self._axes[3].plot([], [], lw=1.0, color='#a5d6a7', label='RR')
        self._axes[2].set_prop_cycle(None)
        self._axes[2].lines[0].set_label('FL')
        self._axes[3].lines[0].set_label('FR')
        for ax in self._axes[2:4]:
            ax.legend(fontsize=6, facecolor='#2b2b2b', labelcolor='white')

        fig.tight_layout(pad=1.2)
        self._canvas = canvas

        timer = QTimer(self)
        timer.timeout.connect(self._update)
        timer.start(1000 // PLOT_HZ)

    def _update(self):
        s = self.state
        if not (s.action_dirty or s.cmd_dirty or s.odom_dirty):
            return
        _update_line(self._axes[0], self._lines[0], s.action_t, s.action_v)
        _update_line(self._axes[1], self._lines[1], s.action_t, s.action_w)
        _update_line(self._axes[2], self._lines[2], s.action_t, s.action_fl)
        _update_line(self._axes[2], self._rl_line,  s.action_t, s.action_rl)
        _update_line(self._axes[3], self._lines[3], s.action_t, s.action_fr)
        _update_line(self._axes[3], self._rr_line,  s.action_t, s.action_rr)
        _update_line(self._axes[0], self._cmd_v_line, s.cmd_t, s.cmd_v)
        _update_line(self._axes[1], self._cmd_w_line, s.cmd_t, s.cmd_w)
        _update_line(self._axes[4], self._lines[4], s.odom_t, s.odom_vx)
        _update_line(self._axes[5], self._lines[5], s.odom_t, s.odom_wz)
        self._canvas.draw_idle()
        s.action_dirty = s.cmd_dirty = s.odom_dirty = False


# ─── Window B: Joints & IMU ───────────────────────────────────────────────────

class SensorsWindow(QtWidgets.QWidget):
    def __init__(self, state: SharedState):
        super().__init__()
        self.state = state
        self.setWindowTitle("Joints & IMU")
        self.resize(1200, 480)

        fig = Figure(figsize=(12, 4.5), facecolor='#1e1e1e')
        fig.patch.set_facecolor('#1e1e1e')
        canvas = FigureCanvas(fig)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.addWidget(canvas)

        titles = [
            "FL angle (°)", "FR angle (°)", "RL angle (°)", "RR angle (°)",
            "Roll (°)",      "Pitch (°)",    "Accel X (m/s²)", "Accel Y (m/s²)",
        ]
        colors = ['#80cbc4','#80cbc4','#80cbc4','#80cbc4',
                  '#ce93d8','#ce93d8','#ffcc80','#ffcc80']
        self._axes = []
        self._lines = []
        for i, (title, col) in enumerate(zip(titles, colors)):
            ax = fig.add_subplot(2, 4, i + 1)
            ax.set_title(title, fontsize=8, color='white')
            ax.set_facecolor('#2b2b2b')
            ax.tick_params(colors='#aaaaaa', labelsize=7)
            ax.ticklabel_format(useOffset=False, style='plain')
            for spine in ax.spines.values():
                spine.set_edgecolor('#555555')
            line, = ax.plot([], [], lw=1.2, color=col)
            self._axes.append(ax)
            self._lines.append(line)

        fig.tight_layout(pad=1.2)
        self._canvas = canvas

        timer = QTimer(self)
        timer.timeout.connect(self._update)
        timer.start(1000 // PLOT_HZ)

    def _update(self):
        s = self.state
        if not (s.joint_dirty or s.imu_dirty):
            return
        _update_line(self._axes[0], self._lines[0], s.joint_t, s.joint_fl)
        _update_line(self._axes[1], self._lines[1], s.joint_t, s.joint_fr)
        _update_line(self._axes[2], self._lines[2], s.joint_t, s.joint_rl)
        _update_line(self._axes[3], self._lines[3], s.joint_t, s.joint_rr)
        _update_line(self._axes[4], self._lines[4], s.imu_t, s.imu_roll)
        _update_line(self._axes[5], self._lines[5], s.imu_t, s.imu_pitch)
        _update_line(self._axes[6], self._lines[6], s.imu_t, s.imu_ax)
        _update_line(self._axes[7], self._lines[7], s.imu_t, s.imu_ay)
        self._canvas.draw_idle()
        s.joint_dirty = s.imu_dirty = False


# ─── Window C: Heightmap & Lidar ──────────────────────────────────────────────

class MapsWindow(QtWidgets.QWidget):
    def __init__(self, state: SharedState):
        super().__init__()
        self.state = state
        self.setWindowTitle("Heightmap & Lidar BEV")
        self.resize(900, 480)

        fig = Figure(figsize=(9, 4.5), facecolor='#1e1e1e')
        fig.patch.set_facecolor('#1e1e1e')
        canvas = FigureCanvas(fig)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.addWidget(canvas)

        # Heightmap subplot
        self._ax_hm = fig.add_subplot(1, 2, 1)
        self._ax_hm.set_title("Policy heightmap (45×21)", fontsize=9, color='white')
        self._ax_hm.set_facecolor('#2b2b2b')
        self._ax_hm.tick_params(colors='#aaaaaa', labelsize=7)
        placeholder = np.zeros((45, 21), dtype=np.uint8)
        self._hm_img = self._ax_hm.imshow(placeholder, cmap='viridis', vmin=0, vmax=255,
                                           origin='upper', aspect='auto')
        fig.colorbar(self._hm_img, ax=self._ax_hm, fraction=0.046, pad=0.04)

        # Heightmap 3D pointcloud subplot
        self._ax_lid = fig.add_subplot(1, 2, 2, projection='3d')
        self._ax_lid.set_title("Heightmap pointcloud (3D)", fontsize=9, color='white')
        self._ax_lid.set_facecolor('#1a1a2e')
        self._ax_lid.tick_params(colors='#aaaaaa', labelsize=6)
        self._ax_lid.set_xlabel('X (m)', color='#aaaaaa', fontsize=7, labelpad=2)
        self._ax_lid.set_ylabel('Y (m)', color='#aaaaaa', fontsize=7, labelpad=2)
        self._ax_lid.set_zlabel('Z (m)', color='#aaaaaa', fontsize=7, labelpad=2)
        self._ax_lid.view_init(elev=30, azim=-60)

        fig.tight_layout(pad=1.5)
        self._canvas = canvas
        self._fig = fig

        timer = QTimer(self)
        timer.timeout.connect(self._update)
        timer.start(200)  # 5 Hz is enough for maps

    def _update(self):
        s = self.state
        updated = False

        if s.heightmap_dirty and s.heightmap is not None:
            self._hm_img.set_data(s.heightmap)
            self._ax_hm.set_title(f"Policy heightmap {s.heightmap.shape}", fontsize=9, color='white')
            s.heightmap_dirty = False
            updated = True

        if s.lidar_dirty and s.lidar_x is not None and len(s.lidar_x) > 0:
            x, y, z = s.lidar_x, s.lidar_y, s.lidar_z
            elev, azim = self._ax_lid.elev, self._ax_lid.azim  # preserve camera angle
            self._ax_lid.cla()
            self._ax_lid.scatter(x, y, z, c=z, cmap='viridis', s=4, linewidths=0)
            self._ax_lid.set_title("Heightmap pointcloud (3D)", fontsize=9, color='white')
            self._ax_lid.set_xlabel('X (m)', color='#aaaaaa', fontsize=7, labelpad=2)
            self._ax_lid.set_ylabel('Y (m)', color='#aaaaaa', fontsize=7, labelpad=2)
            self._ax_lid.set_zlabel('Z (m)', color='#aaaaaa', fontsize=7, labelpad=2)
            self._ax_lid.tick_params(colors='#aaaaaa', labelsize=6)
            self._ax_lid.view_init(elev=elev, azim=azim)
            s.lidar_dirty = False
            updated = True

        if updated:
            self._canvas.draw_idle()


# ─── Main Window: Goal control + joint state display ──────────────────────────

class MainWindow(QtWidgets.QWidget):
    def __init__(self, node: Node, state: SharedState):
        super().__init__()
        self.node = node
        self.state = state
        self.setWindowTitle("Policy Control — Real Robot")
        self.resize(500, 380)

        self._goal_pub = node.create_publisher(PoseStamped, '/goal_pose', 1)
        self._reset_goal_pub = node.create_publisher(PoseStamped, '/goal_reset', 1)
        self._active_goal: tuple[float, float] | None = None
        # Republish active goal at 1 Hz so late-joining subscribers (e.g. policy node) receive it
        self._goal_republish_timer = node.create_timer(1.0, self._republish_goal)

        layout = QtWidgets.QVBoxLayout(self)

        # ── Goal control ──────────────────────────────────────────────────────
        goal_group = QtWidgets.QGroupBox("Goal Control (robot-relative frame)")
        goal_layout = QtWidgets.QGridLayout(goal_group)

        goal_layout.addWidget(QtWidgets.QLabel("X — forward (m):"), 0, 0)
        self._goal_x_edit = QtWidgets.QLineEdit("2.0")
        self._goal_x_edit.setFixedWidth(80)
        goal_layout.addWidget(self._goal_x_edit, 0, 1)

        goal_layout.addWidget(QtWidgets.QLabel("Y — left (+) / right (−) (m):"), 1, 0)
        self._goal_y_edit = QtWidgets.QLineEdit("0.0")
        self._goal_y_edit.setFixedWidth(80)
        goal_layout.addWidget(self._goal_y_edit, 1, 1)

        btn_row = QtWidgets.QHBoxLayout()
        self._send_btn = QtWidgets.QPushButton("Send Goal")
        self._send_btn.setStyleSheet("background-color: #2e7d32; color: white; font-weight: bold;")
        self._send_btn.clicked.connect(self._send_goal)
        btn_row.addWidget(self._send_btn)

        self._stop_btn = QtWidgets.QPushButton("Stop / Reset")
        self._stop_btn.setStyleSheet("background-color: #c62828; color: white; font-weight: bold;")
        self._stop_btn.clicked.connect(self._reset_goal)
        btn_row.addWidget(self._stop_btn)
        goal_layout.addLayout(btn_row, 2, 0, 1, 2)

        self._goal_status = QtWidgets.QLabel("No goal set")
        self._goal_status.setStyleSheet("color: #aaaaaa;")
        goal_layout.addWidget(self._goal_status, 3, 0, 1, 2)

        layout.addWidget(goal_group)

        # ── Flipper joint state display ───────────────────────────────────────
        joint_group = QtWidgets.QGroupBox("Flipper Joint Angles (°)")
        joint_layout = QtWidgets.QGridLayout(joint_group)

        self._jlabels = {}
        for col, (key, label) in enumerate([("fl","FL"), ("fr","FR"), ("rl","RL"), ("rr","RR")]):
            joint_layout.addWidget(QtWidgets.QLabel(label), 0, col, alignment=QtCore.Qt.AlignCenter)
            lbl = QtWidgets.QLineEdit("—")
            lbl.setReadOnly(True)
            lbl.setAlignment(QtCore.Qt.AlignCenter)
            lbl.setFixedWidth(70)
            joint_layout.addWidget(lbl, 1, col)
            self._jlabels[key] = lbl

        layout.addWidget(joint_group)

        # ── Odom / IMU status ─────────────────────────────────────────────────
        state_group = QtWidgets.QGroupBox("State")
        state_layout = QtWidgets.QGridLayout(state_group)
        self._lbl_vx   = self._make_status_label(state_layout, "Lin vel (m/s):", 0)
        self._lbl_wz   = self._make_status_label(state_layout, "Ang vel (rad/s):", 1)
        self._lbl_roll = self._make_status_label(state_layout, "Roll (°):", 2)
        self._lbl_pitch= self._make_status_label(state_layout, "Pitch (°):", 3)
        layout.addWidget(state_group)

        # ── Update timer ──────────────────────────────────────────────────────
        self._ui_timer = QTimer(self)
        self._ui_timer.timeout.connect(self._update_ui)
        self._ui_timer.start(100)

    def _make_status_label(self, grid, text, row):
        grid.addWidget(QtWidgets.QLabel(text), row, 0)
        lbl = QtWidgets.QLabel("—")
        lbl.setStyleSheet("color: #80cbc4;")
        grid.addWidget(lbl, row, 1)
        return lbl

    def _send_goal(self):
        try:
            dx = float(self._goal_x_edit.text())
            dy = float(self._goal_y_edit.text())
        except ValueError:
            self._goal_status.setText("Invalid input — enter numbers.")
            return

        rx, ry, yaw = self.state.robot_x, self.state.robot_y, self.state.robot_yaw
        gx = rx + dx * math.cos(yaw) - dy * math.sin(yaw)
        gy = ry + dx * math.sin(yaw) + dy * math.cos(yaw)

        msg = PoseStamped()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.header.frame_id = "map"
        msg.pose.position.x = gx
        msg.pose.position.y = gy
        msg.pose.orientation.w = 1.0
        self._goal_pub.publish(msg)
        self._active_goal = (gx, gy)
        self.state.goal_x = gx
        self.state.goal_y = gy
        self._goal_status.setText(f"Goal sent → world ({gx:.2f}, {gy:.2f}) m")
        self._goal_status.setStyleSheet("color: #a5d6a7;")

    def _republish_goal(self):
        if self._active_goal is None:
            return
        gx, gy = self._active_goal
        msg = PoseStamped()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.header.frame_id = "map"
        msg.pose.position.x = gx
        msg.pose.position.y = gy
        msg.pose.orientation.w = 1.0
        self._goal_pub.publish(msg)

    def _reset_goal(self):
        msg = PoseStamped()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.header.frame_id = "map"
        msg.pose.orientation.w = 1.0
        self._reset_goal_pub.publish(msg)
        self._active_goal = None
        self.state.goal_x = None
        self.state.goal_y = None
        self._goal_status.setText("Goal reset.")
        self._goal_status.setStyleSheet("color: #aaaaaa;")

    def _update_ui(self):
        s = self.state

        # Joint angles
        if s.joint_dirty:
            def fmt(q): return f"{q[-1]:.1f}°" if len(q) else "—"
            self._jlabels["fl"].setText(fmt(s.joint_fl))
            self._jlabels["fr"].setText(fmt(s.joint_fr))
            self._jlabels["rl"].setText(fmt(s.joint_rl))
            self._jlabels["rr"].setText(fmt(s.joint_rr))

        # State labels
        if s.odom_dirty and len(s.odom_vx):
            self._lbl_vx.setText(f"{s.odom_vx[-1]:.3f}")
            self._lbl_wz.setText(f"{s.odom_wz[-1]:.3f}")

        if s.imu_dirty and len(s.imu_roll):
            self._lbl_roll.setText(f"{s.imu_roll[-1]:.1f}°")
            self._lbl_pitch.setText(f"{s.imu_pitch[-1]:.1f}°")

        # Goal distance
        if self._active_goal and len(s.odom_x):
            gx, gy = self._active_goal
            dist = math.sqrt((gx - s.robot_x)**2 + (gy - s.robot_y)**2)
            self._goal_status.setText(
                f"Goal → world ({gx:.2f}, {gy:.2f}) m  |  dist: {dist:.2f} m"
            )


# ─── Entry point ──────────────────────────────────────────────────────────────

def main():
    if not rclpy.ok():
        rclpy.init()

    app = QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")

    # Dark palette
    palette = QtGui.QPalette()
    palette.setColor(QtGui.QPalette.Window,          QtGui.QColor(30, 30, 30))
    palette.setColor(QtGui.QPalette.WindowText,      QtGui.QColor(220, 220, 220))
    palette.setColor(QtGui.QPalette.Base,            QtGui.QColor(45, 45, 45))
    palette.setColor(QtGui.QPalette.AlternateBase,   QtGui.QColor(53, 53, 53))
    palette.setColor(QtGui.QPalette.ToolTipBase,     QtGui.QColor(0, 0, 0))
    palette.setColor(QtGui.QPalette.ToolTipText,     QtGui.QColor(220, 220, 220))
    palette.setColor(QtGui.QPalette.Text,            QtGui.QColor(220, 220, 220))
    palette.setColor(QtGui.QPalette.Button,          QtGui.QColor(53, 53, 53))
    palette.setColor(QtGui.QPalette.ButtonText,      QtGui.QColor(220, 220, 220))
    palette.setColor(QtGui.QPalette.Highlight,       QtGui.QColor(42, 130, 218))
    palette.setColor(QtGui.QPalette.HighlightedText, QtGui.QColor(0, 0, 0))
    app.setPalette(palette)

    node = rclpy.create_node('debug_ui_node')
    state = SharedState()
    setup_subscribers(node, state)

    # Create windows
    w_main    = MainWindow(node, state)
    w_actions = ActionsOdomWindow(state)
    w_sensors = SensorsWindow(state)
    w_maps    = MapsWindow(state)

    # Tile windows
    w_main.move(0,   0);    w_main.show()
    w_actions.move(510, 0); w_actions.show()
    w_sensors.move(510, 720); w_sensors.show()
    w_maps.move(0,   400);  w_maps.show()

    # ROS spinner
    ros_timer = QTimer()
    ros_timer.timeout.connect(lambda: rclpy.spin_once(node, timeout_sec=0.0))
    ros_timer.start(10)

    signal.signal(signal.SIGINT, signal.SIG_DFL)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
