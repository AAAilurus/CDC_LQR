#!/usr/bin/env python3

"""
Gazebo wrapper for the USC Crazyflie controller with an LQR outer loop.

Controller structure:
    LQR altitude/position outer loop
        -> desired thrust and attitude setpoint
        -> USC attitude PID
        -> USC rate PID
        -> motor mixer
        -> Gazebo motor speeds

The current stable takeoff-hover-landing experiment uses the vertical LQR
channel for altitude tracking. Roll and pitch commands are kept near zero
inside the LQR position controller for this vertical-flight demonstration.
"""

import argparse
import csv
import math
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node

import gz.transport13 as gz_transport
import gz.msgs10.actuators_pb2 as actuators_pb2


USC_PYTHON_DIR = __import__("os").environ.get("USC_PYTHON_DIR", "/root/usc_lqr_gazebo_test/usc_code/sala4_crazyflie/cflib_python")
if USC_PYTHON_DIR not in sys.path:
    sys.path.insert(0, USC_PYTHON_DIR)

from controller.controller_lqr_position import ControllerPID
from controller.controller_types import (
    AccData,
    Attitude,
    AttitudeRate,
    Axis3f,
    Control,
    GyroData,
    Position,
    SensorData,
    Setpoint,
    SetpointMode,
    StabMode,
    State,
    Velocity,
)


MIX_LIMIT = 450.0
PWM_MIN = 0.0
PWM_MAX = 65535.0
MOTOR_MIN = 0.0
MOTOR_MAX = 2618.0


def limit(value, lower, upper):
    return max(lower, min(upper, value))


def quat_to_euler_rad(qx, qy, qz, qw):
    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (qw * qy - qz * qx)
    if abs(sinp) >= 1.0:
        pitch = math.copysign(math.pi / 2.0, sinp)
    else:
        pitch = math.asin(sinp)

    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = math.atan2(siny_cosp, cosy_cosp)

    return roll, pitch, yaw




def load_lqr_gain(k_file: str) -> np.ndarray:
    """Load and validate a 3x6 LQR gain matrix."""
    if not k_file:
        raise ValueError("--k-file is required")

    path = Path(k_file).expanduser().resolve()

    if not path.is_file():
        raise FileNotFoundError(f"LQR gain file not found: {path}")

    try:
        K = np.loadtxt(path, delimiter=",")
    except ValueError:
        # Saved files contain the header:
        # k1,k2,k3,k4,k5,k6
        K = np.loadtxt(path, delimiter=",", skiprows=1)

    K = np.asarray(K, dtype=float)

    if K.shape != (3, 6):
        raise ValueError(
            f"Expected LQR gain shape (3, 6), got {K.shape} from {path}"
        )

    if not np.all(np.isfinite(K)):
        raise ValueError(f"LQR gain contains NaN or Inf: {path}")

    return K


def install_lqr_gain(controller, K: np.ndarray) -> str:
    """
    Install K into the existing USC position-controller object.

    The helper supports common attribute/method names and also detects an
    existing 3x6 NumPy gain matrix automatically.
    """
    position_controller = getattr(controller, "position_controller", None)

    if position_controller is None:
        raise RuntimeError(
            "controller.position_controller is None after controller.init()"
        )

    # Preferred public setter, when available.
    for method_name in ("set_gain", "set_k", "set_K", "set_lqr_gain"):
        method = getattr(position_controller, method_name, None)
        if callable(method):
            method(K.copy())
            return f"{type(position_controller).__name__}.{method_name}()"

    # Common gain attribute names.
    for attr_name in (
        "K",
        "k",
        "K_lqr",
        "lqr_K",
        "gain",
        "gain_matrix",
        "lqr_gain",
    ):
        if hasattr(position_controller, attr_name):
            setattr(position_controller, attr_name, K.copy())
            return f"{type(position_controller).__name__}.{attr_name}"

    # Last-resort automatic detection of an existing 3x6 ndarray.
    candidates = []
    for attr_name, value in vars(position_controller).items():
        if isinstance(value, np.ndarray) and value.shape == (3, 6):
            candidates.append(attr_name)

    if len(candidates) == 1:
        attr_name = candidates[0]
        setattr(position_controller, attr_name, K.copy())
        return f"{type(position_controller).__name__}.{attr_name}"

    available = sorted(vars(position_controller).keys())

    raise RuntimeError(
        "Could not find where the position controller stores its LQR gain. "
        f"3x6 ndarray candidates={candidates}; available attributes={available}"
    )


class USCLQRPositionGazebo(Node):
    def __init__(self, args):
        super().__init__(
            f"usc_lqr_position_gazebo_{args.namespace.strip('/').replace('/', '_')}"
        )

        self.namespace = args.namespace.strip('/')
        self.target_x = args.x
        self.target_y = args.y
        self.target_z = args.z
        self.target_yaw_deg = args.yaw_deg

        self.takeoff_time = args.takeoff_seconds
        self.hover_time = args.hover_seconds
        self.land_time = args.land_seconds
        self.land_z = args.land_z

        self.start_time = time.time()
        self.last_print_time = 0.0
        self.log_path = Path(args.log_file)
        self.log_data = []

        self.controller = ControllerPID()
        self.controller.init()

        if not args.k_file:
            raise ValueError("--k-file is required for the dual LQR experiment")

        self.K_loaded = load_lqr_gain(args.k_file)
        gain_target = install_lqr_gain(self.controller, self.K_loaded)

        self.get_logger().info(
            f"Loaded LQR gain from: {Path(args.k_file).expanduser().resolve()}"
        )
        self.get_logger().info(
            f"Installed LQR gain into: {gain_target}"
        )
        self.get_logger().info(
            "K used by this vehicle:\n"
            + np.array2string(
                self.K_loaded,
                precision=6,
                suppress_small=True,
            )
        )

        self.control = Control()
        self.state = State(
            attitude=Attitude(),
            position=Position(),
            velocity=Velocity(),
            acc=Axis3f(),
        )
        self.sensors = SensorData(
            gyro=GyroData(),
            acc=AccData(),
        )
        self.setpoint = Setpoint()
        self.stabilizer_step = 0

        self.control_dt = args.control_dt

        self.pwm_hover = args.pwm_hover
        self.omega_hover = args.omega_hover
        self.pwm_to_omega = args.pwm_to_omega

        self.gz_node = gz_transport.Node()
        self.motor_pub = self.gz_node.advertise(
            f"/{self.namespace}/command/motor_speed",
            actuators_pb2.Actuators,
        )

        self.create_subscription(Odometry, f"/{self.namespace}/odom", self.odom_callback, 10)
        self.timer = self.create_timer(self.control_dt, self.control_loop)

        self.get_logger().info("========== USC LQR POSITION GAZEBO ==========")
        self.get_logger().info("controller = LQR outer loop + USC attitude/rate PID")
        self.get_logger().info("reference = cubic smoothstep takeoff, hover, and landing")
        self.get_logger().info(f"target = ({self.target_x:.2f}, {self.target_y:.2f}, {self.target_z:.2f})")
        self.get_logger().info(f"times = takeoff {self.takeoff_time:.1f}s, hover {self.hover_time:.1f}s, land {self.land_time:.1f}s")
        self.get_logger().info("mixer = ERAU-style /2 scaling + common reduction cap")
        self.get_logger().info(f"pwm_hover = {self.pwm_hover:.1f}")
        self.get_logger().info(f"omega_hover = {self.omega_hover:.1f}")
        self.get_logger().info(f"pwm_to_omega = {self.pwm_to_omega:.4f}")
        self.get_logger().info("=============================================")

    def odom_callback(self, msg):
        self.state.position.x = msg.pose.pose.position.x
        self.state.position.y = msg.pose.pose.position.y
        self.state.position.z = msg.pose.pose.position.z

        self.state.velocity.x = msg.twist.twist.linear.x
        self.state.velocity.y = msg.twist.twist.linear.y
        self.state.velocity.z = msg.twist.twist.linear.z

        qx = msg.pose.pose.orientation.x
        qy = msg.pose.pose.orientation.y
        qz = msg.pose.pose.orientation.z
        qw = msg.pose.pose.orientation.w

        roll, pitch, yaw = quat_to_euler_rad(qx, qy, qz, qw)

        self.state.attitude.roll = math.degrees(roll)
        self.state.attitude.pitch = -math.degrees(pitch)  # CF convention: pitch is negated
        self.state.attitude.yaw = math.degrees(yaw)

        self.sensors.gyro.x = math.degrees(msg.twist.twist.angular.x)
        self.sensors.gyro.y = math.degrees(msg.twist.twist.angular.y)
        self.sensors.gyro.z = math.degrees(msg.twist.twist.angular.z)

        self.sensors.acc.x = 0.0
        self.sensors.acc.y = 0.0
        self.sensors.acc.z = 1.0

    @staticmethod
    def smoothstep(s):
        s = limit(s, 0.0, 1.0)
        return s * s * (3.0 - 2.0 * s)

    @staticmethod
    def smoothstep_dot(s):
        s = limit(s, 0.0, 1.0)
        return 6.0 * s * (1.0 - s)

    def reference(self, elapsed):
        """
        Smooth takeoff -> constant hover -> smooth landing.

        World-coordinate horizontal targets remain fixed:
            leader   typically uses x=0
            follower typically uses x=1

        The altitude reference follows a cubic smoothstep trajectory with
        continuous position and zero endpoint velocity.
        """
        takeoff_end = self.takeoff_time
        hover_end = takeoff_end + self.hover_time
        land_end = hover_end + self.land_time

        x_ref = self.target_x
        y_ref = self.target_y

        vx_ref = 0.0
        vy_ref = 0.0
        vz_ref = 0.0

        start_z = self.land_z
        target_z = self.target_z

        if elapsed < takeoff_end:
            # Smooth ascent from start_z to target_z.
            duration = max(self.takeoff_time, 1e-6)
            s = elapsed / duration

            h = self.smoothstep(s)
            h_dot = self.smoothstep_dot(s) / duration

            z_ref = start_z + (target_z - start_z) * h
            vz_ref = (target_z - start_z) * h_dot

        elif elapsed < hover_end:
            # Constant hover.
            z_ref = target_z
            vz_ref = 0.0

        elif elapsed < land_end:
            # Smooth descent from target_z to land_z.
            duration = max(self.land_time, 1e-6)
            s = (elapsed - hover_end) / duration

            h = self.smoothstep(s)
            h_dot = self.smoothstep_dot(s) / duration

            z_ref = target_z + (self.land_z - target_z) * h
            vz_ref = (self.land_z - target_z) * h_dot

        else:
            z_ref = self.land_z
            vz_ref = 0.0

        return {
            "x": x_ref,
            "y": y_ref,
            "z": z_ref,
            "yaw": self.target_yaw_deg,
            "vx": vx_ref,
            "vy": vy_ref,
            "vz": vz_ref,
        }

    def update_setpoint(self, ref):
        self.setpoint.position = Position(x=ref["x"], y=ref["y"], z=ref["z"])
        self.setpoint.velocity = Velocity(x=ref["vx"], y=ref["vy"], z=ref["vz"])
        self.setpoint.attitude = Attitude(roll=0.0, pitch=0.0, yaw=ref["yaw"])
        self.setpoint.attitude_rate = AttitudeRate(roll=0.0, pitch=0.0, yaw=0.0)
        self.setpoint.velocity_body = False

        self.setpoint.mode = SetpointMode()
        self.setpoint.mode.x = StabMode.MODE_ABS
        self.setpoint.mode.y = StabMode.MODE_ABS
        self.setpoint.mode.z = StabMode.MODE_ABS
        self.setpoint.mode.roll = StabMode.MODE_ABS
        self.setpoint.mode.pitch = StabMode.MODE_ABS
        self.setpoint.mode.yaw = StabMode.MODE_ABS

    def apply_attitude_safety_gate(self, thrust):
        return thrust

    def usc_control_to_pwm(self):
        thrust = float(getattr(self.control, "thrust", 0.0))
        roll = float(getattr(self.control, "roll", 0.0))
        pitch = float(getattr(self.control, "pitch", 0.0))
        yaw = float(getattr(self.control, "yaw", 0.0))

        thrust = self.apply_attitude_safety_gate(thrust)

        r = roll / 2.0
        p = pitch / 2.0
        y = yaw

        raw = [
            thrust - r + p + y,
            thrust - r - p - y,
            thrust + r - p + y,
            thrust + r + p - y,
        ]

        reduction = max(0.0, max(raw) - PWM_MAX)
        idle = 7000.0

        pwm = [
            max(idle, raw[0] - reduction),
            max(idle, raw[1] - reduction),
            max(idle, raw[2] - reduction),
            max(idle, raw[3] - reduction),
        ]

        return [limit(float(value), 0.0, PWM_MAX) for value in pwm]

    def pwm_to_motor_speed(self, pwm):
        omega = []

        for value in pwm:
            w = self.omega_hover + (float(value) - self.pwm_hover) * self.pwm_to_omega
            omega.append(limit(w, MOTOR_MIN, MOTOR_MAX))

        return omega

    def publish_motors(self, omega):
        msg = actuators_pb2.Actuators()

        for w in omega:
            msg.velocity.append(float(w))

        self.motor_pub.publish(msg)

    def stop_motors(self):
        self.publish_motors(np.zeros(4))

    def log_sample(self, elapsed, ref, pwm, omega):
        self.log_data.append({
            "time": elapsed,
            "x": self.state.position.x,
            "y": self.state.position.y,
            "z": self.state.position.z,
            "vx": self.state.velocity.x,
            "vy": self.state.velocity.y,
            "vz": self.state.velocity.z,
            "roll_deg": self.state.attitude.roll,
            "pitch_deg": self.state.attitude.pitch,
            "yaw_deg": self.state.attitude.yaw,
            "x_ref": ref["x"],
            "y_ref": ref["y"],
            "z_ref": ref["z"],
            "yaw_ref": ref["yaw"],
            "vx_ref": ref["vx"],
            "vy_ref": ref["vy"],
            "vz_ref": ref["vz"],
            "err_x": self.state.position.x - ref["x"],
            "err_y": self.state.position.y - ref["y"],
            "err_z": self.state.position.z - ref["z"],
            "control_thrust": self.control.thrust,
            "control_roll": self.control.roll,
            "control_pitch": self.control.pitch,
            "control_yaw": self.control.yaw,
            "pwm_1": pwm[0],
            "pwm_2": pwm[1],
            "pwm_3": pwm[2],
            "pwm_4": pwm[3],
            "omega_1": omega[0],
            "omega_2": omega[1],
            "omega_3": omega[2],
            "omega_4": omega[3],
        })

    def save_log(self):
        if not self.log_data:
            return

        keys = list(self.log_data[0].keys())

        with open(self.log_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(self.log_data)

        self.get_logger().info(f"Saved log: {self.log_path}")

    def control_loop(self):
        elapsed = time.time() - self.start_time
        total_time = self.takeoff_time + self.hover_time + self.land_time + 1.0
        if elapsed > total_time:
            self.stop_motors()
            self.save_log()
            self.get_logger().info("Done. Sent zero motor speeds.")
            rclpy.shutdown()
            return

        ref = self.reference(elapsed)
        self.update_setpoint(ref)

        self.controller.controller_pid(
            self.control,
            self.setpoint,
            self.sensors,
            self.state,
            self.stabilizer_step,
        )
        self.stabilizer_step += 1

        pwm = self.usc_control_to_pwm()
        omega = self.pwm_to_motor_speed(pwm)

        self.publish_motors(omega)
        self.log_sample(elapsed, ref, pwm, omega)

        if elapsed - self.last_print_time > 0.25:
            self.last_print_time = elapsed
            self.get_logger().info(
                f"t={elapsed:4.1f} "
                f"z={self.state.position.z:5.2f} "
                f"z_ref={ref['z']:4.2f} "
                f"err_z={self.state.position.z - ref['z']: .2f} "
                f"thrust={self.control.thrust:7.1f} "
                f"lqr_u=({self.controller.position_controller.last_roll_cmd_rad if self.controller.position_controller is not None else 0.0: .4f},"
                f"{self.controller.position_controller.last_pitch_cmd_rad if self.controller.position_controller is not None else 0.0: .4f},"
                f"{self.controller.position_controller.last_az_cmd if self.controller.position_controller is not None else 0.0: .3f}) "
                f"ctrl_rpy=({self.control.roll: .1f},"
                f"{self.control.pitch: .1f},"
                f"{self.control.yaw: .1f}) "
                f"rpy=({self.state.attitude.roll: .1f},"
                f"{self.state.attitude.pitch: .1f},"
                f"{self.state.attitude.yaw: .1f}) "
                f"omega=({omega[0]:.1f},{omega[1]:.1f},{omega[2]:.1f},{omega[3]:.1f})"
            )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--x", type=float, default=0.0)
    parser.add_argument("--y", type=float, default=0.0)
    parser.add_argument("--z", type=float, default=1.0)
    parser.add_argument("--yaw-deg", type=float, default=0.0)

    parser.add_argument("--takeoff-seconds", type=float, default=10.0)
    parser.add_argument("--hover-seconds", type=float, default=8.0)
    parser.add_argument("--land-seconds", type=float, default=8.0)
    parser.add_argument("--land-z", type=float, default=0.0)

    parser.add_argument("--control-dt", type=float, default=0.002)
    parser.add_argument("--pwm-hover", type=float, default=35000.0)
    parser.add_argument("--omega-hover", type=float, default=2321.5)
    parser.add_argument("--pwm-to-omega", type=float, default=0.020)
    parser.add_argument("--log-file", type=str, default="usc_lqr_position_gazebo_log.csv")

    parser.add_argument("--namespace", type=str, default="crazyflie")
    parser.add_argument("--k-file", type=str, required=True, help="CSV containing the 3x6 LQR gain matrix")
    args = parser.parse_args()

    rclpy.init()
    node = USCLQRPositionGazebo(args)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.stop_motors()
        node.save_log()
        print("KeyboardInterrupt: motors stopped.")
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
