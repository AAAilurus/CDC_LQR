#!/usr/bin/env python3

import os
import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import rclpy

# Reuse EXACTLY the same Gazebo controller/mixer/motor path
# used by test_leader_k.py.
from test_leader_k import USCLQRPositionGazebo

from controller.controller_types import (
    ATTITUDE_RATE,
    POSITION_RATE,
    rate_do_execute,
)

# ------------- random-waypoint reference (enable with --random-ref) -------------
RW_ENABLE = False     # off unless --random-ref is given
RW_XY = 0.15          # waypoint spread in x and y [m]
RW_Z = 0.15           # waypoint spread in z [m]
RW_DWELL = 1.5        # seconds held at each waypoint
_rw_rng = None
_rw_index = -1
_rw_point = (0.0, 0.0, 0.0)
RW_MODE = "uniform"   # "uniform": U(-rw, +rw) (old)   "gauss": N(0, rw^2), rw = sigma
RW_TRUNC = 2.5        # gauss only: redraw if |offset| > RW_TRUNC*sigma (safety box)
RW_VZ = 0.0           # > 0: vertical reference speed per hop, v ~ N(0, RW_VZ^2) (MATLAB-style Sigma0 shape)


def _trunc_normal(sigma):
    """Gaussian offset, redrawn (not clipped) outside +-RW_TRUNC*sigma."""
    while True:
        v = float(_rw_rng.normal(0.0, sigma))
        if abs(v) <= RW_TRUNC * sigma:
            return v


def rw_offset(elapsed):
    """Reference offset, redrawn every RW_DWELL seconds of RAW elapsed time."""
    global _rw_index, _rw_point
    k = int(elapsed / RW_DWELL)
    if k != _rw_index:
        _rw_index = k
        if RW_MODE == "gauss":
            _rw_point = (_trunc_normal(RW_XY), _trunc_normal(RW_XY), _trunc_normal(RW_Z))
        else:
            _rw_point = (float(_rw_rng.uniform(-RW_XY, RW_XY)),
                         float(_rw_rng.uniform(-RW_XY, RW_XY)),
                         float(_rw_rng.uniform(-RW_Z, RW_Z)))
        print(f"[RANDOM REF] t={elapsed:6.2f} s  offset = "
              f"({_rw_point[0]:+.3f}, {_rw_point[1]:+.3f}, {_rw_point[2]:+.3f}) m",
              flush=True)
    return _rw_point



TRAIN_SECONDS = 21.0
OUTER_DT = 0.01          # same hardware LQR sampling time
OUTER_RATE_HZ = 100.0


class GazeboIRLHover21(USCLQRPositionGazebo):

    def __init__(self, args):

        # ------------------------------------------------------
        # Determine timer dt so the EXISTING controller scheduler
        # executes POSITION_RATE at 100 Hz.
        # ------------------------------------------------------
        test_steps = 10000

        position_fraction = np.mean([
            1.0 if rate_do_execute(POSITION_RATE, k) else 0.0
            for k in range(test_steps)
        ])

        if position_fraction <= 0.0:
            raise RuntimeError(
                "Could not determine position-controller update rate."
            )

        if args.control_dt is None:
            args.control_dt = position_fraction / OUTER_RATE_HZ

        args.hover_seconds = TRAIN_SECONDS

        super().__init__(args)

        self.training_path = Path(args.training_csv)
        self.training_rows = []
        self.training_saved = False

        # ------------------------------------------------------
        # SAME HARDWARE IRL EXCITATION
        # ------------------------------------------------------

        self.irl_excitation_time = 0.0

        self.eta_roll_scale_rad = math.radians(
            args.eta_roll_deg
        )

        self.eta_pitch_scale_rad = math.radians(
            args.eta_pitch_deg
        )

        # Current model input is delta_T [N].
        #
        # Hardware equivalent of the original 0.10 m/s^2
        # vertical excitation with m = 0.035 kg:
        #
        #     delta_T = m * az
        #             = 0.035 * 0.10
        #             = 0.0035 N
        #
        self.eta_delta_T_scale_n = (
            args.eta_delta_T_scale_n
        )

        self.last_phase = None

        pc = self.controller.position_controller

        if pc is None:
            raise RuntimeError(
                "position_controller is not initialized"
            )

        pc.external_excitation = np.zeros(
            3,
            dtype=float,
        )

        # ---- augmented expert + white excitation (optional) ----
        self.eta_white = float(args.eta_white)
        self.eta_white_only = bool(getattr(args, "eta_white_only", False))
        print(f"excitation: {'Gaussian only (MATLAB style)' if self.eta_white_only else 'independent low-frequency input signals + optional white'}")
        print("applied command: u_applied = u_nominal + eta, eta=[eta_roll, eta_pitch, eta_delta_T]")
        self.no_steps = bool(args.no_steps)
        print(f"scheduled reference steps: {'OFF' if self.no_steps else 'ON'}")
        print(f"random XYZ reference hops: {'ON' if args.random_ref else 'OFF'}")
        self.eta_rng = np.random.RandomState(args.eta_seed)
        if args.k_aug_file:
            K_aug = np.loadtxt(args.k_aug_file, delimiter=",", skiprows=1, ndmin=2)
            if K_aug.shape not in ((3, 14), (3, 15)):
                raise RuntimeError(f"K_aug shape {K_aug.shape}, expected (3, 14) or (3, 15)")
            pc.K_aug = K_aug
            print("AUGMENTED EXPERT ENABLED, K_aug from", args.k_aug_file)
            print(K_aug)
        if getattr(args, "k19_file", ""):
            if args.k_aug_file:
                raise RuntimeError("use either --k-aug-file or --k19-file, not both")
            with open(args.k19_file) as fh:
                hdr = fh.readline().strip().split(",")
            want = ["ex", "ey", "ez", "evx", "evy", "evz", "theta", "q", "thc1", "thc2", "thc3",
                    "phi", "p", "phc1", "phc2", "phc3", "evz1", "dT1", "dT2"]
            if hdr not in (want, want + ["q1", "p1"], ["ex", "ey", "ez", "evx", "evy", "evz", "theta", "q"] + [f"thc{i}" for i in range(1, 9)] + ["phi", "p"] + [f"phc{i}" for i in range(1, 9)] + ["evz1", "dT1", "dT2", "q1", "p1"]):
                raise RuntimeError(f"K19/K21 header {hdr} != {want} (+ q1, p1)")
            K19 = np.loadtxt(args.k19_file, delimiter=",", skiprows=1, ndmin=2)
            if K19.shape != (3, len(hdr)):
                raise RuntimeError(f"gain shape {K19.shape}, expected (3, {len(hdr)})")
            pc.K19 = K19
            print("19-STATE LAG EXPERT ENABLED, K19 from", args.k19_file)
            print(np.round(K19, 4))
        print(f"train seconds = {TRAIN_SECONDS}   eta_white = {self.eta_white}")

        # ------------------------------------------------------
        # Report timing
        # ------------------------------------------------------

        effective_loop_hz = 1.0 / self.control_dt
        effective_outer_hz = (
            effective_loop_hz * position_fraction
        )

        print()
        print("=" * 72)
        print("GAZEBO HARDWARE-MATCH IRL TRAINING")
        print("=" * 72)

        print(
            f"ATTITUDE_RATE constant = "
            f"{ATTITUDE_RATE} Hz"
        )

        print(
            f"POSITION_RATE constant = "
            f"{POSITION_RATE} Hz"
        )

        print(
            f"control_dt             = "
            f"{self.control_dt:.6f} s"
        )

        print(
            f"timer/control rate     = "
            f"{effective_loop_hz:.2f} Hz"
        )

        print(
            f"effective outer rate   = "
            f"{effective_outer_hz:.2f} Hz"
        )

        print(
            f"training duration      = "
            f"{TRAIN_SECONDS:.1f} s"
        )

        print(
            f"expected IRL samples   ~= "
            f"{int(TRAIN_SECONDS * OUTER_RATE_HZ)}"
        )

        print()
        print(
            "Excitation scales:"
        )

        print(
            f"  roll    = "
            f"{args.eta_roll_deg:.4f} deg"
        )

        print(
            f"  pitch   = "
            f"{args.eta_pitch_deg:.4f} deg"
        )

        print(
            f"  delta_T = "
            f"{self.eta_delta_T_scale_n:.6f} N"
        )

        print()
        print("Training schedule:")
        print("  0-5 s   : (0.00,  0.00, 1.00)")
        print("  5-6 s   : (0.10,  0.00, 1.10)")
        print("  6-13 s  : (0.00,  0.00, 1.00)")
        print(" 13-14 s  : (0.00, -0.10, 1.10)")
        print(" 14-21 s  : (0.00,  0.00, 1.00)")
        print()
        print(
            f"Training CSV = {self.training_path}"
        )
        print("=" * 72)
        print()

    # ==========================================================
    # SAME REFERENCE SCHEDULE AS HARDWARE
    # ==========================================================

    def training_reference(self, t):


        _t_raw = t   # before the 21 s modulo below

        t = t % 21.0   # repeat the 21-s schedule for longer flights
        if getattr(self, "no_steps", False):
            t = 0.0    # demo: pure hover, no reference perturbations

        x_ref = self.target_x
        y_ref = self.target_y
        z_ref = self.target_z

        vz_hop = 0.0
        if RW_ENABLE:
            _dx, _dy, _dz = rw_offset(_t_raw)
            x_ref += _dx
            y_ref += _dy
            if RW_VZ > 0.0:
                z_ref, vz_hop = self._vhop(_t_raw, _dz)
            else:
                z_ref += _dz

        if 5.0 <= t < 10.0:

            phase = "PERTURBATION 1"

            z_ref += float(os.environ.get('PERT1_Z','0.10'))  # pert1 z-only (UP +)

        elif 13.0 <= t < 18.0:

            phase = "PERTURBATION 2"

            z_ref -= float(os.environ.get('PERT2_Z','0.10'))  # pert2 z-only (DOWN -)

        else:

            if t < 5.0:
                phase = "NOMINAL 1"
            elif t < 13.0:
                phase = "RECOVERY 1"
            else:
                phase = "RECOVERY 2"

        if phase != self.last_phase:

            print()
            print(
                "[TRAINING PHASE] "
                f"t={t:.3f} s  "
                f"{phase}  "
                f"ref=({x_ref:+.2f},"
                f"{y_ref:+.2f},"
                f"{z_ref:+.2f})"
            )
            print()

            self.last_phase = phase

        return {
            "x": x_ref,
            "y": y_ref,
            "z": z_ref,
            "yaw": self.target_yaw_deg,
            "vx": 0.0,
            "vy": 0.0,
            "vz": vz_hop,
        }

    def _vhop(self, t, dz):
        """Vertical velocity hop: z_ref ramps with v_k and passes target + dz_k at mid-dwell."""
        k = int(t / RW_DWELL)
        if k != getattr(self, "_vh_k", None):
            self._vh_k = k
            self._vh_v = _trunc_normal(RW_VZ)
            print(f"[V-HOP] t={t:6.2f} s  dz={dz:+.4f} m  vz_ref={self._vh_v:+.4f} m/s", flush=True)
        tk = k * RW_DWELL
        return self.target_z + dz + self._vh_v * (t - tk - 0.5 * RW_DWELL), self._vh_v

    # ==========================================================
    # TAKEOFF -> 21-S TRAINING -> LANDING
    # ==========================================================

    def reference(self, elapsed):

        takeoff_end = self.takeoff_time
        train_end = (
            takeoff_end
            + TRAIN_SECONDS
        )

        land_end = (
            train_end
            + self.land_time
        )

        # ------------------------------------------------------
        # TAKEOFF
        # Same smooth cubic reference idea as hardware.
        # Training data are NOT saved here.
        # ------------------------------------------------------

        if elapsed < takeoff_end:

            duration = max(
                self.takeoff_time,
                1e-6,
            )

            s = elapsed / duration

            h = self.smoothstep(s)
            h_dot = (
                self.smoothstep_dot(s)
                / duration
            )

            start_z = 0.0

            z_ref = (
                start_z
                + (self.target_z - start_z)
                * h
            )

            vz_ref = (
                (self.target_z - start_z)
                * h_dot
            )

            return {
                "x": self.target_x,
                "y": self.target_y,
                "z": z_ref,
                "yaw": self.target_yaw_deg,
                "vx": 0.0,
                "vy": 0.0,
                "vz": vz_ref,
            }

        # ------------------------------------------------------
        # EXACT 21-s IRL TRAINING WINDOW
        # ------------------------------------------------------

        if elapsed < train_end:

            t_train = (
                elapsed
                - takeoff_end
            )

            return self.training_reference(
                t_train
            )

        # ------------------------------------------------------
        # LANDING
        # Training data are NOT saved here.
        # ------------------------------------------------------

        if elapsed < land_end:

            duration = max(
                self.land_time,
                1e-6,
            )

            s = (
                elapsed
                - train_end
            ) / duration

            h = self.smoothstep(s)
            h_dot = (
                self.smoothstep_dot(s)
                / duration
            )

            z_ref = (
                self.target_z
                + (
                    self.land_z
                    - self.target_z
                )
                * h
            )

            vz_ref = (
                (
                    self.land_z
                    - self.target_z
                )
                * h_dot
            )

            return {
                "x": self.target_x,
                "y": self.target_y,
                "z": z_ref,
                "yaw": self.target_yaw_deg,
                "vx": 0.0,
                "vy": 0.0,
                "vz": vz_ref,
            }

        return {
            "x": self.target_x,
            "y": self.target_y,
            "z": self.land_z,
            "yaw": self.target_yaw_deg,
            "vx": 0.0,
            "vy": 0.0,
            "vz": 0.0,
        }

    # ==========================================================
    # SAME MULTISINE EXCITATION AS HARDWARE
    # ==========================================================

    def calculate_excitation(self, ref):

        excitation_active = (
            float(self.state.position.z) >= 0.75
            and float(ref["z"]) >= 0.80
            and abs(float(ref["vx"])) < 0.02
            and abs(float(ref["vy"])) < 0.02
            and abs(float(ref["vz"])) < 0.02
        )

        if not excitation_active:

            return (
                np.zeros(3, dtype=float),
                False,
            )

        te = float(
            self.irl_excitation_time
        )

        eta_roll = (
            self.eta_roll_scale_rad
            * (
                np.sin(
                    2.0
                    * np.pi
                    * 0.12
                    * te
                )
                + 0.5
                * np.sin(
                    2.0
                    * np.pi
                    * 0.28
                    * te
                    + 0.4
                )
            )
        )

        eta_pitch = (
            self.eta_pitch_scale_rad
            * (
                np.sin(
                    2.0
                    * np.pi
                    * 0.16
                    * te
                    + 0.8
                )
                + 0.5
                * np.sin(
                    2.0
                    * np.pi
                    * 0.32
                    * te
                    + 1.3
                )
            )
        )

        eta_delta_T = (
            self.eta_delta_T_scale_n
            * (
                np.sin(
                    2.0
                    * np.pi
                    * 0.10
                    * te
                    + 0.3
                )
                + 0.5
                * np.sin(
                    2.0
                    * np.pi
                    * 0.24
                    * te
                    + 1.1
                )
            )
        )

        if self.eta_white_only:  # MATLAB-style excitation: eta = noise_std * randn (drop the sine waves)
            eta_roll = 0.0; eta_pitch = 0.0; eta_delta_T = 0.0
        if self.eta_white > 0.0:
            w = self.eta_white * self.eta_rng.randn(3)
            eta_roll += w[0] * self.eta_roll_scale_rad
            eta_pitch += w[1] * self.eta_pitch_scale_rad
            eta_delta_T += w[2] * self.eta_delta_T_scale_n

        return (
            np.array(
                [
                    eta_roll,
                    eta_pitch,
                    eta_delta_T,
                ],
                dtype=float,
            ),
            True,
        )

    # ==========================================================
    # HARDWARE-STYLE IRL CSV
    # ==========================================================

    def record_training_sample(
        self,
        t_train,
        ref,
        pwm,
        omega,
    ):

        pc = self.controller.position_controller

        # Gazebo internal pitch interface is sign-flipped:
        #
        #   pitch_cmd_interface = -theta_model
        #
        # SPSA/hardware CSV requires theta_model,
        # therefore negate it back here.
        phi_des = float(
            pc.last_roll_cmd_rad
        )

        theta_des = float(
            -pc.last_pitch_cmd_rad
        )

        delta_T = float(
            pc.last_delta_T_cmd
        )

        # ------------------------------------------------------
        # Pure nominal LQR command in MODEL coordinates:
        #
        #     u_nominal = -K_star e
        #
        # last_u_nominal is stored BEFORE exploration is added.
        # Its order is:
        #
        #     [phi_model, theta_model, delta_T]
        # ------------------------------------------------------
        u_nominal = np.asarray(
            pc.last_u_nominal,
            dtype=float,
        )

        phi_nominal = float(
            u_nominal[0]
        )

        theta_nominal = float(
            u_nominal[1]
        )

        delta_T_nominal = float(
            u_nominal[2]
        )

        # Exploration actually used for this control interval.
        eta = np.asarray(
            getattr(
                pc,
                "external_excitation",
                np.zeros(3),
            ),
            dtype=float,
        )

        eta_roll = float(
            eta[0]
        )

        eta_pitch = float(
            eta[1]
        )

        eta_delta_T = float(
            eta[2]
        )

        # Actual Gazebo attitude, converted back to MODEL coordinates.
        #
        # roll:
        #   model phi = physical roll
        #
        # pitch:
        #   self.state.attitude.pitch uses the Crazyflie
        #   sign convention and is already negated relative
        #   to the physical/model pitch angle.
        phi_actual = math.radians(
            float(self.state.attitude.roll)
        )

        theta_actual = -math.radians(
            float(self.state.attitude.pitch)
        )

        # Actual Gazebo angular rates from odometry.
        # self.sensors.gyro is stored internally in deg/s,
        # so convert here to rad/s.
        #
        # Keep the measured signs unchanged for now.
        # We will verify the model-coordinate signs offline.
        p_actual = math.radians(
            float(self.sensors.gyro.x)
        )

        q_actual = math.radians(
            float(self.sensors.gyro.y)
        )

        r_actual = math.radians(
            float(self.sensors.gyro.z)
        )

        # ------------------------------------------------------
        # Same-cycle downstream controller / motor commands.
        #
        # omega[] is the commanded rotor speed sent to Gazebo,
        # NOT the measured/actual rotor speed.
        # ------------------------------------------------------

        control_thrust = float(
            getattr(self.control, "thrust", 0.0)
        )

        control_roll = float(
            getattr(self.control, "roll", 0.0)
        )

        control_pitch = float(
            getattr(self.control, "pitch", 0.0)
        )

        control_yaw = float(
            getattr(self.control, "yaw", 0.0)
        )

        pwm = np.asarray(
            pwm,
            dtype=float,
        )

        omega = np.asarray(
            omega,
            dtype=float,
        )

        sum_omega_cmd_sq = float(
            np.sum(
                omega ** 2
            )
        )

        motor_constant = 1.28192e-08

        T_cmd_from_omega = float(
            motor_constant
            * sum_omega_cmd_sq
        )

        self.training_rows.append([
            float(t_train),

            float(self.state.position.x),
            float(self.state.position.y),
            float(self.state.position.z),

            float(self.state.velocity.x),
            float(self.state.velocity.y),
            float(self.state.velocity.z),

            float(ref["x"]),
            float(ref["y"]),
            float(ref["z"]),

            float(ref["vx"]),
            float(ref["vy"]),
            float(ref["vz"]),

            # Applied/excited input:
            #     u_applied = u_nominal + eta
            phi_des,
            theta_des,
            delta_T,

            # Pure LQR input:
            #     u_nominal = -K_star e
            phi_nominal,
            theta_nominal,
            delta_T_nominal,

            # Exploration input
            eta_roll,
            eta_pitch,
            eta_delta_T,

            # Actual attitude in MODEL coordinates
            phi_actual,
            theta_actual,

            # Actual angular rates [rad/s]
            p_actual,
            q_actual,
            r_actual,

            # Same-cycle inner-controller outputs
            control_thrust,
            control_roll,
            control_pitch,
            control_yaw,

            # Same-cycle motor commands
            float(pwm[0]),
            float(pwm[1]),
            float(pwm[2]),
            float(pwm[3]),

            float(omega[0]),
            float(omega[1]),
            float(omega[2]),
            float(omega[3]),

            sum_omega_cmd_sq,
            T_cmd_from_omega,
            float(_rw_index),
        ])

    def save_training(self):

        if self.training_saved:
            return

        self.training_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        header = [
            "time",
            "x",
            "y",
            "z",
            "vx",
            "vy",
            "vz",
            "x_ref",
            "y_ref",
            "z_ref",
            "vx_ref",
            "vy_ref",
            "vz_ref",
            "phi_des",
            "theta_des",
            "delta_T",

            "phi_nominal",
            "theta_nominal",
            "delta_T_nominal",

            "eta_roll",
            "eta_pitch",
            "eta_delta_T",

            "phi_actual",
            "theta_actual",

            "p_actual",
            "q_actual",
            "r_actual",

            "control_thrust",
            "control_roll",
            "control_pitch",
            "control_yaw",

            "pwm_1",
            "pwm_2",
            "pwm_3",
            "pwm_4",

            "omega_cmd_1",
            "omega_cmd_2",
            "omega_cmd_3",
            "omega_cmd_4",

            "sum_omega_cmd_sq",
            "T_cmd_from_omega",
            "run_id",
        ]

        with open(
            self.training_path,
            "w",
            newline="",
        ) as f:

            writer = csv.writer(f)

            writer.writerow(header)

            writer.writerows(
                self.training_rows
            )

        self.training_saved = True

        print()
        print("=" * 72)
        print("GAZEBO IRL TRAINING DATA SAVED")
        print("=" * 72)

        print(
            f"CSV     : "
            f"{self.training_path}"
        )

        print(
            f"samples : "
            f"{len(self.training_rows)}"
        )

        if len(self.training_rows) >= 2:

            t0 = self.training_rows[0][0]
            t1 = self.training_rows[-1][0]

            print(
                f"time    : "
                f"{t0:.6f} -> "
                f"{t1:.6f} s"
            )

        print("=" * 72)
        print()

    # ==========================================================
    # CONTROL LOOP
    # ==========================================================

    def control_loop(self):

        elapsed = (
            time.time()
            - self.start_time
        )

        training_start = (
            self.takeoff_time
        )

        training_end = (
            self.takeoff_time
            + TRAIN_SECONDS
        )

        total_time = (
            self.takeoff_time
            + TRAIN_SECONDS
            + self.land_time
            + 1.0
        )

        pc = self.controller.position_controller

        # ------------------------------------------------------
        # End experiment
        # ------------------------------------------------------

        if elapsed > total_time:

            pc.external_excitation = (
                np.zeros(
                    3,
                    dtype=float,
                )
            )

            self.stop_motors()
            self.save_training()

            self.get_logger().info(
                "Done. Sent zero motor speeds."
            )

            rclpy.shutdown()
            return

        ref = self.reference(
            elapsed
        )

        self.update_setpoint(
            ref
        )

        is_training = (
            training_start
            <= elapsed
            < training_end
        )

        # Use EXACT SAME position-update condition used
        # by the underlying controller.
        position_tick = bool(
            rate_do_execute(
                POSITION_RATE,
                self.stabilizer_step,
            )
        )

        eta = np.zeros(
            3,
            dtype=float,
        )

        excitation_active = False

        if (
            is_training
            and position_tick
        ):

            (
                eta,
                excitation_active,
            ) = self.calculate_excitation(
                ref
            )

        # This is read inside lqr_position_controller.py:
        #
        #     u = -K e + external_excitation
        #
        pc.external_excitation = (
            eta.copy()
        )

        # body rates (p, q) in rad/s for the 19-state expert, same as the logged p_actual / q_actual
        pc.meas_pq = (
            float(np.radians(float(self.sensors.gyro.x))),
            float(np.radians(float(self.sensors.gyro.y))),
        )

        # ------------------------------------------------------
        # SAME LQR -> PID -> MOTOR PATH
        # ------------------------------------------------------

        self.controller.controller_pid(
            self.control,
            self.setpoint,
            self.sensors,
            self.state,
            self.stabilizer_step,
        )

        self.stabilizer_step += 1

        pwm = (
            self.usc_control_to_pwm()
        )

        omega = (
            self.pwm_to_motor_speed(
                pwm
            )
        )

        self.publish_motors(
            omega
        )

        # ------------------------------------------------------
        # Record ONLY actual 100-Hz outer-loop training samples.
        #
        # At this point the same-cycle chain has completed:
        #
        #   outer LQR
        #       -> inner controller
        #       -> PWM
        #       -> commanded motor speed
        #       -> Gazebo publish
        #
        # State and outer-loop command are unchanged from this
        # control-loop call; pwm and omega now correspond to the
        # same command interval.
        # ------------------------------------------------------

        if (
            is_training
            and position_tick
        ):

            t_train = (
                elapsed
                - training_start
            )

            self.record_training_sample(
                t_train,
                ref,
                pwm,
                omega,
            )

            if excitation_active:

                # Same hardware excitation clock.
                self.irl_excitation_time += (
                    OUTER_DT
                )

        if (
            elapsed
            - self.last_print_time
            > 0.25
        ):

            self.last_print_time = elapsed

            if is_training:
                phase_text = "TRAIN"
            elif elapsed < training_start:
                phase_text = "TAKEOFF"
            else:
                phase_text = "LAND"

            # Convert back to model-space theta for display.
            model_theta = float(
                -pc.last_pitch_cmd_rad
            )

            self.get_logger().info(
                f"{phase_text} "
                f"t={elapsed:5.2f} "
                f"z={self.state.position.z:5.2f} "
                f"ref=({ref['x']:+.2f},"
                f"{ref['y']:+.2f},"
                f"{ref['z']:+.2f}) "
                f"u=("
                f"{pc.last_roll_cmd_rad:+.5f},"
                f"{model_theta:+.5f},"
                f"{pc.last_delta_T_cmd:+.5f}) "
                f"eta=("
                f"{eta[0]:+.5f},"
                f"{eta[1]:+.5f},"
                f"{eta[2]:+.5f})"
            )


def parse_args():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--namespace",
        default="cf_leader",
    )

    p.add_argument(
        "--x",
        type=float,
        default=0.0,
    )

    p.add_argument(
        "--y",
        type=float,
        default=0.0,
    )

    p.add_argument(
        "--z",
        type=float,
        default=1.0,
    )

    p.add_argument(
        "--yaw-deg",
        type=float,
        default=0.0,
    )

    p.add_argument(
        "--takeoff-seconds",
        type=float,
        default=4.0,
    )

    # Parent class requires this.
    # It is overwritten to 21 s.
    p.add_argument(
        "--hover-seconds",
        type=float,
        default=TRAIN_SECONDS,
    )

    p.add_argument(
        "--land-seconds",
        type=float,
        default=6.0,
    )

    p.add_argument(
        "--land-z",
        type=float,
        default=0.05,
    )

    # If omitted, calculate timer dt automatically so
    # actual outer position updates occur at 100 Hz.
    p.add_argument(
        "--control-dt",
        type=float,
        default=None,
    )

    p.add_argument(
        "--pwm-hover",
        type=float,
        default=35000.0,
    )

    p.add_argument(
        "--omega-hover",
        type=float,
        default=2321.5,
    )

    p.add_argument(
        "--pwm-to-omega",
        type=float,
        default=0.020,
    )

    # Parent class expects log_file,
    # but this experiment uses training_csv instead.
    p.add_argument(
        "--log-file",
        type=str,
        default="training_data/"
                "gazebo_unused_full_log.csv",
    )

    p.add_argument(
        "--k-file",
        type=str,
        default="gains/K_star_model.csv",
    )

    p.add_argument(
        "--training-csv",
        type=str,
        default=(
            "training_data/"
            "gazebo_forward_lqr_irl_excited.csv"
        ),
    )

    # Same hardware roll/pitch excitation scale.
    p.add_argument(
        "--eta-roll-deg",
        type=float,
        default=0.05,
    )

    p.add_argument(
        "--eta-pitch-deg",
        type=float,
        default=0.05,
    )

    # delta_T [N].
    p.add_argument(
        "--eta-delta-T-scale-n",
        dest="eta_delta_T_scale_n",
        type=float,
        default=0.01,
    )

    p.add_argument("--k19-file", default="", help="3x19 lateral+vertical lag expert (gen_lat_std.py)")
    p.add_argument("--k-aug-file", type=str, default=None)
    p.add_argument("--eta-white-only", action="store_true", help="MATLAB-style: Gaussian exploration only, no sine waves")
    p.add_argument("--eta-white", type=float, default=0.0,
                   help="white excitation std, as a multiple of the eta scales")
    p.add_argument("--eta-seed", type=int, default=0)
    p.add_argument("--train-seconds", type=float, default=21.0)
    p.add_argument("--random-ref", action="store_true",
                   help="reference jumps to a random waypoint every --rw-dwell seconds")
    p.add_argument("--rw-xy", type=float, default=0.15,
                   help="waypoint spread in x and y [m]")
    p.add_argument("--rw-z", type=float, default=0.15,
                   help="waypoint spread in z [m]")
    p.add_argument("--rw-dwell", type=float, default=1.5,
                   help="seconds held at each waypoint")
    p.add_argument("--rw-mode", choices=["uniform", "gauss"], default="uniform",
                   help="uniform: offset U(-rw,+rw) (old); gauss: offset N(0, rw^2), --rw-xy/--rw-z are sigma")
    p.add_argument("--rw-vz", type=float, default=0.0,
                   help="> 0: per hop vertical reference speed v ~ N(0, rw_vz^2), z_ref ramps through the waypoint (MATLAB-style Sigma0)")
    p.add_argument("--rw-seed", type=int, default=0,
                   help="waypoint seed; 0 reuses --eta-seed")
    p.add_argument("--no-steps", action="store_true",
                   help="demo: no reference perturbations, pure hover")

    return p.parse_args()


def main():

    args = parse_args()

    global RW_ENABLE, RW_XY, RW_Z, RW_DWELL, _rw_rng, RW_MODE

    RW_ENABLE = bool(args.random_ref)

    RW_XY = float(args.rw_xy)

    RW_Z = float(args.rw_z)

    RW_DWELL = float(args.rw_dwell)

    RW_MODE = args.rw_mode
    global RW_VZ
    RW_VZ = float(args.rw_vz)
    if RW_VZ > 0.0:
        print(f"vertical velocity hops ON: dz sigma {RW_Z:.4f} m, vz_ref sigma {RW_VZ:.4f} m/s, dwell {RW_DWELL} s")
    print(f"random-ref mode: {RW_MODE}" + (f" (sigma xy {RW_XY:.3f} m, sigma z {RW_Z:.3f} m, redraw beyond {RW_TRUNC} sigma)" if RW_MODE == "gauss" else ""))

    _rw_rng = np.random.default_rng(args.rw_seed if args.rw_seed else (args.eta_seed or 1))

    if RW_ENABLE:

        print(f"random-ref ON: xy +-{RW_XY:.2f} m, z +-{RW_Z:.2f} m, "

              f"new waypoint every {RW_DWELL:.2f} s")

    global TRAIN_SECONDS
    TRAIN_SECONDS = float(args.train_seconds)

    rclpy.init()

    node = GazeboIRLHover21(
        args
    )

    try:

        rclpy.spin(
            node
        )

    except KeyboardInterrupt:

        pc = (
            node.controller
            .position_controller
        )

        if pc is not None:

            pc.external_excitation = (
                np.zeros(
                    3,
                    dtype=float,
                )
            )

        node.stop_motors()
        node.save_training()

        print(
            "KeyboardInterrupt: "
            "motors stopped."
        )

    finally:

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
