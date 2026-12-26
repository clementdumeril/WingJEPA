"""ROS 2 node: a learned world model flies PX4's advanced_plane in Gazebo (offboard, direct actuator control).

    python3 wingjepa_node.py <flight.csv> [--duration 120] [--port 5770] [--controller mppi|px4]

The MPPI planner (planner.py, needs torch) connects to this node over TCP, from the same machine or another one.
  1. PX4 takes off and loiters on its own; above --start-altitude the node switches PX4 to offboard.
  2. Lockstep: Gazebo is paused, and every control step (50 ms, as in training) the node reads PX4's odometry, computes
     the model's inputs, gets the commands, publishes them, then steps Gazebo by 50 ms. The compute time of the planner
     therefore never delays the aircraft, as in scripts/closed_loop.py.
  3. --warm s under a simple autopilot (autopilot.py) to fill the model's history, then MPPI: waypoints (altitude,
     airspeed, bank targets from a course-following law) and gusts (force pulses on the airframe, ApplyLinkWrench).
  4. The flight ends after --duration s, or when the aircraft leaves the envelope of scripts/closed_loop.py (loss of
     control). Gazebo then runs freely again and PX4 takes back (loiter).
--controller px4: the classical baseline, no model and no planner. Same handover, lockstep, waypoints and gusts, but
PX4's own fixed-wing stack flies (offboard position mode: NPFG guidance, TECS, attitude and rate loops; airspeed =
FW_AIRSPD_TRIM = 15 m/s, the airspeed target of the models). The logged commands are then read from Gazebo's actuator
topics.
Command signs of the models: de > 0 nose down, da > 0 roll left, dr > 0 yaw left, rad; throttle 0-1. Gazebo joints:
left elevon d0 = da, elevator d2 = -de, rudder d3 = -dr; servo control = joint / 45 deg.
CSV columns gz_s0, gz_s2, gz_s3: servo joint commands sent to Gazebo (rad); gz_motor: rotor speed command (rad/s).
"""
import argparse
import json
import math
import socket
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from px4_msgs.msg import ActuatorMotors, ActuatorServos, OffboardControlMode, TrajectorySetpoint, VehicleCommand, \
    VehicleOdometry, VehicleStatus
from gz.transport13 import Node as GzNode
from gz.msgs10.actuators_pb2 import Actuators
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.double_pb2 import Double
from gz.msgs10.entity_pb2 import Entity
from gz.msgs10.entity_wrench_pb2 import EntityWrench
from gz.msgs10.world_control_pb2 import WorldControl

from autopilot import Air, Autopilot, wrap

DT = 0.05
Q45 = math.pi / 4
WORLD = "/world/default"
# envelope of scripts/closed_loop.py (configs/data_advanced.yaml sim.limits): outside = loss of control
LIM = dict(Va_min=4.0, Va_max=35.0, alpha_max=25.0, alpha_min=-20.0, beta_max=25.0, phi_max=75.0, theta_max=80.0,
           h_min=20.0)
# course, in metres in the frame of the handover (forward, right, climb): a 350 x 250 m circuit with climbs
WAYPOINTS = [(350, 0, 0), (350, 250, 20), (0, 250, 20), (0, 0, -15), (350, 0, -15), (350, 250, 10), (0, 250, 10),
             (0, 0, 0)]
# gusts: (start s after MPPI takes over, duration s, direction, force N); right/left: across the course
GUSTS = [(15, 1.5, "right", 3.0), (40, 1.0, "down", 4.0), (65, 1.5, "left", 3.0), (90, 1.0, "up", 4.0),
         (105, 1.5, "right", 3.0)]


class FlyNode(Node):
    def __init__(self, a, conn):
        super().__init__("wingjepa")
        self.a, self.conn = a, conn
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE,
                         history=HistoryPolicy.KEEP_LAST, depth=1)
        self.create_subscription(VehicleOdometry, "/fmu/out/vehicle_odometry", self.on_odom, qos)
        self.create_subscription(VehicleStatus, "/fmu/out/vehicle_status_v5", self.on_status, qos)
        self.mode_pub = self.create_publisher(OffboardControlMode, "/fmu/in/offboard_control_mode", 10)
        self.cmd_pub = self.create_publisher(VehicleCommand, "/fmu/in/vehicle_command_v1", 10)
        self.mot_pub = self.create_publisher(ActuatorMotors, "/fmu/in/actuator_motors", 10)
        self.srv_pub = self.create_publisher(ActuatorServos, "/fmu/in/actuator_servos_v1", 10)
        self.traj_pub = self.create_publisher(TrajectorySetpoint, "/fmu/in/trajectory_setpoint", 10)
        self.px4 = a.controller == "px4"
        self.link = f"{a.model_name}::base_link"
        self.odom = self.status = None
        self.gz = GzNode()
        self.wrench_pub = self.gz.advertise(f"{WORLD}/wrench/persistent", EntityWrench)
        self.clear_pub = self.gz.advertise(f"{WORLD}/wrench/clear", Entity)
        # what Gazebo is told to do with the surfaces and the rotor (logged for every controller)
        self.gz_cmd = {"s0": math.nan, "s2": math.nan, "s3": math.nan, "motor": math.nan}
        for j in ("0", "2", "3"):
            self.gz.subscribe(Double, f"/model/{a.model_name}/servo_{j}", self._servo_cb(j))
        self.gz.subscribe(Actuators, f"/{a.model_name}/command/motor_speed", self._motor_cb)

    def _servo_cb(self, j):
        def cb(msg):
            self.gz_cmd["s" + j] = msg.data
        return cb

    def _motor_cb(self, msg):
        if len(msg.velocity):
            self.gz_cmd["motor"] = msg.velocity[0]

    # ---------------------------------------------------------------- ROS plumbing
    def on_odom(self, m):
        self.odom = m

    def on_status(self, m):
        self.status = m

    def now_us(self):
        # Stamp what is sent to PX4 in PX4's own clock (the last odometry sample). fly_gz.sh turns the uXRCE-DDS time
        # synchronisation off (UXRCE_DDS_SYNCT 0): with it on, the agent-PX4 offset drifts while Gazebo is paused, then
        # jumps by several seconds, after which the lockstep wait below no longer waits for the new sample.
        if self.odom is not None:
            return int(self.odom.timestamp)
        return self.get_clock().now().nanoseconds // 1000

    def command(self, cmd, p1=0.0, p2=0.0, p3=0.0):
        c = VehicleCommand()
        c.timestamp = self.now_us()
        c.command = cmd
        c.param1, c.param2, c.param3 = float(p1), float(p2), float(p3)
        c.target_system = c.target_component = c.source_system = c.source_component = 1
        c.from_external = True
        self.cmd_pub.publish(c)

    def heartbeat(self):
        m = OffboardControlMode()
        m.timestamp = self.now_us()
        if self.px4:
            m.position = True
        else:
            m.direct_actuator = True
        self.mode_pub.publish(m)

    def setpoint(self, north, east, h):
        """PX4 baseline: position setpoint (local NED) for PX4's own fixed-wing guidance, with the heartbeat."""
        self.heartbeat()
        t = TrajectorySetpoint()
        t.timestamp = self.now_us()
        t.position = [float(north), float(east), float(-h)]
        t.velocity = [math.nan] * 3
        t.acceleration = [math.nan] * 3
        t.jerk = [math.nan] * 3
        t.yaw = math.nan
        t.yawspeed = math.nan
        self.traj_pub.publish(t)

    def px4_command(self):
        """PX4's actual commands, from the Gazebo topics, in WingJEPA conventions (de, da, dr, thr)."""
        g = self.gz_cmd
        thr = (g["motor"] - self.a.esc_min) / (self.a.esc_max - self.a.esc_min)
        return np.array([-g["s2"], g["s0"], -g["s3"], thr])

    def actuate(self, u):
        """u: WingJEPA command (de, da, dr, thr)."""
        de, da, dr, thr = u
        d0, d2, d3 = da, -de, -dr
        c = [max(-1.0, min(1.0, x / Q45)) for x in (d0, -d0, d2, d3)]
        s = ActuatorServos()
        s.timestamp = self.now_us()
        s.control = [float(x) for x in c] + [0.0] * 4
        m = ActuatorMotors()
        m.timestamp = s.timestamp
        m.control = [float(max(0.0, min(1.0, thr)))] + [math.nan] * 11
        self.heartbeat()
        self.srv_pub.publish(s)
        self.mot_pub.publish(m)

    def spin_for(self, seconds):
        t_end = time.time() + seconds
        while time.time() < t_end:
            rclpy.spin_once(self, timeout_sec=0.005)

    # ---------------------------------------------------------------- Gazebo lockstep and gusts
    def world(self, pause, steps=0):
        req = WorldControl()
        req.pause = pause
        if steps:
            req.multi_step = steps
        ok, _ = self.gz.request(f"{WORLD}/control", req, WorldControl, Boolean, 3000)
        return ok

    def gust(self, force_enu):
        if force_enu is None:
            e = Entity()
            e.name, e.type = self.link, Entity.LINK
            self.clear_pub.publish(e)
            return
        w = EntityWrench()
        w.entity.name, w.entity.type = self.link, Entity.LINK
        w.wrench.force.x, w.wrench.force.y, w.wrench.force.z = force_enu
        self.wrench_pub.publish(w)

    # ---------------------------------------------------------------- the flight
    def wait_odom_after(self, t_us, timeout=5.0):
        t_end = time.time() + timeout
        while time.time() < t_end:
            rclpy.spin_once(self, timeout_sec=0.002)
            if self.odom is not None and self.odom.timestamp >= t_us:
                return True
        return False

    def ask(self, msg):
        if self.conn is None:                  # PX4 baseline: no planner
            return None
        self.conn.write(json.dumps(msg) + "\n")
        self.conn.flush()
        return json.loads(self.conn.readline())

    def run(self):
        a = self.a
        log = open(a.out, "w")
        log.write("t,phase,north,east,h,Va,alpha,beta,p,q,r,phi,theta,psi,qw,qx,qy,qz,h_ref,V_ref,phi_ref,wp,"
                  "de,da,dr,thr,gust_e,gust_n,gust_u,px4_us,gz_s0,gz_s2,gz_s3,gz_motor\n")
        # 1. wait for PX4's takeoff and loiter, switch to offboard (Gazebo free-running)
        self.get_logger().info(f"waiting for PX4 armed and loitering above {a.start_altitude:.0f} m")
        beats = 0
        while True:
            rclpy.spin_once(self, timeout_sec=0.02)
            self.heartbeat()
            beats += 1
            if self.odom is None or self.status is None:
                continue
            o = self.odom
            air = Air(o.timestamp * 1e-6, o.position, o.velocity, o.q, o.angular_velocity)
            if (self.status.arming_state == VehicleStatus.ARMING_STATE_ARMED and beats > 50
                    and self.status.nav_state == VehicleStatus.NAVIGATION_STATE_AUTO_LOITER
                    and air.h > a.start_altitude and air.V < 22):
                break
        ap = Autopilot(i_pitch=0.03, i_speed=0.25)
        h_hold = air.h
        u = np.array([0.0, 0.0, 0.0, 0.25])
        if self.px4:
            # straight line ahead at the handover altitude (setpoints must stream before offboard is accepted)
            o = self.odom
            c0 = math.atan2(o.velocity[1], o.velocity[0])
            hold = (o.position[0] + 3000 * math.cos(c0), o.position[1] + 3000 * math.sin(c0))
            for _ in range(25):
                self.setpoint(*hold, h_hold)
                self.spin_for(0.02)
        self.command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1, 6)
        t0w = time.time()
        while self.status.nav_state != VehicleStatus.NAVIGATION_STATE_OFFBOARD:
            o = self.odom
            air = Air(o.timestamp * 1e-6, o.position, o.velocity, o.q, o.angular_velocity)
            if self.px4:
                self.setpoint(*hold, h_hold)
            else:
                d0, d2, d3, thr = ap(air, 0.02, 15.0, 0.0, h_hold)
                self.actuate([-d2, d0, -d3, thr])
            self.spin_for(0.02)
            if time.time() - t0w > 5:
                self.get_logger().error("PX4 did not switch to offboard")
                return "no offboard"
        self.get_logger().info("offboard: lockstep starts")
        # 2. lockstep
        self.world(True)
        self.spin_for(0.3)
        t_px4 = self.odom.timestamp
        o = self.odom
        air = Air(o.timestamp * 1e-6, o.position, o.velocity, o.q, o.angular_velocity)
        h_prev = air.h
        origin = np.array([o.position[0], o.position[1]])
        chi0 = math.atan2(o.velocity[1], o.velocity[0])
        fwd, right = np.array([math.cos(chi0), math.sin(chi0)]), np.array([-math.sin(chi0), math.cos(chi0)])
        h0 = air.h
        wps = [(origin + f * fwd + r * right, h0 + dh) for f, r, dh in WAYPOINTS]
        with open(a.out.replace(".csv", "_meta.json"), "w") as f:
            json.dump(dict(origin=origin.tolist(), chi0=chi0, h0=h0, waypoints=WAYPOINTS, gusts=GUSTS, dt=DT,
                           warm=a.warm, duration=a.duration, accept_radius=a.accept_radius, speed=a.speed,
                           controller=a.controller, model_name=a.model_name), f)
        hold_line = origin + 3000 * fwd                        # PX4 baseline, warm phase: straight ahead
        k_warm = int(round(a.warm / DT))
        K = k_warm + int(round(a.duration / DT))
        wp, gust_on, end = 0, None, "duration reached"
        steps_cycle = [12, 13]                                   # 0.004 s physics steps: 12.5 per 50 ms on average
        for k in range(K):
            o = self.odom
            air = Air(o.timestamp * 1e-6, o.position, o.velocity, o.q, o.angular_velocity)
            hdot = (air.h - h_prev) / DT if k else air.hdot
            h_prev = air.h
            s = [float(x) for x in (air.V, air.alpha, air.beta, air.p, air.q, air.r, air.phi, air.theta, hdot)]
            w = [0.0, 0.0, 0.0]                                  # calm air: no wind estimate
            t = (k - k_warm) * DT
            pos = np.array([o.position[0], o.position[1]])
            if k < k_warm:
                phase = "warm"
                if self.px4:
                    self.setpoint(*hold_line, h_hold)
                    u = self.px4_command()
                else:
                    d0, d2, d3, thr = ap(air, DT, 15.0, 0.0, h_hold)
                    u = np.array([-d2, d0, -d3, thr])
                    self.ask(dict(mode="warm", s=s, w=w, u=[float(x) for x in u]))
                refs = (h_hold, 15.0, 0.0)
            else:
                phase = "mppi"
                target, h_ref = wps[wp % len(wps)]
                if np.linalg.norm(target - pos) < a.accept_radius:
                    wp += 1
                    target, h_ref = wps[wp % len(wps)]
                chi = math.atan2(o.velocity[1], o.velocity[0])
                chi_d = math.atan2(target[1] - pos[1], target[0] - pos[0])
                phi_ref = max(-math.radians(30), min(math.radians(30), 1.2 * wrap(chi_d - chi)))
                refs = (float(h_ref), a.speed, float(phi_ref))
                if self.px4:
                    self.setpoint(target[0], target[1], h_ref)
                    u = self.px4_command()
                else:
                    rep = self.ask(dict(mode="plan", s=s, w=w, h=float(air.h), refs=[float(x) for x in refs],
                                        u_prev=[float(x) for x in u]))
                    u = np.array(rep["u"])
                # gusts
                g = next((gg for gg in GUSTS if gg[0] <= t < gg[0] + gg[1]), None)
                if g is not None and gust_on is None:
                    _, _, d, F = g
                    if d in ("right", "left"):
                        sgn = 1 if d == "right" else -1
                        f_ned = sgn * F * np.array([-math.sin(chi), math.cos(chi), 0.0])
                    else:
                        f_ned = np.array([0.0, 0.0, F if d == "down" else -F])
                    gust_on = (f_ned[1], f_ned[0], -f_ned[2])     # NED -> Gazebo ENU
                    self.gust(gust_on)
                    self.get_logger().info(f"t = {t:.1f} s: gust {d} {F} N")
                elif g is None and gust_on is not None:
                    gust_on = None
                    self.gust(None)
            ge = gust_on or (0.0, 0.0, 0.0)
            log.write(f"{t:.3f},{phase},{o.position[0]:.3f},{o.position[1]:.3f},{air.h:.3f},"
                      + ",".join(f"{x:.5f}" for x in (air.V, air.alpha, air.beta, air.p, air.q, air.r, air.phi,
                                                       air.theta, air.psi, *o.q, *refs))
                      + f",{wp}," + ",".join(f"{x:.5f}" for x in u) + "," + ",".join(f"{x:.2f}" for x in ge)
                      + f",{o.timestamp}," + ",".join(f"{self.gz_cmd[c]:.5f}" for c in ("s0", "s2", "s3"))
                      + f",{self.gz_cmd['motor']:.2f}\n")
            # loss of control (envelope of scripts/closed_loop.py)
            out = (air.V < LIM["Va_min"] or air.V > LIM["Va_max"] or math.degrees(air.alpha) > LIM["alpha_max"]
                   or math.degrees(air.alpha) < LIM["alpha_min"] or abs(math.degrees(air.beta)) > LIM["beta_max"]
                   or abs(math.degrees(air.phi)) > LIM["phi_max"] or abs(math.degrees(air.theta)) > LIM["theta_max"]
                   or air.h < LIM["h_min"])
            if out and k > 0:
                end = f"left the envelope at t = {t:.2f} s"
                break
            if not self.px4:
                self.actuate(u)
            self.spin_for(0.004)
            t_px4 += int(DT * 1e6)
            self.world(True, steps_cycle[k % 2])
            # PX4's odometry comes at its own rate: if the sample of the new time is not there yet, step the
            # physics a little more (4 ms at a time) rather than give up
            ok = self.wait_odom_after(t_px4 - 20000, timeout=1.0)
            for _ in range(10):
                if ok:
                    break
                self.world(True, 1)
                ok = self.wait_odom_after(t_px4 - 20000, timeout=1.0)
            if not ok:
                end = "no odometry after a step"
                break
            t_px4 = max(t_px4, self.odom.timestamp) if self.odom.timestamp - t_px4 < 20000 else t_px4
            if k % 200 == 0:
                self.get_logger().info(f"t = {t:6.1f} s ({phase}), h {air.h:.1f} m, V {air.V:.1f} m/s, wp {wp}")
        log.close()
        self.gust(None)
        if self.conn is not None:
            self.conn.write(json.dumps(dict(mode="end")) + "\n")
            self.conn.flush()
        self.command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1, 4, 3)      # loiter
        self.world(False)
        self.spin_for(1.0)
        self.get_logger().info(f"end: {end}")
        return end


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--duration", type=float, default=120.0)
    ap.add_argument("--warm", type=float, default=3.0)
    ap.add_argument("--speed", type=float, default=15.0)
    ap.add_argument("--accept-radius", type=float, default=40.0)
    ap.add_argument("--start-altitude", type=float, default=110.0)
    ap.add_argument("--port", type=int, default=5770)
    ap.add_argument("--controller", choices=("mppi", "px4"), default="mppi")
    ap.add_argument("--model-name", default="advanced_plane_0")
    ap.add_argument("--esc-min", type=float, default=10.0)      # SIM_GZ_EC_MIN1 / MAX1 of airframe 4008
    ap.add_argument("--esc-max", type=float, default=1600.0)
    a = ap.parse_args()
    conn = None
    if a.controller == "mppi":
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("0.0.0.0", a.port))
        srv.listen(1)
        print(f"waiting for the planner on port {a.port}", flush=True)
        sock, addr = srv.accept()
        print(f"planner connected from {addr}", flush=True)
        conn = sock.makefile("rw")
    rclpy.init()
    node = FlyNode(a, conn)
    try:
        end = node.run()
        with open(a.out.replace(".csv", "_end.txt"), "w") as f:
            f.write(end + "\n")
    finally:
        node.world(False)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
