"""Paced hardware-in-the-loop run: the sim renders one frame at a time and waits for Northstar-CV.

Time is the MCB clock in integer microseconds, advanced in fixed ticks. Per frame:

1. Render at mid-exposure and record ground truth for that instant.
2. At the frame's arrival time (end of exposure + GigE transfer), deliver every UART byte that
   has arrived by then, send the frame, and wait for Northstar-CV's ack.
3. The ack reports how long Northstar-CV really took. Its aim command reaches the MCB at
   arrival + processing + UART time, and the turret reacts from then on.

Before the first frame (while Northstar-CV starts up and waits for the robot ID) the virtual MCB
runs in real time.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from nssim.camera import CameraModel, FrameHeader, FrameServer, LinkModel, Optics, apply_optics, default_camera, mosaic_rggb
from nssim.camera.optics import add_sensor_noise
from nssim.camera.stream import pack_frame
from nssim.mcb import McbConfig, TurretState, VirtualMcb
from nssim.mcb.link import UartLink
from nssim.mcb.turret import TurretConfig, TurretModel
from nssim.bus import Bus
from nssim.metrics import frame_errors
from nssim.protocol import Frame, FrameDecoder, MsgType, describe, encode_frame
from nssim.sim.assets import FLOOR_TOP_Z, TrAssets
from nssim.sim.projection import project
from nssim.sim.robot_constants import RobotConstants
from nssim.sim.scene import Appearance, ArenaScene
from nssim.sim.shooter import Shooter
from nssim.sim.targets import Motion, Target, TargetSpec, light_bar_corners
from nssim.sim.terrain import DRIVABLE, Terrain
from nssim.telemetry import TelemetryReceiver


class RunHooks(Protocol):
    """Lets an interactive session (e.g. ``nssim drive``) ride along with the paced loop."""

    stop_requested: bool

    def tick(self, runner: "Runner", t: float, dt: float) -> None:
        """Every MCB tick, before the turret and targets advance to time t."""

    def frame_delivered(self, runner: "Runner", frame: "_PendingFrame") -> None:
        """After Northstar-CV has acked a frame (its telemetry is in ``runner.latest``)."""


@dataclass
class TargetConfig:
    spec: TargetSpec = field(default_factory=TargetSpec)
    motion: Motion = field(default_factory=Motion)


@dataclass
class RunConfig:
    name: str = "run"
    duration_s: float = 5.0  # math.inf runs until a hook stops it
    fps: float = 1e6 / 6000  # camera frame rate in sim time
    exposure_us: int = 2000
    link: LinkModel = field(default_factory=LinkModel)
    camera: CameraModel = field(default_factory=default_camera)
    optics: Optics = field(default_factory=Optics)
    appearance: Appearance = field(default_factory=Appearance)
    tick_us: int = 1000
    shooter_base_xy: list[float] = field(default_factory=lambda: [-1.5, 0.0])
    initial_aim: str | list[float] | None = None  # target name to face at t=0, or [yaw, pitch]
    initial_aim_offset_deg: list[float] = field(default_factory=lambda: [0.0, 0.0])  # turned this much more (yaw, pitch)
    # [(from time s, target name), ...]: the turret points at these targets in turn and ignores the
    # CV's aim, so what the camera sees doesn't depend on the tracker (for recordings to replay).
    aim_script: list[tuple[float, str]] = field(default_factory=list)
    turret: TurretConfig = field(default_factory=TurretConfig)
    # Ground the robots drive on: "flat" (the floor), "field" (TR's field with its platform and ramps)
    # or "highland" (a made-up 0.5 m highland with a 20 degree ramp, not rendered; Terrain.highland).
    terrain: str = "flat"
    mcb: McbConfig = field(default_factory=McbConfig)
    targets: list[TargetConfig] = field(default_factory=lambda: [TargetConfig()])
    frame_port: int = 5600
    uart_port: int = 5760
    telemetry_port: int = 5800
    # Lossless zlib on the frame stream. Worth it where the link is slow (Docker Desktop's
    # host->container path manages ~15 MB/s); off for a real GigE link to the Jetson.
    compress_frames: bool = True
    connect_timeout_s: float = 300.0
    ack_timeout_s: float = 30.0



def make_terrain(kind: str, assets: TrAssets) -> Terrain | None:
    if kind == "flat":
        return None
    if kind == "field":
        return Terrain.field(assets, FLOOR_TOP_Z)
    if kind == "highland":
        return Terrain.highland(FLOOR_TOP_Z)
    raise ValueError(f"unknown terrain {kind!r} (flat, field, highland)")


def _segment_hits_box(a: np.ndarray, b: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> bool:
    """Does the segment a->b pass through the axis-aligned box [lo, hi]? (slab test; the last 2 cm
    before b don't count, so a plate's own mounting can't hide it)"""
    d = b - a
    length = float(np.linalg.norm(d))
    if length < 1e-6:
        return False
    t0, t1 = 0.0, 1.0 - 0.02 / length
    for k in range(3):
        if abs(d[k]) < 1e-9:
            if a[k] < lo[k] or a[k] > hi[k]:
                return False
            continue
        ta, tb = (lo[k] - a[k]) / d[k], (hi[k] - a[k]) / d[k]
        t0, t1 = max(t0, min(ta, tb)), min(t1, max(ta, tb))
        if t0 > t1:
            return False
    return True

@dataclass
class _PendingFrame:
    seq: int
    capture_us: int
    render_us: int
    arrival_us: int
    bayer: np.ndarray
    gt: dict
    develop_ms: dict = field(default_factory=dict)  # wall time spent making the image


def frame_events(record: dict, yaw_offset, det: dict | None, track: dict | None) -> list[tuple[str, float, dict]]:
    """The bus events for one delivered frame (a frames.jsonl record): its timing, the truth at its
    capture, and the CV's errors on it (``det`` / ``track``: its telemetry for this frame, if any).
    Shared by live runs and replays, so both show the same."""
    t = record["capture_us"] / 1e6
    aim_us = record.get("aim_us")
    timing = {
        "seq": record["seq"],
        "arrival_ms": (record["arrival_us"] - record["capture_us"]) / 1e3,
        "processing_ms": record["processing_us"] / 1e3,
        "aim_ms": None if aim_us is None else (aim_us - record["capture_us"]) / 1e3,  # capture -> aim at the MCB
        "image_bytes": record.get("image_bytes"),
        "wall_ms": record.get("wall_ms", {}),
    }
    gt = record["gt"]
    base = np.asarray(gt["base_world"], float)
    pivot = base + np.asarray(yaw_offset, float)
    targets = []
    for target in gt["targets"]:
        center = np.asarray(target["center_base"], float) + base
        targets.append({
            "name": target["name"],
            "number": target["number"],
            "center": center,
            "velocity": target["velocity"],
            "spin": target["spin"],
            "omega": target["omega"],
            "bearing": float(np.arctan2(center[1] - pivot[1], center[0] - pivot[0])),
            "distance": float(np.linalg.norm(center[:2] - pivot[:2])),
        })
    truth = {"seq": record["seq"], "turret": gt["turret"], "base": base, "targets": targets}
    return [("frame", t, timing), ("truth", t, truth), ("metrics", t, frame_errors(record, det, track))]


def _json_default(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    raise TypeError(type(obj))


class Runner:
    def __init__(self, config: RunConfig, constants: RobotConstants, out_dir: Path, assets: TrAssets | None = None):
        self.config = config
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.assets = assets or TrAssets()
        self.shooter = Shooter(constants, [*config.shooter_base_xy, FLOOR_TOP_Z])
        self.terrain = make_terrain(config.terrain, self.assets)
        self.targets = {tc.spec.name: Target(tc.spec, tc.motion, FLOOR_TOP_Z, self.terrain) for tc in config.targets}
        self.scene = ArenaScene(self.assets, config.camera, config.appearance)
        for tc in config.targets:
            self.scene.add_target(tc.spec)

        yaw, pitch = self._initial_aim()
        self.turret = TurretModel(yaw, pitch, config.turret)
        self.mcb = VirtualMcb(config.mcb)
        self.link = UartLink(port=config.uart_port)
        self.frames = FrameServer(port=config.frame_port)
        self.telemetry = TelemetryReceiver(port=config.telemetry_port)
        self._rx_decoder = FrameDecoder()
        self._tx_decoder = FrameDecoder()  # re-reads what the MCB sends, for the logs and the bus
        self._pending_rx: list[tuple[int, Frame, bytes]] = []  # (apply at MCB us, frame, its bytes)
        self.bus = Bus()  # everything that happens, for the dashboard (see bus.py)
        self._aims_received = 0
        self.mcb_us = config.mcb.boot_offset_us
        self.base_velocity = np.zeros(2)  # our chassis, world xy (only nonzero when driven)
        self.latest: dict[str, dict] = {}  # newest telemetry message of each type
        self._files = {
            name: open(self.out_dir / f"{name}.jsonl", "w")
            for name in ("frames", "telemetry", "events", "uart")
        }

    # --- setup -----------------------------------------------------------------------------

    def _initial_aim(self) -> tuple[float, float]:
        aim = self.config.initial_aim
        if isinstance(aim, str):
            yaw, pitch = self.shooter.aim_at(self.targets[aim].state(0.0).center)
        elif aim is not None:
            yaw, pitch = float(aim[0]), float(aim[1])
        else:
            yaw, pitch = 0.0, 0.0
        dyaw, dpitch = self.config.initial_aim_offset_deg
        return yaw + math.radians(dyaw), pitch + math.radians(dpitch)

    def _hello(self) -> dict:
        cam = self.config.camera
        return {
            "mode": "paced",
            "width": cam.width,
            "height": cam.height,
            "pixel_format": "BayerRG8",
            "K": cam.K,
            "dist": cam.dist,
            "exposure_us": self.config.exposure_us,
            "fps": self.config.fps,
            "scenario": self.config.name,
        }

    # --- helpers -----------------------------------------------------------------------------

    def _turret_state(self) -> TurretState:
        return TurretState(
            yaw=self.turret.yaw,
            pitch=self.turret.pitch,
            yaw_rate=self.turret.yaw_rate,
            chassis_vel_x=float(self.base_velocity[0]),
            chassis_vel_y=float(self.base_velocity[1]),
        )

    def _mcb_tx(self) -> None:
        for queued_us, data in self.mcb.poll_tx(self.mcb_us, self._turret_state()):
            self._to_cv(queued_us, data)

    def _to_cv(self, queued_us: int, data: bytes) -> None:
        """An MCB message onto the UART; logged at the time its last byte reaches the CV."""
        odometry_ts = queued_us if data[5] == MsgType.ODOMETRY else None
        arrives_us = self.link.queue(queued_us, data, odometry_ts)
        for frame in self._tx_decoder.feed(data):
            self._uart_event("mcb_to_cv", arrives_us, frame, len(data))

    def _from_cv(self, apply_us: int, frame: Frame, data: bytes) -> None:
        """A CV message reaching the MCB at ``apply_us``, and whatever the MCB answers."""
        self._uart_event("cv_to_mcb", apply_us, frame, len(data))
        for queued_us, reply in self.mcb.feed_rx(data, apply_us):
            self._to_cv(queued_us, reply)

    def _uart_event(self, direction: str, t_us: float, frame: Frame, size: int) -> None:
        name, fields = describe(frame)
        record = {"dir": direction, "type": name, "seq": frame.seq, "fields": fields, "bytes": size}
        self._log("uart", {"mcb_us": int(t_us), **record})
        self.bus.publish("uart", t_us / 1e6, record)

    def _log(self, name: str, record: dict) -> None:
        self._files[name].write(json.dumps(record, default=_json_default) + "\n")

    def _event(self, what: str, **fields) -> None:
        self._log("events", {"mcb_us": self.mcb_us, "event": what, **fields})
        print(f"[nssim] {what} {fields if fields else ''}", flush=True)

    def _drain_telemetry(self) -> None:
        now = time.time()
        for msg in self.telemetry.poll():
            msg["_rx_wall"] = now
            self._log("telemetry", msg)
            self.latest[msg.get("type", "?")] = msg
            self.bus.publish(f"cv.{msg.get('type', '?')}", self.mcb_us / 1e6, msg)

    def _collect_rx(self) -> list[tuple[Frame, bytes]]:
        """Complete frames the CV has written so far, with their bytes for the MCB."""
        data = self.link.recv()
        frames = []
        for frame in self._rx_decoder.feed(data):
            if frame.msg_type == MsgType.TURRET_AIM_DATA:
                self._aims_received += 1
            frames.append((frame, encode_frame(frame.msg_type, frame.payload, frame.seq)))
        return frames

    # --- phases ------------------------------------------------------------------------------

    def _startup(self) -> None:
        """Real-time MCB until Northstar-CV has connected its frame stream."""
        self._event("waiting for Northstar-CV (UART)", port=self.link.port)
        deadline = time.monotonic() + self.config.connect_timeout_s
        while not self.link.accept(timeout=0.5):
            if time.monotonic() > deadline:
                raise TimeoutError("Northstar-CV never connected to the UART link")
        self._event("UART connected; waiting for the frame stream", port=self.frames.port)

        last_wall = time.monotonic()
        while not self.frames.connected:
            now_wall = time.monotonic()
            self.mcb_us += int((now_wall - last_wall) * 1e6)
            last_wall = now_wall
            self._mcb_tx()
            self.link.flush(self.mcb_us)
            for frame, data in self._collect_rx():
                self._from_cv(self.mcb_us, frame, data)
            self._drain_telemetry()
            try:
                self.frames.accept(self._hello(), timeout=0)  # non-blocking poll
            except (BlockingIOError, TimeoutError):
                pass
            if time.monotonic() > deadline:
                raise TimeoutError("Northstar-CV never connected its frame stream")
            time.sleep(0.0005)
        self._event("frame stream connected; starting paced run")

    def _ground_truth(self, t: float):
        """(ground-truth record, camera pose, target states) at scenario time t."""
        cam = self.config.camera
        cam_pose = self.shooter.camera(self.turret.yaw, self.turret.pitch)
        base = self.shooter.base_xyz
        targets = []
        states = {name: target.state(t) for name, target in self.targets.items()}
        for name, target in self.targets.items():
            state = states[name]
            spec = target.spec
            bars = self.assets.plate_geometry(spec.panel).bars
            plates = []
            for i, plate in enumerate(state.plates):
                corners = light_bar_corners(plate, bars.half_spacing, bars.half_height)
                facing = float(plate.R[:, 0] @ (cam_pose.p - plate.p)) > 0
                plates.append(
                    {
                        "index": i,
                        "center_base": plate.p - base,
                        "normal": plate.R[:, 0],
                        "facing": facing,
                        "occluded": self._occluded(cam_pose.p, plate.p, name, states),
                        "corners_px": project(cam, cam_pose, corners),
                    }
                )
            targets.append(
                {
                    "name": name,
                    "number": spec.number,
                    "center_base": state.center - base,
                    # The base frame moves with our robot (axes stay world-aligned).
                    "velocity": state.velocity - self.base_velocity,
                    "spin": state.spin,
                    "omega": state.omega,
                    "radius_high": spec.radius_high,
                    "radius_low": spec.radius_low,
                    "z_offset": state.z_offset,  # signed: plates 0 and 2 sit this far above the center
                    "ground_z": state.ground_z - base[2],
                    "up": state.tilt[:, 2],  # the chassis' up axis (tilted on a slope)
                    "plates": plates,
                }
            )
        gt = {
            "t": t,
            "turret": {"yaw": self.turret.yaw, "pitch": self.turret.pitch, "yaw_rate": self.turret.yaw_rate},
            "base_world": base,
            "camera_world": {"p": cam_pose.p, "R": cam_pose.R},
            "targets": targets,
        }
        return gt, cam_pose, states

    def _occluded(self, eye: np.ndarray, point: np.ndarray, owner: str, states: dict) -> bool:
        """Does another robot, or a field element, stand in the line of sight to a plate? (Robots as
        vertical cylinders the size of their plate ring; field elements as their bounding boxes, which
        is exact for the boxes, barriers and walls and generous for the ramps.)"""
        for name, (lo, hi) in getattr(self.scene, "obstacles", {}).items():
            if self.terrain is not None and name in DRIVABLE:
                continue  # the ramps' surface, below
            if _segment_hits_box(eye, point, lo, hi):
                return True
        if self.terrain is not None and self.terrain.name == "field":
            for f in np.linspace(0.05, 0.95, 40)[:-1]:
                q = eye + f * (point - eye)
                if q[2] < self.terrain.raw_height(q[:2]):
                    return True
        sight = point[:2] - eye[:2]
        length = float(np.linalg.norm(sight))
        if length < 1e-6:
            return False
        sight /= length
        for name, state in states.items():
            if name == owner:
                continue
            spec = self.targets[name].spec
            rel = state.center[:2] - eye[:2]
            along = float(rel @ sight)
            if 0.0 < along < length and abs(rel[0] * sight[1] - rel[1] * sight[0]) < (spec.radius_high + spec.radius_low) / 2:
                return True
        return False

    def _deliver(self, frame: _PendingFrame) -> None:
        self.link.flush(frame.arrival_us)
        watermark = self.link.last_delivered_odometry_ts
        cam = self.config.camera
        header = FrameHeader(
            seq=frame.seq,
            capture_mcb_us=frame.capture_us,
            exposure_us=self.config.exposure_us,
            arrival_delay_us=frame.arrival_us - frame.capture_us,
            width=cam.width,
            height=cam.height,
            odom_watermark_mcb_us=-1 if watermark is None else watermark,
        )
        aims_before = self._aims_received
        wall_pack = time.perf_counter()
        message = pack_frame(header, frame.bayer, compress=self.config.compress_frames)
        wall0 = time.perf_counter()
        self.frames.send_packed(message)
        wall_sent = time.perf_counter()
        seq, processing_us = self.frames.recv_ack(timeout=self.config.ack_timeout_s)
        wall_ack = time.perf_counter()
        if seq != frame.seq:
            raise RuntimeError(f"ack for frame {seq}, expected {frame.seq}")

        # The aim for this frame was written to the UART just before the ack; give socat a moment.
        rx = self._collect_rx()
        deadline = time.perf_counter() + 0.5
        while self._aims_received == aims_before:
            if not self.link.wait_readable(deadline - time.perf_counter()):
                break
            rx += self._collect_rx()
        wall_aim = time.perf_counter()
        apply_base = frame.arrival_us + processing_us
        aim_us = None
        for rx_frame, data in rx:
            apply_us = apply_base + int(len(data) * self.link.byte_us)
            self._pending_rx.append((apply_us, rx_frame, data))
            if rx_frame.msg_type == MsgType.TURRET_AIM_DATA and aim_us is None:
                aim_us = apply_us
        self._drain_telemetry()
        record = {
                "seq": frame.seq,
                "capture_us": frame.capture_us,
                "render_us": frame.render_us,
                "arrival_us": frame.arrival_us,
                "processing_us": processing_us,
                "wall_roundtrip_ms": (wall_ack - wall0) * 1e3,
                "image_bytes": header.image_bytes,
                "wall_ms": {
                    **frame.develop_ms,
                    "pack": (wall0 - wall_pack) * 1e3,
                    "send": (wall_sent - wall0) * 1e3,
                    "ack": (wall_ack - wall_sent) * 1e3,
                    "aim": (wall_aim - wall_ack) * 1e3,
                },
                "aim_received": self._aims_received > aims_before,
                "aim_us": aim_us,  # when this frame's aim reached the MCB
                "gt": frame.gt,
        }
        self._log("frames", record)
        if self.bus.active:
            self._publish_frame(frame, record, aim_us)

    def _publish_frame(self, frame: _PendingFrame, record: dict, aim_us: int | None) -> None:
        def this_frame(kind: str) -> dict | None:
            msg = self.latest.get(kind)
            return msg if msg is not None and msg.get("seq") == frame.seq else None

        for topic, t, data in frame_events(record, self.shooter.constants.yaw_offset, this_frame("det"), this_frame("track")):
            self.bus.publish(topic, t, data)

    def _publish_run(self) -> None:
        cfg = self.config
        self.bus.publish("run", self.mcb_us / 1e6, {
            "name": cfg.name,
            "fps": cfg.fps,
            "exposure_us": cfg.exposure_us,
            "camera": {"width": cfg.camera.width, "height": cfg.camera.height},
            "targets": [
                {"name": tc.spec.name, "number": tc.spec.number, "panel": tc.spec.panel,
                 "radius": (tc.spec.radius_high + tc.spec.radius_low) / 2, "plate_height": tc.spec.z_offset}
                for tc in cfg.targets
            ],
        })

    def run(self, hooks: RunHooks | None = None) -> Path:
        cfg = self.config
        try:
            self._startup()
            self._publish_run()
            t0_us = self.mcb_us
            period_us = int(round(1e6 / cfg.fps))
            half_exposure = cfg.exposure_us // 2
            link_free_us = 0
            seq = 0
            next_render_us = t0_us + period_us - half_exposure
            pending: list[_PendingFrame] = []
            frame_bytes = cfg.camera.width * cfg.camera.height
            end_us = t0_us + cfg.duration_s * 1e6  # float, so an infinite duration works
            wall_start = time.perf_counter()

            while self.mcb_us < end_us and not (hooks and hooks.stop_requested):
                self.mcb_us += cfg.tick_us
                t = (self.mcb_us - t0_us) / 1e6
                if hooks is not None:
                    hooks.tick(self, t, cfg.tick_us / 1e6)

                # CV -> MCB messages that have arrived by now (aims, ALIVE, ...).
                due = [p for p in self._pending_rx if p[0] <= self.mcb_us]
                if due:
                    self._pending_rx = [p for p in self._pending_rx if p[0] > self.mcb_us]
                    for apply_us, rx_frame, data in due:
                        self._from_cv(apply_us, rx_frame, data)

                aim = self.mcb.aim_state
                setpoint = (aim.aim.yaw, aim.aim.pitch) if aim.updated else None
                if cfg.aim_script:
                    name = [n for t_from, n in cfg.aim_script if t_from <= t][-1:] or [cfg.aim_script[0][1]]
                    setpoint = self.shooter.aim_at(self.targets[name[0]].state(t).center)
                self.turret.step(cfg.tick_us / 1e6, setpoint)
                self._mcb_tx()

                if self.mcb_us >= next_render_us:
                    w0 = time.perf_counter()
                    gt, cam_pose, states = self._ground_truth(t)
                    w1 = time.perf_counter()
                    rgb = self.scene.render(cam_pose, states)
                    w2 = time.perf_counter()
                    bayer = add_sensor_noise(mosaic_rggb(apply_optics(rgb, cfg.optics)), cfg.optics, seq)
                    w3 = time.perf_counter()
                    capture_us = next_render_us + half_exposure
                    start = max(capture_us, link_free_us)
                    link_free_us = start + cfg.link.transfer_us(frame_bytes)
                    develop = {"ground_truth": (w1 - w0) * 1e3, "render": (w2 - w1) * 1e3, "optics": (w3 - w2) * 1e3}
                    pending.append(_PendingFrame(seq, capture_us, self.mcb_us, link_free_us, bayer, gt, develop))
                    seq += 1
                    next_render_us += period_us

                while pending and pending[0].arrival_us <= self.mcb_us:
                    frame = pending.pop(0)
                    self._deliver(frame)
                    if hooks is not None:
                        hooks.frame_delivered(self, frame)

                self.link.flush(self.mcb_us)

            wall = time.perf_counter() - wall_start
            self._event("done", frames=seq, sim_s=round((self.mcb_us - t0_us) / 1e6, 3), wall_s=round(wall, 2))
        finally:
            for f in self._files.values():
                f.close()
            self.frames.close()
            self.link.close()
            self.telemetry.close()
            (self.out_dir / "config.json").write_text(json.dumps(asdict(cfg), default=_json_default, indent=2))
        return self.out_dir
