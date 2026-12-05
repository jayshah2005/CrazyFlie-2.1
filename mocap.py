"""
Motion capture for rl_trigger.py: stream a rigid body's pose to the Crazyflie as external pose.

A background thread reads the rigid body from the motion-capture system, sends its position
and orientation to the drone with cf.extpos.send_extpose (the Kalman estimator fuses it, as it
fused the Lighthouse before), and keeps every sample for a ground-truth log.

Sources:
  vicon  Vicon DataStream through Bitcraze's `motioncapture` package (pip install motioncapture);
         positions in metres, orientation as a quaternion, in the Vicon world frame.
  fake   no hardware: a fixed pose (optionally with dropouts), to test the pipeline.

The drone's yaw 0 becomes the motion-capture x axis: define the rigid body with x = drone
forward and z = up, and the room with z up, x along the direction the patterns should face.
"""
from __future__ import annotations

import math
import threading
import time

COLUMNS = ['wall_s', 'frame', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw', 'yaw_deg', 'sent']


def yaw_deg(qx, qy, qz, qw):
    """Yaw (rotation about z) of a quaternion, in degrees."""
    return math.degrees(math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)))


class ViconSource:
    """Reads one rigid body from a Vicon DataStream server (through `motioncapture`)."""

    def __init__(self, host, body):
        try:
            import motioncapture  # noqa: PLC0415 - optional dependency, only for --mocap vicon
        except ImportError as exc:
            raise RuntimeError('--mocap vicon needs the motioncapture package: '
                               'pip install motioncapture') from exc
        self.body = body
        self.mc = motioncapture.connect('vicon', {'hostname': host})
        self.frame = 0

    def next(self):
        """Block until the next frame; return (x, y, z, qx, qy, qz, qw), or None if the body is
        not in the frame (occluded or not tracked)."""
        self.mc.waitForNextFrame()
        self.frame += 1
        obj = self.mc.rigidBodies.get(self.body)
        if obj is None:
            return None
        p, q = obj.position, obj.rotation
        pose = (float(p[0]), float(p[1]), float(p[2]), float(q.x), float(q.y), float(q.z), float(q.w))
        return None if any(math.isnan(v) for v in pose) else pose

    def names(self):
        """Rigid bodies in the current frame (to help when --mocap-body is wrong)."""
        return list(self.mc.rigidBodies.keys())


class UdpSource:
    """Poses relayed over the network by tools/vicon_relay.py (run on the computer wired to Vicon).

    Each datagram: struct '<Id7f' = (frame, sender time, x, y, z, qx, qy, qz, qw); NaN position =
    body not tracked. Blocks up to `timeout` s for a datagram; a timeout counts as a lost frame."""
    FMT = '<Id7f'

    def __init__(self, port, timeout=0.05):
        import socket  # noqa: PLC0415
        import struct  # noqa: PLC0415
        self.struct = struct
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(('0.0.0.0', port))
        self.sock.settimeout(timeout)
        self.frame = 0
        self.sender_dt = None  # receive time - sender time of the newest datagram (clock offset + latency)

    def next(self):
        try:
            data, _ = self.sock.recvfrom(64)
        except OSError:
            return None
        frame, sent, *pose = self.struct.unpack(self.FMT, data[:self.struct.calcsize(self.FMT)])
        self.frame = frame
        self.sender_dt = time.time() - sent
        return None if any(math.isnan(v) for v in pose) else tuple(pose)

    def names(self):
        return ['(relayed)']


class FakeSource:
    """Fixed pose at `rate` Hz; drops the body for `drop_s` seconds every `drop_every` s (0 = never)."""

    def __init__(self, pose=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0), rate=100.0, drop_every=0.0, drop_s=0.0):
        self.pose, self.dt, self.drop_every, self.drop_s = pose, 1.0 / rate, drop_every, drop_s
        self.t0 = time.time()
        self.frame = 0

    def next(self):
        time.sleep(self.dt)
        self.frame += 1
        t = time.time() - self.t0
        if self.drop_every and (t % self.drop_every) < self.drop_s:
            return None
        return self.pose

    def names(self):
        return ['fake']


class MocapStream:
    """Background thread: source -> cf.extpos.send_extpose (at most `rate_hz`), plus a sample log."""

    def __init__(self, cf, source, rate_hz=100.0, log=None):
        self.cf, self.source, self.min_dt, self.log = cf, source, 1.0 / rate_hz, log
        self.samples = []          # rows of COLUMNS
        self.last_pose = None      # (wall_s, x, y, z, qx, qy, qz, qw) of the newest valid pose
        self.last_sent = 0.0
        self.frames = 0
        self.lost_frames = 0
        self.error = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name='mocap', daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=1.0)

    def _run(self):
        while not self._stop.is_set():
            try:
                pose = self.source.next()
            except Exception as exc:  # noqa: BLE001 - report, never kill the flight loop
                self.error = exc
                if self.log:
                    self.log.error('Motion capture stream failed: %s', exc)
                return
            now = time.time()
            self.frames += 1
            frame = getattr(self.source, 'frame', self.frames)
            if pose is None:
                self.lost_frames += 1
                self.samples.append([round(now, 4), frame] + [None] * 8 + [0])
                continue
            self.last_pose = (now, *pose)
            sent = 0
            if now - self.last_sent >= 0.8 * self.min_dt:  # 20% slack: a 100 Hz source jitters around 10 ms
                self.cf.extpos.send_extpose(*pose)
                self.last_sent = now
                sent = 1
            self.samples.append([round(now, 4), frame, *(round(v, 5) for v in pose),
                                 round(yaw_deg(*pose[3:]), 2), sent])

    def age(self):
        """Seconds since the last valid pose (inf before the first one)."""
        return time.time() - self.last_pose[0] if self.last_pose else math.inf

    def latest(self):
        """(x, y, z, yaw_deg, age_s) of the newest valid pose, or None."""
        if not self.last_pose:
            return None
        _, x, y, z, qx, qy, qz, qw = self.last_pose
        return x, y, z, yaw_deg(qx, qy, qz, qw), self.age()

    def wait_for_pose(self, timeout=3.0):
        """True once a valid pose arrived within `timeout` s."""
        end = time.time() + timeout
        while time.time() < end:
            if self.age() < 0.1:
                return True
            if self.error:
                return False
            time.sleep(0.02)
        return False

    def summary(self):
        """Frames, lost-frame share and the longest gap between valid poses (s)."""
        times = [s[0] for s in self.samples if s[2] is not None]
        gaps = [b - a for a, b in zip(times, times[1:])]
        dur = (self.samples[-1][0] - self.samples[0][0]) if len(self.samples) > 1 else 0.0
        return {'frames': self.frames, 'rate_hz': self.frames / dur if dur else 0.0,
                'lost_pct': 100.0 * self.lost_frames / self.frames if self.frames else 0.0,
                'longest_gap_s': max(gaps) if gaps else 0.0}
