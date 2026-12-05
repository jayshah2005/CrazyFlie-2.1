"""
Relay one Vicon rigid body's pose over the network, for when the Vicon system is only reachable from
the lab computer it is wired to. Run THIS script on that computer; rl_trigger.py on the flight laptop
receives it with --mocap udp --mocap-port PORT.

Needs Python 3 and `pip install motioncapture` on the lab computer (no cflib, no radio). Copy run_log.py
(repo root) next to this script, or run it from a checkout of the repo.
Each datagram: struct '<Id7f' = (frame, send time, x, y, z, qx, qy, qz, qw) in metres and a unit
quaternion, Vicon world frame; position NaN when the body is not tracked in that frame.

Usage (on the lab computer):
  python vicon_relay.py --vicon localhost --body crazyflie --to 192.168.1.23 --port 51001
"""
import argparse
import math
import socket
import struct
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]  # run_log.py next to this script or at the repo root
import run_log  # noqa: E402

log = run_log.setup(__file__)

FMT = '<Id7f'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--vicon', default='localhost', help='Vicon DataStream host (default localhost)')
    ap.add_argument('--body', required=True, help='rigid body (object) name in Vicon Tracker')
    ap.add_argument('--to', required=True, help='IP address of the flight laptop')
    ap.add_argument('--port', type=int, default=51001)
    a = ap.parse_args()

    import motioncapture
    mc = motioncapture.connect('vicon', {'hostname': a.vicon})
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    frame, sent, lost, t0 = 0, 0, 0, time.time()
    log.info('Relaying %r from %s to %s:%d. Ctrl+C stops.', a.body, a.vicon, a.to, a.port)
    while True:
        mc.waitForNextFrame()
        frame += 1
        obj = mc.rigidBodies.get(a.body)
        if obj is None:
            pose = (math.nan,) * 3 + (0.0, 0.0, 0.0, 1.0)
            lost += 1
        else:
            p, q = obj.position, obj.rotation
            pose = (p[0], p[1], p[2], q.x, q.y, q.z, q.w)
        sock.sendto(struct.pack(FMT, frame, time.time(), *pose), (a.to, a.port))
        sent += 1
        if frame % 500 == 0:
            dt = time.time() - t0
            names = ', '.join(mc.rigidBodies.keys()) or 'none'
            log.info('%.0f Hz, %.1f%% frames without %r (bodies seen: %s)', sent / dt, 100 * lost / frame, a.body, names)


if __name__ == '__main__':
    main()
