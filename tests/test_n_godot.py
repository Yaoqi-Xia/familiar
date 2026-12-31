"""Headless client and loopback smoke tests. No camera, model or display required.

Run from the repository root with python -B -m unittest tests.test_n_godot
Set FAMILIAR_GODOT to the Godot 4 executable if it is not found automatically.
"""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
import unittest

import numpy as np

from runtime import transport


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs/007_spatial_memory/live_n"
GODOT = (os.getenv("FAMILIAR_GODOT") or shutil.which("godot4") or shutil.which("godot"))


def sample(i, width):
    height = width*9//16
    rgb = np.full((height, width, 3), i, np.uint8)
    meta = dict(id=i, width=width, height=height, placed=i>1, visible=i>1, x=320, y=180,
                size=24, home=[325, 201], heading=1.8, speed=.3, state="walk", quality="good",
                auto=False, limit=4, distance=1.4, refs=40, inliers=18, age=.1, mode="demo",
                message="测试" if i == 1 else "", ring=[[21, 30], [47, 48], [50, 40]],
                polygon=[], points=[[142, 78], [63, 180]])
    return meta, rgb


@unittest.skipUnless(GODOT, "Godot 4 unavailable. Set FAMILIAR_GODOT to run presentation tests.")
class PresentationTests(unittest.TestCase):
    @contextmanager
    def client(self, port, *extra):
        RUNS.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="test_gui_", dir=RUNS) as tmp:
            log = Path(tmp) / "godot.log"
            command = [str(GODOT), "--headless", "--path", str(ROOT/"godot"), "--max-fps", "60",
                       "--log-file", str(log), "--script", str(ROOT/"tests/n_headless.gd"),
                       "--", "--port", str(port), *extra]
            with (Path(tmp)/"console.log").open("wb") as console:
                proc = subprocess.Popen(command, stdin=subprocess.DEVNULL,
                                        stdout=console, stderr=subprocess.STDOUT)
                try:
                    yield
                    proc.wait(timeout=6)
                finally:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait(timeout=5)
                    text = log.read_text(encoding="utf-8") if log.exists() else "Missing Godot log"
                    self.assertNotIn("ERROR:", text, text)
            self.assertEqual(proc.returncode, 0, text)

    def test_fragmentation_inputs_freeze_and_timeout(self):
        with socket.socket() as server:
            server.bind(("127.0.0.1", 0))
            server.listen(1)
            server.settimeout(10.)
            with self.client(server.getsockname()[1]):
                conn, _ = server.accept()
                with conn, conn.makefile("rb") as reader:
                    conn.settimeout(8.)

                    def send(i):
                        meta, rgb = sample(i, 640 if i%2 else 1280)
                        packet = transport.encode(meta, rgb) + rgb.tobytes()
                        # Break the size prefix and the JSON across render ticks.
                        conn.sendall(packet[:5])
                        sleep(.04)
                        conn.sendall(packet[5:129])
                        sleep(.04)
                        conn.sendall(packet[129:])

                    def expect(kind, **fields):
                        event = json.loads(reader.readline(16385))
                        self.assertEqual(event["type"], kind)
                        for key, value in fields.items():
                            self.assertEqual(event[key], value)
                        return event

                    send(1)
                    expect("ack", id=1)
                    expect("place", id=1, x=320, y=180)
                    send(2)
                    expect("ack", id=2)
                    expect("move", dx=0, dy=1)
                    diagonal = expect("move")
                    for axis in ("dx", "dy"):
                        self.assertAlmostEqual(diagonal[axis], 2**-.5, places=6)
                    expect("move", dx=1, dy=0)
                    expect("move", dx=0, dy=0)
                    expect("key", key="home")
                    send(3)
                    expect("ack", id=3)
                    expect("key", key="verify")
                    expect("check", id=3, x=5, y=15, clean=True)
                    expect("check", id=3, x=10, y=20, clean=False)
                    expect("key", key="stop")
                    # The queued fourth frame must not change the polygon's image ID.
                    send(4)
                    expect("polygon", id=3, points=[[50, 50], [150, 50], [140, 100]])
                    expect("ack", id=4)
                    for key in ("reset", "route", "stop", "auto", "limit"):
                        expect("key", key=key)
                    sleep(2.8)
                    send(5)
                    expect("ack", id=5)
                    expect("key", key="quit")
                    meta, rgb = sample(6, 640)
                    conn.sendall(transport.encode(meta, rgb) + rgb.tobytes())
                    expect("ack", id=6)

    def test_production_link_round_trip(self):
        # Timing is informational. Scheduling and headless rendering vary across hosts.
        link = transport.Link(0)
        try:
            with self.client(link.port, "--last-id", "120"):
                link.connect(timeout=10.)
                i = 0
                for width in (640, 1280):
                    elapsed = []
                    for _ in range(60):
                        i += 1
                        meta, rgb = sample(i, width)
                        start = perf_counter()
                        self.assertTrue(link.present(meta, rgb))
                        event = link.events.get(timeout=6.)
                        self.assertEqual((event["type"], event["id"]), ("ack", i))
                        self.assertGreaterEqual(event["fps"], 0)
                        elapsed.append((event["received"] - start)*1000.)
                    ms = np.percentile(elapsed[5:], [50, 95])
                    print(f"Headless {width}px ACK p50 {ms[0]:.2f} ms, p95 {ms[1]:.2f} ms")
                self.assertEqual(link.events.get(timeout=6.)["key"], "quit")
                self.assertEqual((link.acks, link.mismatches), (120, 0))
        finally:
            link.close()


if __name__ == "__main__":
    unittest.main()
