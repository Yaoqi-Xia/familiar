"""Run python -B -m unittest tests.test_o_godot from the repository root."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from runtime.transport import Link
from tests.test_n_godot import GODOT, ROOT, sample


@unittest.skipUnless(GODOT, "Set FAMILIAR_GODOT to the Godot 4 binary")
class SpatialViewTests(unittest.TestCase):
    def test_operator_placement_views_occlusion_and_legacy(self):
        link = Link(0)
        self.addCleanup(link.close)
        views = ("rgb", "rgb", "rgb", "depth", "normal", "height", "walk", "cloud", "rgb", None)
        with tempfile.TemporaryDirectory(dir=ROOT/"runs") as folder:
            log = Path(folder)/"godot.log"
            cmd = [str(GODOT), "--headless", "--path", str(ROOT/"godot"),
                   "--max-fps", "60", "--log-file", str(log),
                   "--script", str(ROOT/"tests/o_headless.gd"), "--", "--port", str(link.port)]
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                link.connect(timeout=8.)
                for i, view in enumerate(views, 1):
                    data, rgb = sample(i, 1280 if i%2 else 640)
                    if view:
                        data.update(spatial=dict(view=view, ready=i>1, fps=4., age=.2, status="",
                                                 occlusion=i>=3, trial=""),
                                    occluders=[[320,160,332,161],[321,161,331,162]])
                    self.assertTrue(link.present(data, rgb))
                    ack = link.events.get(timeout=4.)
                    self.assertEqual((ack["type"], ack["id"]), ("ack", i))
                    event = link.events.get(timeout=4.)
                    if i in (1,9):
                        self.assertEqual((event["type"], event["id"], event["x"], event["y"]),
                                         ("place", i, 305., 202.))
                    else:
                        key = "quit" if i == 10 else "occlude" if i == 2 else "view"
                        self.assertEqual((event["type"], event["key"]), ("key", key))
                self.assertEqual((link.acks, link.mismatches), (10, 0))
                proc.wait(timeout=4.)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=4.)
                output = log.read_text(encoding="utf-8")
                self.assertNotIn("ERROR:", output, output)
            self.assertEqual(proc.returncode, 0)
