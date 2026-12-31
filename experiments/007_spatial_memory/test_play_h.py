"""Control, display and MuJoCo route tests for 007-H, independent of trained weights."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

if __package__:
    from . import play_h as play
else:
    import play_h as play


class ControlTest(unittest.TestCase):
    def setUp(self):
        self.obs = play.Observation(np.broadcast_to(np.uint8([93, 150, 194]), (360, 640, 3)),
                                    np.zeros(2, dtype="f"), np.float32([320, 160]),
                                    np.float32([740, 154]), 12, "BODY")
        self.player = Mock()
        self.player.step.return_value = dict(xy=np.float32([342., 161.]), confidence=.8, valid=True,
                                             points=np.float32([[61, 169], [22, 104], [400, -5]]),
                                             used=np.array([True, False, False]), memory=31, revisits=2)
        self.path = Path("group_0000.npz")
        self.render = Mock(return_value=self.obs)
        self.demo = play.Demo(self.render, self.player, self.path)

    def test_controls_are_independent(self):
        action, offset = play.controls({"W", "D", "up", "right", "K", "E"}, [0, 0])
        np.testing.assert_allclose(action, [2**-.5, 2**-.5])
        np.testing.assert_allclose(offset, [np.pi/180, np.pi/180, .01, .01])
        for part in play.controls(set("WSADQEJKLTPMBRV"), [0, 0]):
            self.assertFalse(part.any())
        drag = play.Drag()
        drag.event(cv2.EVENT_LBUTTONDOWN, 1, 2, 0, None)
        drag.event(cv2.EVENT_MOUSEMOVE, 80, 99, cv2.EVENT_FLAG_LBUTTON, None)
        drag.event(cv2.EVENT_LBUTTONUP, 80, 99, 0, None)
        action, offset = play.controls(set(), drag.pop())
        np.testing.assert_allclose(np.rad2deg(offset[:2]), [1.5, -1.5])
        self.assertFalse(action.any())
        self.assertFalse(drag.pop().any())

    def test_model_boundary_and_overlays(self):
        rgb, click = self.player.reset.call_args.args
        np.testing.assert_array_equal(rgb, self.obs.rgb)
        np.testing.assert_array_equal(click, self.obs.contact)
        self.demo.step(play.controls({"D", "E"}, [0, 0]))
        rgb, executed = self.player.step.call_args.args
        np.testing.assert_array_equal(executed, np.zeros(2))
        self.assertFalse(np.shares_memory(rgb, self.obs.rgb))
        blank = play.frame(self.demo, "H2", "LIVE", False, False, False, False)
        self.assertEqual(blank.shape, (720, 960, 3))
        for switches in np.eye(4, dtype=bool):
            marked = play.frame(self.demo, "H2", "LIVE", *switches)
            self.assertTrue(np.any(marked[52:592] != blank[52:592]))
        np.testing.assert_array_equal(rgb, self.obs.rgb)
        self.player.step.assert_called_once()
        self.assertFalse(play.visible(self.obs.origin))
        self.assertFalse(play.visible(np.array([np.nan, 40])))

    def test_erase_does_not_reseed(self):
        self.demo.step(None)
        self.demo.erase()
        self.demo.erase()
        self.assertEqual(self.demo.erased_at, 1)
        self.player.erase.assert_called_once_with()
        self.player.reset.assert_called_once()
        self.demo.reset(self.path)
        self.assertIsNone(self.demo.erased_at)
        self.demo.erase()
        self.assertEqual(self.player.erase.call_count, 2)

    def test_scripted_route_scores_invalid_steps_and_erases_halfway(self):
        self.player.step.return_value["valid"] = False
        summary = play.scripted(self.demo, "H3")
        self.assertEqual(summary["steps"], self.obs.period)
        self.assertEqual(summary["erased_after"], 6)
        self.assertEqual(summary["offscreen_steps"], self.obs.period)
        self.assertEqual(summary["valid_steps"], 0)
        self.assertAlmostEqual(summary["mean_px"], np.linalg.norm([22., 1.]), places=5)
        self.assertEqual(self.player.step.call_count, self.obs.period)
        self.assertGreater(summary["headless_fps"], 0)
        self.player.erase.assert_called_once()

    def test_scripted_keep_start(self):
        summary = play.scripted(self.demo, "H4", True)
        self.assertIsNone(summary["erased_after"])
        self.player.erase.assert_not_called()

    def test_camera_veto_preserves_contact_only(self):
        sim = play.Simulation(*[Mock() for _ in range(7)])
        sim.pose = Mock()
        sim.observe = Mock(return_value=self.obs)
        sim.current = np.zeros(3), np.eye(3)
        sim.eye, sim.axes = np.zeros((1, 3)), np.eye(3)[None]
        sim.angles = np.zeros(3)
        sim.start, sim.world = np.ones(2), np.zeros(2)
        sim.offset, sim.tick = np.zeros(4), 0
        sim.safe = Mock(return_value=True)
        sim.step(play.controls({"K"}, [0, 0]))
        sim.safe.assert_called_once()
        np.testing.assert_equal(sim.safe.call_args.args[0], sim.world)
        self.assertEqual(sim.offset[2], .01)
        sim.safe.return_value = False
        sim.step(play.controls({"D", "E"}, [0, 0]))
        self.assertFalse(sim.world.any())
        self.assertEqual(sim.offset[3], 0)
        action, reason = sim.observe.call_args.args
        self.assertFalse(action.any())
        self.assertEqual(reason, "VIEW+BODY")

    def test_validation_only(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ("pilot", "train", "val", "test", "long"):
                (root / split).mkdir()
                (root / split / "group_0010.npz").touch()
            self.assertEqual(play.scenes(root), [root / "val" / "group_0010.npz"])

    def test_no_global_keystrokes(self):
        with patch.object(play.ctypes, "WinDLL", create=True) as dll:
            api = dll.return_value
            api.FindWindowW.return_value = 42
            api.GetForegroundWindow.side_effect = (43, 42)
            api.GetAsyncKeyState.side_effect = lambda key: 0x8000 if key in (ord("L"), ord("B"), 37) else 0
            read = play.keyboard()
            self.assertIsNone(read())
            api.GetAsyncKeyState.assert_not_called()
            self.assertEqual(read(), {"L", "B", "left"})

    def test_controls_pause_and_erase(self):
        inputs = [set(), {"D"}, {"D"}, None, {"A"}, set(), {"T", "M", "P", "L"}, {"B"}, {"B"},
                  {"pause"}, {"D"}, {"pause"}, {"V"}, {"escape"}]
        with patch.object(play, "keyboard", return_value=Mock(side_effect=inputs)), \
                patch.object(play, "cv2") as ui, patch.object(play, "time") as clock, \
                patch.object(play, "frame") as draw:
            clock.monotonic.side_effect = range(100)
            clock.perf_counter.side_effect = range(100)
            ui.getWindowProperty.return_value = 1
            play.interact(self.render, [self.path], 0, Path(), "H2", lambda out, arm: self.player)
        self.player.erase.assert_called_once()
        self.assertEqual(self.player.step.call_count, 8)
        self.assertEqual(draw.call_args.args[2:], ("REPLAY", False, False, False, False))
        ui.destroyAllWindows.assert_called_once()


DATA = play.RUNS / "data_h"
SPLIT = "val" if (DATA / "val" / "group_0000.npz").exists() else "pilot"


@unittest.skipUnless((DATA / SPLIT / "group_0000.npz").exists(), "Requires 007-H scene data")
class RenderTest(unittest.TestCase):
    def test_real_renderer_offscreen_replay(self):
        path = DATA / SPLIT / "group_0000.npz"
        with play.Renderer() as render, np.load(path) as f:
            initial = render("reset", path)
            xy, anchor, rgb = f["xy"], f["anchor"], f["rgb"]
            outside = 0
            for i in range(len(xy)):
                obs = initial if i == 0 else render("step", None)
                np.testing.assert_allclose(obs.contact, xy[i], atol=.001)
                np.testing.assert_allclose(obs.origin, anchor[i], atol=.001)
                self.assertTrue(play.visible(obs.contact))
                outside += int(not play.visible(obs.origin))
                if i % 24 == 0:
                    self.assertLess(np.abs(obs.rgb.astype(float) - rgb[i]).mean(), 1.)
            self.assertGreater(outside, 0)
            again = render("reset", path)
            np.testing.assert_equal(again.rgb, initial.rgb)
            manual = render("step", play.controls({"right"}, [0, 0]))
            self.assertGreater(np.linalg.norm(manual.contact - initial.contact), 1.)
            np.testing.assert_array_equal(manual.action, [0, 0])


if __name__ == "__main__":
    unittest.main()
