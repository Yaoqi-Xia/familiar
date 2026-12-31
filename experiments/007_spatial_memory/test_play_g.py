"""Control, observation-isolation and optional MuJoCo integration checks for 007-G."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

if __package__:
    from . import play_g as play
else:
    import play_g as play


def fixture(obs, player):
    render = Mock(return_value=obs)
    player.step.return_value = np.float32([342., 161.]), np.float32([307., 155.]), .8
    return play.Demo(render, player, Path("group_0000.npz"))


class ControlTest(unittest.TestCase):
    def setUp(self):
        self.obs = play.Observation(np.broadcast_to(np.uint8([93, 150, 194]), (360, 640, 3)),
                                    np.zeros(2, dtype="f"), np.float32([320, 160]),
                                    np.float32([304, 154]), np.zeros(4), "BODY")
        self.player = Mock()

    def test_independent_controls_and_normalized_motion(self):
        action, offset = play.controls({"W", "D", "up", "right", "L", "E"}, [0, 0])
        np.testing.assert_allclose(action, [2**-.5, 2**-.5])
        np.testing.assert_allclose(offset, [np.pi/180, np.pi/180, .01, .01])
        np.testing.assert_equal(play.controls({"Q", "J"}, [0, 0])[0], np.zeros(2))
        np.testing.assert_equal(play.controls({"W", "D"}, [0, 0])[1], np.zeros(4))
        for part in play.controls(set("WSADQELJ"), [0, 0]):
            self.assertFalse(part.any())

    def test_drag_consumed_once_and_bounded(self):
        drag = play.Drag()
        drag.event(cv2.EVENT_LBUTTONDOWN, 1, 2, 0, None)
        drag.event(cv2.EVENT_MOUSEMOVE, 30, 22, cv2.EVENT_FLAG_LBUTTON, None)
        drag.event(cv2.EVENT_MOUSEMOVE, 80, 99, cv2.EVENT_FLAG_LBUTTON, None)
        drag.event(cv2.EVENT_LBUTTONUP, 80, 99, 0, None)
        action, change = play.controls(set(), drag.pop())
        np.testing.assert_allclose(np.rad2deg(change[:2]), [1.5, -1.5])
        self.assertFalse(action.any())
        self.assertFalse(drag.pop().any())

    def test_player_inputs_and_display(self):
        demo = fixture(self.obs, self.player)
        rgb, click = self.player.reset.call_args.args
        np.testing.assert_array_equal(rgb, self.obs.rgb)
        np.testing.assert_array_equal(click, self.obs.contact)
        demo.step(play.controls({"D", "E"}, [0, 0]))
        # The requested D was vetoed. The player sees RGB and the actual stop.
        rgb, executed = self.player.step.call_args.args
        np.testing.assert_array_equal(executed, np.zeros(2))
        np.testing.assert_array_equal(rgb, self.obs.rgb)
        self.assertFalse(np.shares_memory(rgb, self.obs.rgb))
        layers = [play.frame(demo, "G2", "REPLAY", *switches)[58:598]
                  for switches in [(True, True, True), (False, True, False),
                                   (True, False, False), (False, False, True), (False, False, False)]]
        np.testing.assert_array_equal(layers[-1], np.broadcast_to([194, 150, 93], layers[-1].shape))
        for marked in layers[:-1]:
            self.assertTrue(np.any(marked != layers[-1]))
        np.testing.assert_array_equal(rgb, self.obs.rgb)
        self.player.step.assert_called_once()

    def test_camera_veto_and_body_veto(self):
        sim = play.Simulation(Mock(), Mock(), Mock(), Mock(), Mock(), Mock())
        sim.pose = Mock()
        sim.safe = Mock(side_effect=[False, False])
        sim.observe = Mock(return_value=self.obs)
        sim.start = sim.world = np.zeros(2)
        sim.offset = np.zeros(4)
        sim.tick = 0
        sim.step(play.controls({"D", "E"}, [0, 0]))
        self.assertEqual(sim.pose.call_count, 2)
        self.assertFalse(sim.offset.any())
        self.assertFalse(sim.world.any())
        action, reason = sim.observe.call_args.args
        self.assertFalse(action.any())
        self.assertEqual(reason, "VIEW+BODY")

    def test_validation_only(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ("val", "test"):
                (root / split).mkdir()
                (root / split / "group_0010.npz").touch()
            self.assertEqual(play.scenes(root), [root / "val" / "group_0010.npz"])

    def test_scripted_route(self):
        demo = fixture(self.obs, self.player)
        summary = play.scripted(demo, "G3")
        self.assertEqual(summary["steps"], 96)
        self.assertEqual(summary["blocked_body"], 96)
        self.assertEqual(self.player.step.call_count, 96)
        self.assertGreater(summary["headless_fps"], 0)

    def test_no_global_keystrokes(self):
        with patch.object(play.ctypes, "WinDLL", create=True) as dll:
            api = dll.return_value
            api.FindWindowW.return_value = 42
            api.GetForegroundWindow.side_effect = (43, 42)
            api.GetAsyncKeyState.side_effect = lambda key: 0x8000 if key in (ord("A"), 37) else 0
            read = play.keyboard()
            self.assertIsNone(read())
            api.GetAsyncKeyState.assert_not_called()
            self.assertEqual(read(), {"A", "left"})

    def test_pause_focus_and_visibility_toggles(self):
        inputs = [set(), {"D"}, {"D"}, None, {"A"}, set(), {"T", "H"}, {"T", "H"},
                  {"pause"}, {"D"}, {"pause"}, {"escape"}]
        self.player.step.return_value = self.obs.contact, self.obs.origin, .8
        with patch.object(play, "keyboard", return_value=Mock(side_effect=inputs)), \
                patch.object(play, "cv2") as ui, patch.object(play, "time") as clock, \
                patch.object(play, "frame") as draw:
            clock.monotonic.side_effect = range(100)
            clock.perf_counter.side_effect = range(100)
            ui.getWindowProperty.return_value = 1
            play.interact(Mock(return_value=self.obs), [Path("group_0000.npz")], 0, Path(),
                          "G2", lambda out, arm: self.player)
        self.assertEqual(self.player.step.call_count, 6)
        self.assertEqual(draw.call_args.args[3:], (False, False, True))
        ui.destroyAllWindows.assert_called_once()

    @unittest.skipUnless((play.RUNS / "data_g" / "val" / "group_0000.npz").exists(),
                         "Requires 007-G validation data")
    def test_real_renderer_rebuilds_initial_frame_and_moves(self):
        path = play.RUNS / "data_g" / "val" / "group_0000.npz"
        with play.Renderer() as render:
            obs = render("reset", path)
            with np.load(path) as f:
                np.testing.assert_allclose(obs.contact, f["xy"][0, 0], atol=.001)
                # A different renderer may round antialiased boundaries differently.
                self.assertLess(np.abs(obs.rgb.astype(float) - f["rgb"][0]).mean(), 1.)
            nxt = render("step", play.controls({"S", "left"}, [0, 0]))
            self.assertGreater(np.linalg.norm(nxt.contact-obs.contact), 1.)
            self.assertGreater(np.linalg.norm(nxt.origin-obs.origin), 1.)
            self.assertTrue(np.any(nxt.rgb != obs.rgb))
            np.testing.assert_array_equal(nxt.action, [0, -1])
            again = render("reset", path)
            np.testing.assert_equal(again.rgb, obs.rgb)


if __name__ == "__main__":
    unittest.main()
