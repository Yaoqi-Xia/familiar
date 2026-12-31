"""Headless 007-F controls and isolation tests. No checkpoint or window required."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

if __package__:
    from . import play_f as play
else:
    import play_f as play


class PlayTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.path = self.root / "val" / "clip_0000.npz"
        self.path.parent.mkdir()
        self.rgb = np.broadcast_to(np.uint8([12, 46, 186]), (360, 640, 3))
        np.savez(self.path, rgb=self.rgb, world=[[0, 0]], xy=[[320, 180]],
                 H=[[500, 0, 320], [0, -500, 180], [0, 0, 1]], safe_mask=np.ones((360, 640), bool))
        self.player = Mock()
        self.player.step.return_value = np.float32([320, 180])
        self.desk = play.Desk(self.path, self.player)

    def test_motion_and_stop(self):
        self.assertAlmostEqual(self.desk.step("W"), 5.)
        np.testing.assert_allclose(self.desk.truth, [320, 175])
        self.desk.step("AS")
        action = self.player.step.call_args.args[0]
        np.testing.assert_allclose(action, [-.70710678, -.70710678])
        self.assertEqual(action.dtype, np.float32)
        previous = self.desk.world.copy()
        for keys in ("", "AD", "WS"):
            self.desk.step(keys)
            np.testing.assert_equal(self.desk.world, previous)
        self.desk.reset()
        np.testing.assert_allclose(self.desk.truth, [320, 180])
        self.assertEqual(self.desk.ticks, 0)

    def test_blocked_moves_send_only_executed_actions(self):
        self.desk.safe[180, 325] = False
        self.desk.step("D")
        self.assertTrue(self.desk.blocked)
        np.testing.assert_array_equal(self.desk.world, [0., 0.])
        stop, = self.player.step.call_args.args
        np.testing.assert_array_equal(stop, [0., 0.])
        self.desk.step("A")
        self.assertFalse(self.desk.blocked)
        np.testing.assert_allclose(self.desk.truth, [315, 180])

    def test_display_does_not_leak_into_model(self):
        rgb, initial = self.player.reset.call_args.args
        self.desk.step("D")
        frames = [play.frame(self.desk, "F0", "READY", truth=t, prediction=p)
                  for t, p in [(True, True), (True, False), (False, True), (False, False)]]
        clean = frames[-1][54:594]
        np.testing.assert_array_equal(clean, np.broadcast_to([186, 46, 12], clean.shape))
        for marked in frames[:-1]:
            self.assertTrue(np.any(marked[54:594] != clean))
        np.testing.assert_array_equal(rgb, self.rgb)
        np.testing.assert_array_equal(initial, [320, 180])
        self.assertEqual(self.player.step.call_count, 1)
        np.testing.assert_array_equal(self.desk.pred, [320, 180])

    def test_validation_only_and_headless_return(self):
        self.assertEqual(play.default_arm(self.root), "F4")
        (self.root / "locked.json").write_text('{"winner":"F1"}')
        self.assertEqual(play.default_arm(self.root), "F1")
        (self.root / "test").mkdir()
        (self.root / "test" / "clip_0000.npz").touch()
        self.assertEqual(play.scenes(self.root), [self.path])
        result = play.scripted(self.desk, "F0")
        self.assertEqual(result["steps"], 96)
        self.assertEqual(result["blocked"], 0)
        self.assertAlmostEqual(result["final_px"], 0.)
        self.assertGreater(result["p95_px"], 30.)

    def test_focus_blocks_input_until_released_and_held_keys_repeat(self):
        inputs = [set(), {"D"}, {"D"}, None, {"A"}, set(), {"T"}, {"T"}, {"escape"}]
        with patch.object(play, "keyboard", return_value=Mock(side_effect=inputs)), \
                patch.object(play, "cv2") as ui, patch.object(play, "time") as clock, \
                patch.object(play, "frame") as draw:
            clock.monotonic.side_effect = range(20)
            ui.getWindowProperty.return_value = 1
            play.interact([self.path], 0, self.root, "F0", lambda out, arm: self.player)
        actions = [c.args[0] for c in self.player.step.call_args_list]
        np.testing.assert_equal(actions, [[1, 0], [1, 0], [0, 0], [0, 0], [0, 0]])
        self.assertEqual(draw.call_args.args[3:], (False, True))  # Held T toggles once.
        ui.destroyAllWindows.assert_called_once()

    def test_keyboard_does_not_scan_other_windows(self):
        with patch.object(play.ctypes, "WinDLL", create=True) as dll:
            api = dll.return_value
            api.FindWindowW.return_value = 123
            api.GetForegroundWindow.side_effect = (456, 123)
            api.GetAsyncKeyState.side_effect = lambda code: 0x8000 if code == ord("W") else 0
            read = play.keyboard()
            self.assertIsNone(read())
            api.GetAsyncKeyState.assert_not_called()
            self.assertEqual(read(), {"W"})


if __name__ == "__main__":
    unittest.main()
