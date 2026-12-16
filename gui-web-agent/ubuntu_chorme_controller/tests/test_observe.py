from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image

root = Path(__file__).resolve().parents[1]
project = root.parent
if not (project / "src" / "agent").is_dir():
    project = root.parent / "gui-web-agent"
sys.path.insert(0, str(project / "src"))
sys.path.insert(0, str(root))
from venus_linux import UbuntuController


class FixtureController(UbuntuController):
    def __init__(self):
        self.window_id = 1
        self.tab_id = 2

    def _follow_task_tab(self):
        pass

    def request(self, command, args=None):
        if command == "inspect":
            return {"id": 2, "url": "https://example.org/", "title": "Fixture",
                    "side_panel_open": True, "page_view_supported": True,
                    "frames": [{"frame": 0, "ready": "complete", "text": "Fixture",
                                "viewport": {"width": 100, "height": 80, "scale": 1},
                                "focus": None, "elements": []}]}
        if command == "prepare_view":
            return {"ready": True, "pending": False, "changed": False}
        if command == "focus":
            return {"active": 2}
        raise AssertionError(command)

    def _visible_windows(self, *, require_front=False):
        return [{"id": 1, "title": "Fixture", "front": True}]

    def _capture_window(self, path):
        Image.new("RGB", (100, 80), "white").save(path)
        bounds = {"x": 10, "y": 20, "width": 100, "height": 80}
        return {"path": str(path), "width": 100, "height": 80,
                "bounds": bounds, "content_bounds": bounds,
                "window_bounds": {"x": 0, "y": 0, "width": 120, "height": 120}}


class ObserveTests(unittest.TestCase):
    def test_side_panel_viewport_is_verified_before_agent_sees_image(self):
        with tempfile.TemporaryDirectory() as directory:
            observed = FixtureController().observe(Path(directory) / "screen.png")
        self.assertEqual(observed["viewport"], {"width": 100, "height": 80})
        self.assertEqual(observed["visible_text_raw"], "Fixture")
        self.assertTrue(observed["screenshot_bytes"].startswith(b"\x89PNG"))


if __name__ == "__main__":
    unittest.main()
