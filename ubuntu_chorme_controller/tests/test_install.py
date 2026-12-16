import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import browser_bridge


class NativeHostInstallTests(unittest.TestCase):
    def test_installs_distinct_linux_host_for_the_loaded_extension(self):
        extension_id = "a" * 32
        with tempfile.TemporaryDirectory() as directory, patch.object(Path, "home", return_value=Path(directory)):
            browser_bridge.install(extension_id)
            base = Path(directory) / ".config/google-chrome/NativeMessagingHosts"
            manifest = json.loads((base / "org.venus.ubuntu_chrome_bridge.json").read_text())
            self.assertEqual(manifest["name"], "org.venus.ubuntu_chrome_bridge")
            self.assertEqual(manifest["allowed_origins"], [f"chrome-extension://{extension_id}/"])
            self.assertTrue(Path(manifest["path"]).is_file())
            self.assertTrue((base / "org.venus.ubuntu_chrome_bridge.py").is_file())


if __name__ == "__main__":
    unittest.main()
