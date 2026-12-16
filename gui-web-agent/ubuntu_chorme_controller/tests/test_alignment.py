import sys
import io
from pathlib import Path
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from controller import locate_page


class AlignmentTests(unittest.TestCase):
    def test_finds_website_inside_a_chrome_window(self):
        rng = np.random.default_rng(31)
        page = rng.integers(0, 255, (520, 740, 3), dtype=np.uint8)
        screen = np.full((800, 1200, 3), 25, dtype=np.uint8)
        screen[171:691, 153:893] = page
        encoded = io.BytesIO()
        Image.fromarray(page).save(encoded, format="JPEG", quality=78)
        encoded.seek(0)
        found = locate_page(Image.open(encoded), Image.fromarray(screen),
                            (50, 20), {"x": 180, "y": 100, "width": 830, "height": 650})
        self.assertEqual(found, {"x": 203, "y": 191, "width": 740, "height": 520})

    def test_refuses_a_stale_page_image(self):
        rng = np.random.default_rng(14)
        page = Image.fromarray(rng.integers(0, 255, (350, 500, 3), dtype=np.uint8))
        screen = Image.fromarray(rng.integers(0, 255, (700, 900, 3), dtype=np.uint8))
        with self.assertRaisesRegex(RuntimeError, "Could not align"):
            locate_page(page, screen, (0, 0),
                        {"x": 0, "y": 0, "width": 900, "height": 700})


if __name__ == "__main__":
    unittest.main()
