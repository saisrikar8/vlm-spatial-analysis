"""Context-removal inputs: no map pixels survive; the target color sits at the crop center; colorbar untouched."""
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import continuous_value_context as c


class ContextTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.clean = Image.fromarray(rng.integers(0, 255, (625, 795, 3), dtype=np.uint8))
        self.px, self.py, self.color = 300, 200, (10, 200, 30)
        self.allowed = {c.GRAY, self.color, (255, 255, 255), (255, 0, 0)}

    def colors(self, im, box):
        a = np.asarray(im)[box[1]:box[3], box[0]:box[2]].reshape(-1, 3)
        return {tuple(int(x) for x in v) for v in a}

    def test_isolated_keeps_only_gray_disk_and_rings(self):
        im = c.isolated(self.clean, self.px, self.py, self.color)
        self.assertEqual(im.getpixel((397, 252)), self.color)
        self.assertLessEqual(self.colors(im, (0, 0, 795, 520)), self.allowed)
        self.assertTrue((np.asarray(im)[520:] == np.asarray(self.clean)[520:]).all())

    def test_uniform_and_patch(self):
        u = c.uniform(self.clean, self.px, self.py, self.color)
        self.assertEqual(u.getpixel((397 - 150, 252 - 150)), self.color)
        self.assertLessEqual(self.colors(u, (0, 0, 795, 520)), self.allowed)
        p = c.patch(self.clean, self.color)
        self.assertEqual(self.colors(p, c.PATCH_BOX), {self.color})
        self.assertTrue((np.asarray(p)[520:] == np.asarray(self.clean)[520:]).all())


if __name__ == '__main__':
    unittest.main()
