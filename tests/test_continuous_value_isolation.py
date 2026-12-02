"""Isolation test: image geometry, prompts and the paired comparison."""
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import continuous_value_isolation as iso


class IsolationTests(unittest.TestCase):
    def setUp(self):
        self.clean = Image.fromarray(np.random.default_rng(0).integers(0, 255, (625, 795, 3), dtype=np.uint8))
        self.px, self.py = 300, 200
        self.color = self.clean.getpixel((self.px, self.py))
        self.ims = iso.images_for(self.clean, self.px, self.py, self.color)

    def test_every_image_has_the_target_at_the_middle_and_the_same_colorbar(self):
        for name, im in self.ims.items():
            self.assertEqual(im.getpixel((397, 252)), self.color, name)
            self.assertEqual(im.crop((0, 520, 795, 625)).tobytes(), self.clean.crop((0, 520, 795, 625)).tobytes())

    def test_rings_are_the_only_difference(self):
        diff = lambda a, b: np.any(np.asarray(self.ims[a]) != np.asarray(self.ims[b]), axis=2)
        for plain, ringed in [('disk', 'disk-rings'), ('crop', 'crop-rings'), ('square', 'square-rings')]:
            ys, xs = np.nonzero(diff(plain, ringed))
            self.assertTrue(len(xs) > 0, plain)
            # enlarged ring (radius 8 px at 5x) stays within 45 px of the middle
            self.assertLessEqual(np.abs(xs - 397).max(), 45, plain)
            self.assertLessEqual(np.abs(ys - 252).max(), 45, plain)

    def test_disk_without_rings_is_target_on_gray(self):
        im = self.ims['disk']
        self.assertEqual(im.getpixel((397 + 20, 252)), self.color)
        self.assertEqual(im.getpixel((397 + 60, 252)), (191, 191, 191))

    def test_prompts(self):
        self.assertIn('exact middle of the area above the colorbar', iso.PROMPTS['middle'])
        self.assertNotIn('marker', iso.PROMPTS['middle'])
        self.assertEqual(len(iso.CONDITIONS), 11)

    def test_paired_change_sign(self):
        a = [dict(point_id='p1', source_group='g', predicted_position=.5, reference_position=.5),
             dict(point_id='p2', source_group='g', predicted_position=None, reference_position=.5)]
        b = [dict(point_id='p1', source_group='g', predicted_position=.7, reference_position=.5),
             dict(point_id='p2', source_group='g', predicted_position=.5, reference_position=.5)]
        r = iso.paired(a, b, np.random.default_rng(0))
        self.assertAlmostEqual(r['mae_change'], (0.2 + (0 - 1)) / 2)


if __name__ == '__main__':
    unittest.main()
