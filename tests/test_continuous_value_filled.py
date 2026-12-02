"""Filled-marker inputs: the hole is one color equal to the target pixel; paired comparison is per group."""
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import continuous_value_filled as f


def noisy_clean(seed=0):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (625, 795, 3), dtype=np.uint8))


class FilledTests(unittest.TestCase):
    def test_hole_is_target_color_and_center_recovered(self):
        clean, (px, py) = noisy_clean(), (300, 200)
        marked = clean.copy()
        d = ImageDraw.Draw(marked)
        d.ellipse((px - 8, py - 8, px + 8, py + 8), outline='white', width=4)
        d.ellipse((px - 7, py - 7, px + 7, py + 7), outline='red', width=3)
        self.assertEqual(f.marker_center(clean, marked), (px, py))
        full, color = f.draw_filled(clean, px, py)
        hole = np.asarray(full)[py - 3:py + 4, px - 3:px + 4].reshape(-1, 3)
        self.assertTrue((hole == color).all())
        self.assertEqual(f.scale5(full, px, py).getpixel((397, 252)), color)

    def test_paired_change_and_bright_end(self):
        rows, base = [], {}
        for g in 'ab':
            for k in range(10):
                t = (k + .5) / 10
                rows.append(dict(source_group=g, reference_position=t, predicted_position=t, dev2_id=f'{g}{k}'))
                base[f'{g}{k}'] = dict(reference_position=t, predicted_position=.5)
        c = f.compare(rows, base, np.random.default_rng(0))
        self.assertAlmostEqual(c['paired_mae_change'], -.25)
        self.assertAlmostEqual(c['top_fifth_median_answer'], .9)


if __name__ == '__main__':
    unittest.main()
