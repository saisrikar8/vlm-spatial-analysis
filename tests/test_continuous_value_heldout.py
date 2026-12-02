"""Held-out run: patch control layout and the paired comparison against v1 value answers."""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import continuous_value_heldout as h


class HeldoutTests(unittest.TestCase):
    def test_patch_keeps_colorbar_and_fills_square(self):
        clean = Image.fromarray(np.random.default_rng(0).integers(0, 255, (625, 795, 3), dtype=np.uint8))
        im = h.patch(clean, (1, 2, 3))
        a = np.asarray(im)
        x0, y0, x1, y1 = h.PATCH_BOX
        self.assertTrue((a[y0:y1, x0:x1] == (1, 2, 3)).all())
        self.assertTrue((a[520:] == np.asarray(clean)[520:]).all())
        self.assertEqual(im.getpixel((10, 10)), h.GRAY)

    def test_paired_change_uses_positions_and_invalid_as_one(self):
        rows = []
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'answers.csv'
            with open(path, 'w', newline='') as f:
                w = csv.DictWriter(f, ['id', 'case', 'prediction', 'valid'])
                w.writeheader()
                for g in 'ab':
                    for k in range(4):
                        t = (k + .5) / 4
                        # v1 answered the midpoint value 5.0 on a 0-10 colorbar; one point per group invalid.
                        w.writerow(dict(id=f'{g}{k}-scale_5x', case='scale_5x', prediction='5.0',
                                        valid='False' if k == 0 else 'True'))
                        rows.append(dict(source_group=g, reference_position=t, predicted_position=t,
                                         v1_id=f'{g}{k}-scale_5x', vmin=0., vmax=10.))
            c = h.paired_vs_v1(rows, path, np.random.default_rng(0))
        # v1 errors per group: 1.0 (invalid), .125, .125, .375 -> mean .40625; held-out errors are 0.
        self.assertAlmostEqual(c['paired_mae_change'], -.40625)


if __name__ == '__main__':
    unittest.main()
