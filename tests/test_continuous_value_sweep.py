"""Sweep: image geometry, the new prompt, and scoring with a variable tick count."""
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import continuous_value_sweep as s
from continuous_value import PROMPT as V1_PROMPT


class SweepTests(unittest.TestCase):
    def setUp(self):
        self.clean = Image.fromarray(np.random.default_rng(0).integers(0, 255, (625, 795, 3), dtype=np.uint8))
        self.px, self.py = 300, 200

    def test_zoom_keeps_target_pixel_centered_at_every_scale(self):
        full = s.mark(self.clean, self.px, self.py)
        for k in s.SCALES:
            im = s.zoom(full, self.px, self.py, k)
            self.assertEqual(im.getpixel((397, 252)), self.clean.getpixel((self.px, self.py)), k)
            self.assertEqual(im.crop((0, 520, 795, 625)).tobytes(), full.crop((0, 520, 795, 625)).tobytes())

    def test_context_keeps_window_and_grays_rest(self):
        full = s.mark(self.clean, self.px, self.py)
        im = s.context(full, self.px, self.py, 33)
        self.assertEqual(im.getpixel((self.px, self.py)), self.clean.getpixel((self.px, self.py)))
        self.assertEqual(im.getpixel((self.px + 40, self.py)), s.GRAY)

    def test_exact_prompt_extends_v1_before_final_instruction(self):
        p = s.PROMPTS['value_exact']
        self.assertTrue(p.startswith(V1_PROMPT.split(' Return only')[0]))
        self.assertTrue(p.endswith(V1_PROMPT.split(' Return only')[1]))
        self.assertIn('Do not answer with a tick label', p)

    def test_score_uses_the_image_tick_count(self):
        e = dict(id='a', point_id='p', map_id='m', source_group='g', variant='full-t3', resolution='native',
                 ticks=3, prompt_key='value', reference=2., reference_position=.2, vmin=0., vmax=10.)
        self.assertEqual(s.score(e, dict(status='ok', raw_response='5'))['tick'], 1)  # 0 / 5 / 10
        self.assertIsNone(s.score(e, dict(status='ok', raw_response='2.5'))['tick'])
        self.assertAlmostEqual(s.score(e, dict(status='ok', raw_response='2.5'))['predicted_position'], .25)
        e.update(prompt_key='position', ticks=5)
        r = s.score(e, dict(status='ok', raw_response='0.75'))
        self.assertEqual((r['tick'], r['predicted_value']), (3, 7.5))
        self.assertFalse(s.score(e, dict(status='ok', raw_response='about 0.3'))['valid'])

    def test_processor_budgets(self):
        self.assertEqual(s.processor_settings('tok160'), dict(min_pixels=125440, max_pixels=125440))
        self.assertEqual(s.processor_settings('native'), s.SETTINGS['baseline'])


if __name__ == '__main__':
    unittest.main()
