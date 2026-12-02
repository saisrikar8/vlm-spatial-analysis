"""Scoring contract for the continuous-value diagnostic: parsing, tick matching, tracking rule."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import continuous_value_diagnostic as d
from color_matching import dump, sha


class DiagnosticScoringTests(unittest.TestCase):
    def test_parse_steps(self):
        self.assertEqual(d.parse_steps('Color: dark purple\nPosition: 0.1\nValue: 2.5'), (2.5, .1))
        self.assertEqual(d.parse_steps('Color: teal\nPosition: .5\nValue: 10.1 kg m-2'), (10.1, .5))
        self.assertEqual(d.parse_steps('**Position:** 0.2\n**Value:** 3'), (3, .2))
        self.assertEqual(d.parse_steps('Value: about 5\nPosition: 0.3 or so'), (None, None))
        self.assertEqual(d.parse_steps('The value is 5'), (None, None))
        self.assertEqual(d.parse_steps('Value: 5 6'), (None, None))

    def test_on_tick_matches_printed_label(self):
        vmin, vmax = 0.0213, 20.1  # ticks print as 0.0213, 5.04, 10.1, 15.1, 20.1
        self.assertEqual(d.on_tick(10.1, vmin, vmax), 2)
        self.assertEqual(d.on_tick(vmin + .75 * (vmax - vmin), vmin, vmax), 3)
        self.assertIsNone(d.on_tick(10.0, vmin, vmax))

    def test_spearman_constant_is_undefined(self):
        self.assertIsNone(d.spearman([.1, .2, .3], [.5, .5, .5]))
        self.assertAlmostEqual(d.spearman([.1, .2, .3, .4], [1, 2, 2, 3]), 0.9486832980505138)

    def test_tracking_rule_and_failure_denominators(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset, out = root / 'dataset', root / 'run'
            dataset.mkdir()
            out.mkdir()
            entries, responses = [], []
            for g in ('a', 'b'):
                for k in range(10):
                    pos = (k + .5) / 10
                    for cond in d.CONDITIONS:
                        kind, prompt = cond.split('-')
                        e = dict(id=f'{g}{k}-{cond}', point_id=f'{g}{k}', source_group=g, condition=cond,
                                 input=kind, prompt_kind=prompt, vmin=0, vmax=10, reference=10 * pos,
                                 reference_position=pos)
                        entries.append(e)
                        if cond == 'full-value' and g == 'a' and k == 0:
                            continue  # missing response stays in the denominator
                        text = {'value': f'{10 * pos:g}', 'position': '0.5',
                                'steps': f'Position: {pos:g}\nValue: 5'}[prompt]
                        responses.append(dict(id=e['id'], status='ok', raw_response=text))
            dump(dataset / 'manifest.json', dict(entries=entries))
            dump(out / 'run.json', dict(manifest_sha256=sha(dataset / 'manifest.json')))
            (out / 'responses.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in responses))
            d.evaluate(dataset, out)
            s = json.loads((out / 'summary.json').read_text())
            self.assertEqual((s['full-value']['n'], s['full-value']['valid']), (20, 19))
            self.assertTrue(s['full-value']['tracks_target'])
            self.assertFalse(s['full-position']['tracks_target'])
            self.assertFalse(s['full-steps']['tracks_target'])
            self.assertTrue(s['full-steps']['stated_position']['tracks_target'])


if __name__ == '__main__':
    unittest.main()
