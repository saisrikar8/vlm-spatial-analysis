"""Scientific scoring contract: numeric parsing and missing-response accounting."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from continuous_value import CASES, evaluate, number
from color_matching import dump, sha


class ContinuousScoringTests(unittest.TestCase):
    def test_numeric_contract(self):
        for text, expected in [('42', 42), ('-.5', -.5), ('1.2e2', 120), ('+3.0', 3)]:
            self.assertEqual(number(text), expected)
        for text in ['nan', 'inf', '1e999', '42 units', 'answer: 42', '']:
            self.assertIsNone(number(text))

    def test_failure_denominators_and_unclipped_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset, out = root/'dataset', root/'run'
            dataset.mkdir()
            out.mkdir()
            entries, responses = [], []
            for case in CASES:
                for index, value in enumerate(['30', 'not a number', None]):
                    identity = f'point{index}-{case}'
                    entries.append(dict(id=identity, point_id=f'point{index}', source_group='source',
                        source_id='source', split='development', pilot=True, case=case,
                        units='unit', reference=5, vmin=0, vmax=10))
                    if value is not None:
                        responses.append(dict(id=identity, status='ok', raw_response=value))
            dump(dataset/'manifest.json', dict(entries=entries))
            dump(out/'run.json', dict(selection='pilot', manifest_sha256=sha(dataset/'manifest.json')))
            (out/'responses.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in responses))
            evaluate(dataset, out)
            result = json.loads((out/'summary.json').read_text())['full_baseline']
            self.assertEqual((result['n'], result['valid']), (3, 1))
            self.assertEqual(result['source_equal_normalized_mae_valid'], 2.5)
            self.assertEqual(result['per_source']['source']['mae_valid'], 25)


if __name__=='__main__':
    unittest.main()
