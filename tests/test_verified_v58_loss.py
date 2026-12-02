import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).parents[1]
EVIDENCE = ROOT / 'assets' / 'v58_100k_loss_binned.json'
SPEC = importlib.util.spec_from_file_location('plot_verified_v58_loss', ROOT / 'scripts' / 'plot_verified_v58_loss.py')
plot = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(plot)


class VerifiedContinuationLossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not EVIDENCE.is_file():
            raise unittest.SkipTest(f'local transferred evidence unavailable: {EVIDENCE}')
        cls.payload, cls.series, cls.report = plot.load_and_validate(EVIDENCE)

    def test_exact_extent_cells_counts_and_hashes(self):
        self.assertEqual(len(plot.EXPECTED_CELLS), 15)
        self.assertEqual(self.report['rows'], 9477)
        self.assertEqual(self.report['first_batch_index'], 90523)
        self.assertEqual(self.report['last_batch_index'], 99999)
        self.assertEqual(self.report['bin_count'], 95)
        self.assertEqual(self.report['source_training_log_sha256'], plot.SOURCE_LOG_SHA256)
        self.assertNotEqual(self.report['evidence_file_sha256'], self.report['source_training_log_sha256'])
        self.assertEqual(self.report['evidence_file_sha256'], 'e9069d361febb9ae55888e4af3506cf53933032a3f12d5520a5ba516aa2298de')
        self.assertNotIn('tiny_corr__frozen', self.series)
        self.assertIsNone(self.report['static_control_loss'])
        for cell, values in self.series.items():
            self.assertEqual(len(values), 95)
            self.assertEqual(sum(77 if index == 0 else 100 for index in range(95)), 9477)
            self.assertEqual(values[0][0], 90538.5)
            self.assertEqual(values[-1][0], 99950.0)

    def test_rejects_mutated_evidence(self):
        cases = []
        data = copy.deepcopy(self.payload); data['first_batch_index'] = 90522; cases.append(data)
        data = copy.deepcopy(self.payload); del data['counts'][next(iter(plot.EXPECTED_CELLS))]; cases.append(data)
        data = copy.deepcopy(self.payload); data['bins'][0]['loss'][next(iter(plot.EXPECTED_CELLS))][1] = 76; cases.append(data)
        data = copy.deepcopy(self.payload); data['bins'][1]['loss'][next(iter(plot.EXPECTED_CELLS))][0] = float('nan'); cases.append(data)
        data = copy.deepcopy(self.payload); data['sha256'] = '0' * 64; cases.append(data)
        for payload in cases:
            with self.subTest(payload=payload.get('first_batch_index')):
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / 'evidence.json'
                    path.write_text(json.dumps(payload))
                    with self.assertRaises(ValueError):
                        plot.load_and_validate(path)

    def test_generated_svg_has_axes_legends_and_correct_cells(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plot.render_plot(self.series, root / 'lg.svg', sorted(c for c in plot.EXPECTED_CELLS if c.startswith('lg_')), 'LightGlue continuation')
            plot.render_plot(self.series, root / 'tiny.svg', sorted(c for c in plot.EXPECTED_CELLS if c.startswith('tiny_')), 'Tiny continuation')
            lg = ET.parse(root / 'lg.svg').getroot()
            tiny = ET.parse(root / 'tiny.svg').getroot()
            ns = {'svg': 'http://www.w3.org/2000/svg'}
            for chart, expected in ((lg, 10), (tiny, 5)):
                texts = [node.text or '' for node in chart.findall('.//svg:text', ns)]
                self.assertTrue(any('Global batch index' in text for text in texts))
                self.assertTrue(any('Mean training loss' in text for text in texts))
                self.assertEqual(sum(text in plot.EXPECTED_CELLS for text in texts), expected)
                self.assertNotIn('tiny_corr__frozen', texts)
                self.assertEqual(len(chart.findall('.//svg:polyline', ns)), expected)


if __name__ == '__main__':
    unittest.main()
