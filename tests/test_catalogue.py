import csv
import json
from pathlib import Path
import unittest
from collections import Counter

ROOT=Path(__file__).resolve().parents[1]
class TestHistoricalData(unittest.TestCase):
    def setUp(self):
        with (ROOT/'data/thesis_table_2_8.csv').open(newline='',encoding='utf-8') as f:
            self.rows=list(csv.DictReader(f))
    def test_table_dimensions(self):
        self.assertEqual(len(self.rows),44)
        self.assertEqual(len(set(r['thesis_reference'] for r in self.rows)),43)
        self.assertEqual(Counter(r['thesis_reference'] for r in self.rows)['217'],2)
        self.assertEqual([int(r['row_id']) for r in self.rows],list(range(1,45)))
    def test_historical_counts(self):
        totals=[sum(int(r[f'C{i}']) for r in self.rows) for i in range(1,12)]
        self.assertEqual(totals,[23,14,8,14,8,10,11,7,20,22,0])
        self.assertEqual(sum(r['reported_total']=='0' for r in self.rows),12)
        self.assertEqual(max(int(r['reported_total']) for r in self.rows),9)
        for r in self.rows: self.assertEqual(int(r['reported_total']),sum(int(r[f'C{i}']) for i in range(1,12)))
    def test_catalogue_ids_and_status(self):
        cat=json.loads((ROOT/'docs/criteria_catalogue.json').read_text(encoding='utf-8'))
        self.assertEqual([r['id'] for r in cat],[f'C{i}' for i in range(1,12)]+['L2024.II'])
        from lia import Registry
        reg=Registry.default()
        self.assertTrue(all(r['audit_ids'] and all(i in reg.criteria for i in r['audit_ids']) for r in cat))
        baseline=json.loads((ROOT/'docs/foundations_criteria_catalogue.json').read_text(encoding='utf-8'))
        self.assertTrue(all('not yet implemented' in r['implementation_status'] for r in baseline[:11]))
