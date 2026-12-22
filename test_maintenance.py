import json
from pathlib import Path
import unittest

import maintenance as model


class TestAnalysis(unittest.TestCase):
    def setUp(self):
        self.sample = json.loads(Path(__file__).with_name('example.json').read_text(encoding="utf-8"))

    def test_boundary(self):
        r=model.analyze(self.sample)
        self.assertEqual(r["embargo"],42)
        self.assertEqual(r["testing"],240)
        self.assertEqual(len(r["review"]),10)
        self.assertTrue(all(x["day"]>=100 for x in r["review"]))

    def test_missing_holdout(self):
        with self.assertRaises(ValueError):
            model.analyze(dict(self.sample,test_day=200))


if __name__ == "__main__":
    unittest.main()
