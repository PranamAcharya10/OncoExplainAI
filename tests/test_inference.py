import unittest
import json
from pathlib import Path
from inference import load_bundle, predict

class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle=load_bundle()
        cls.cases=json.loads((Path(__file__).resolve().parents[1]/"artifacts"/"demo_cases.json").read_text())
    def test_output_valid(self):
        r=predict(self.bundle,self.cases[0]["features"])
        self.assertTrue(0<=r["malignant_score"]<=1)
        self.assertIn(r["benchmark_prediction"],["Benign","Malignant"])
        self.assertEqual(len(r["factors"]),8)
    def test_missing_feature(self):
        f=self.cases[0]["features"].copy(); f.pop(next(iter(f)))
        with self.assertRaises(ValueError): predict(self.bundle,f)
    def test_nonfinite(self):
        f=self.cases[0]["features"].copy(); f[next(iter(f))]=float("nan")
        with self.assertRaises(ValueError): predict(self.bundle,f)
    def test_range_flag(self):
        f=self.cases[0]["features"].copy(); k=next(iter(f)); f[k]=self.bundle["maximum"][k]+1
        r=predict(self.bundle,f)
        self.assertIn(k,r["out_of_range"])
        self.assertEqual(r["status"],"Review suggested")
    def test_example_order(self):
        low=predict(self.bundle,self.cases[0]["features"])["malignant_score"]
        high=predict(self.bundle,self.cases[1]["features"])["malignant_score"]
        self.assertLess(low,high)

if __name__=="__main__": unittest.main()
