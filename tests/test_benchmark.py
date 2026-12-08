"""Exercise ranking on tiny known examples and reproduce the published cohort outputs."""
import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.model import measure

class BenchmarkTests(unittest.TestCase):
    def test_missing_and_zero(self):
        result=measure(['A1V','A1L','A1G','A1S'],{'A1V':1.0,'A1L':0.0,'A1G':-0.4})
        self.assertEqual(result['measured'],3)
        self.assertEqual(result['hits'],1)
        self.assertAlmostEqual(result['hit_rate'],1/3)
        self.assertAlmostEqual(result['mean_gain'],0.2)

    def test_offline_reproduction(self):
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)/'evaluation'
            subprocess.run([sys.executable,str(ROOT/'run.py'),'--offline',str(dest)],check=True,capture_output=True)
            for filename in ['weights.csv','validation.csv','summary.csv','paired.csv','per-parent.csv','candidate-coverage.csv','test-picks.csv','helix-propensity-check.csv']:
                with (dest/filename).open(newline='') as fa,(ROOT/'results'/filename).open(newline='') as fb:
                    x=list(csv.DictReader(fa));y=list(csv.DictReader(fb))
                self.assertEqual(len(x),len(y),filename)
                for a,b in zip(x,y):
                    self.assertEqual(a.keys(),b.keys())
                    for k,v in a.items():
                        try: n=float(v); m=float(b[k])
                        except ValueError:self.assertEqual(v,b[k],(filename,k))
                        else:self.assertAlmostEqual(n,m,places=9,msg=f'{filename} {k}')
if __name__=='__main__':unittest.main()
