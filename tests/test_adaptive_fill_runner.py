"""Injected one-cell OCR only; never loads actual OCR weights."""
import tempfile,unittest
from pathlib import Path
from unittest.mock import patch,MagicMock
import numpy as np
from src import adaptive_preprocessing_candidate as a,versioned_json as j

class FillTests(unittest.TestCase):
    def setup_plan(self,root,raw):
        j.write(root/'candidate.json',{'fixture':True})
        j.write(root/'new-call-plan.json',{'candidate_sha256':a.r.sha(root/'candidate.json'),'eligible_to_request':True,'new_calls':1,
           'cells':[{'key':'tiny','index':4,'input_sha256':a.r.array_sha(raw[4])}]})
    def test_exact_budget_pixel_hash_and_no_repeated_ocr(self):
        raw=np.full((81,42,42),200,np.uint8);predict=MagicMock(return_value=[])
        with tempfile.TemporaryDirectory() as d,patch.object(a,'OUT',Path(d)),patch.object(a,'checked'),patch.object(a.r,'all_screen_rows',return_value=[{'key':'tiny'}]),patch.object(a.r,'raw_case',return_value=raw),patch.object(a.r.e,'predictor',return_value=predict) as factory:
            self.setup_plan(Path(d),raw);a.fill_worker(1);a.fill_worker(1)
            self.assertEqual(predict.call_count,1);self.assertEqual(factory.call_count,1)
            with self.assertRaises(ValueError):a.fill_worker(2)
            raw[4,0,0]=1
            with self.assertRaises(ValueError):a.fill_worker(1)
            self.assertEqual(predict.call_count,1)
    def test_low_memory_keeps_existing_limits_and_reports(self):
        raw=np.full((81,42,42),200,np.uint8)
        with tempfile.TemporaryDirectory() as d,patch.object(a,'OUT',Path(d)),patch.object(a,'checked'),patch('src.svm_memory_benchmark.system_sample',return_value={'available_bytes':2*1024**3,'commit_ratio':.2}),patch.object(a.subprocess,'Popen',side_effect=AssertionError('No Worker allowed')):
            self.setup_plan(Path(d),raw);self.assertEqual(a.owner_fill(1),2)
            rec=j.read(next((Path(d)/'sessions').glob('*/summary.json')));self.assertEqual(rec['reason'],'NOT_STARTED_SAFETY_GATE')
            self.assertFalse((Path(d)/'active-run.lock').exists())

if __name__=='__main__':unittest.main()
