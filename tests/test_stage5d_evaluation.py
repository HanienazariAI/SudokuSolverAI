import unittest
from unittest.mock import patch
import numpy as np
from src import stage5d_evaluation as e
from src import prepare_stage5d_real_references as builder

class EvaluationTests(unittest.TestCase):
    def test_resource_log_without_model_execution(self):
        import tempfile,json
        from pathlib import Path
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(e,'OUT',Path(folder)),patch.object(e,'_evaluate',return_value=None):
                e.evaluate('svm')
            paths=list((Path(folder)/'svm').glob('resources-session-*.json'))
            self.assertEqual(len(paths),1);record=json.loads(paths[0].read_text())
            self.assertEqual(record['status'],'COMPLETE');self.assertGreaterEqual(record['wall_seconds'],0)
    def test_payload_checksum(self):
        a={'labels':[0,1],'predictions':[0,1]};b={'predictions':[0,1],'labels':[0,1]}
        self.assertEqual(e.payload_hash(a),e.payload_hash(b));b['predictions'][0]=2
        self.assertNotEqual(e.payload_hash(a),e.payload_hash(b))
    def test_perfect(self):
        y=np.arange(81)%10;r=e.metric(y,y)
        self.assertEqual(r['board_exact'],1);self.assertEqual(r['macro_f1_fixed_10'],1)
    def test_invalid_is_error_without_extra_class(self):
        y=np.arange(81)%10;p=y.copy();p[1]=-1;r=e.metric(y,p)
        self.assertEqual(r['invalid_predictions'],1);self.assertEqual(len(r['per_class']),10)
        self.assertEqual(r['digit_to_blank'],0);self.assertEqual(r['invalid_on_digit'],1)
        self.assertLess(r['macro_f1_fixed_10'],1)
    def test_error_categories(self):
        y=np.zeros(81,dtype=int);y[1:4]=[1,2,3];p=y.copy();p[:4]=[4,0,9,-1];r=e.metric(y,p)
        for k in ('blank_to_digit','digit_to_blank','digit_to_wrong_digit','invalid_on_digit'):self.assertEqual(r[k],1)
    def test_missing_true_classes_disclosed(self):
        r=e.metric(np.zeros(81,dtype=int),np.zeros(81,dtype=int))
        self.assertEqual(r['macro_f1_fixed_10'],.1);self.assertEqual(r['balanced_accuracy_present_true_classes'],1)
    def test_bad_predictions_rejected(self):
        with self.assertRaises(ValueError):e.metric(np.zeros(81),np.full(81,10))
    def test_ocr_rejection_reasons(self):
        self.assertEqual(e.ocr_decision([]),(0,'blank_no_nonempty_text'))
        self.assertEqual(e.ocr_decision([(None,'12',.8)]),(-1,'rejected_not_single_character'))
        self.assertEqual(e.ocr_decision([(None,'x',.8)]),(-1,'rejected_outside_digit_allowlist'))
    def test_ocr_parser(self):
        self.assertEqual(e.parse_ocr([]),0)
        self.assertEqual(e.parse_ocr([(None,' 7 ',.8)]),7)
        self.assertEqual(e.parse_ocr([(None,'17',.8)]),-1)
        self.assertEqual(e.parse_ocr([(None,'1',.8),(None,'2',.8)]),-1)
    def test_hash_mismatch(self):
        with self.assertRaises(ValueError):e.check(e.PANEL,'0'*64)
    def test_frozen_builder_guard(self):
        with self.assertRaisesRegex(RuntimeError,'frozen'):builder.run()
        with self.assertRaisesRegex(RuntimeError,'frozen'):builder.make_review_pack()
    def test_real_and_synthetic_contract(self):
        rows=e.inventory()
        self.assertEqual(len(rows),702);self.assertEqual(sum(r['panel'] for r in rows),252)
        for domain in ('synthetic','real'):
            r=next(r for r in rows if r['domain']==domain);x,y=e.load_case(r)
            self.assertEqual(x.shape,(81,42,42));self.assertEqual(y.shape,(81,))

if __name__=='__main__':unittest.main()
