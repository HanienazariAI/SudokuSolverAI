from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock,patch
import numpy as np
from src import screen_noise_experiment as s,versioned_json as j

class MetricsTests(TestCase):
    def test_invalid_is_an_error_not_an_eleventh_macro_class(self):
        r=s.metrics([0,1,1,2],[0,0,-1,3],[False,True,False,True])
        self.assertEqual(r['digit_to_blank'],1);self.assertEqual(r['invalid_digit'],1)
        self.assertEqual(r['digit_to_wrong_digit'],1);self.assertEqual(r['total_errors'],3)
        self.assertEqual(r['unflagged_errors'],1);self.assertEqual(r['digit_accuracy'],0)
        self.assertAlmostEqual(r['balanced_accuracy_supported'],1/3)
        self.assertAlmostEqual(r['macro_f1_fixed_10'],(2/3)/10)
    def test_full_board_and_partial_panel_are_distinct(self):
        self.assertIsNone(s.metrics([1,0],[1,0])['exact_board'])
        self.assertTrue(s.metrics([0]*81,[0]*81)['exact_board'])

class FilterTests(TestCase):
    def test_uniform_shape_dtype_and_source_unchanged(self):
        raw=np.full((81,42,42),123,np.uint8);old=raw.copy()
        for arm in ('gaussian','median'):
            out=s.filtered(raw,arm);np.testing.assert_array_equal(out,raw)
            self.assertFalse(np.shares_memory(out,raw));self.assertEqual(out.dtype,np.uint8)
        np.testing.assert_array_equal(raw,old)
    def test_median_can_remove_thin_strokes_and_must_not_be_assumed_safe(self):
        raw=np.full((81,42,42),255,np.uint8);raw[:,8:34,21]=0
        median=s.filtered(raw,'median');gaussian=s.filtered(raw,'gaussian')
        self.assertTrue((median==255).all());self.assertLess(int(gaussian.min()),255)
    def test_periodic_pattern_reduction_does_not_prove_digit_retention(self):
        raw=np.broadcast_to(np.array([180,240]*21,np.uint8)[:,None],(81,42,42)).copy()
        self.assertLess(float(s.filtered(raw,'gaussian').std()),float(raw.std()))

class OrderTests(TestCase):
    def test_frozen_greedy_conflict_check_depends_on_order(self):
        base={'predictions':[0]*81,'scores':{'values':[[2.]+[0.]*9 for _ in range(81)]}}
        features=[{'suspect_ink':False} for _ in range(81)]
        features[1]=features[28]={'suspect_ink':True};ocr=[None]*81;ocr[1]=ocr[28]=5
        a=s.ordered_fusion(base,features,ocr,list(range(81)))
        b=s.ordered_fusion(base,features,ocr,list(reversed(range(81))))
        self.assertEqual((a['predictions'][1],a['predictions'][28]),(5,0))
        self.assertEqual((b['predictions'][1],b['predictions'][28]),(0,5))
        self.assertTrue(a['review'][28]);self.assertTrue(b['review'][1])

class ResumeTests(TestCase):
    def test_checkpoint_roundtrip_identity_and_corruption(self):
        with TemporaryDirectory() as d:
            p=Path(d)/'cell.json';compute=Mock(return_value={'prediction':5})
            first,new=s.checkpoint(p,{'input':'a'},compute);self.assertTrue(new)
            second,new=s.checkpoint(p,{'input':'a'},compute);self.assertFalse(new);self.assertEqual(first,second)
            compute.assert_called_once()
            with self.assertRaises(ValueError):s.checkpoint(p,{'input':'b'},compute)
            p.write_text(p.read_text().replace('"prediction": 5','"prediction": 6'))
            with self.assertRaises(ValueError):s.checkpoint(p,{'input':'a'},compute)
    def test_job_resume_never_repeats_fake_svm_or_ocr(self):
        raw=np.full((81,42,42),255,np.uint8);raw[0,16:25,16:25]=0
        r={'cells':[{'prediction':0} for _ in range(81)]};y=[0]*81;y[0]=5
        with TemporaryDirectory() as d,patch.object(s,'OUT',Path(d)),patch.object(s,'load_saved',return_value=(r,raw,y)),patch('src.benchmark_recognition.hog_features',return_value=np.zeros((81,900))):
            j.write(Path(d)/'plan.json',{'test':'fixture'})
            job={'case':'fixture','arm':'gaussian','raw_sha256':s.array_sha(raw),'filtered_sha256':s.array_sha(s.filtered(raw,'gaussian'))}
            scores=np.zeros((81,10));scores[:,0]=2;model=Mock();model.decision_function.return_value=scores
            model_factory=Mock(return_value=model);ocr=Mock(return_value=[(None,'5',.8)]);factory=Mock(return_value=ocr)
            first=s.execute_job(job,model_factory,factory);second=s.execute_job(job,model_factory,factory)
            self.assertEqual(first,second);model_factory.assert_called_once();ocr.assert_called_once()
