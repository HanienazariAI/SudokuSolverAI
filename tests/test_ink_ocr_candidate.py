"""Tiny fake-model tests; no project inference, Test images or large arrays."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,main
from unittest.mock import Mock,patch
import numpy as np
from src import ink_ocr_candidate as c
from tests.test_ocr_improvement_experiments import base

class CandidateTests(TestCase):
    def test_exact_three_routes_no_centering(self):
        pred=[0]*81;pred[0]=1;pred[1]=1;pred[10]=3
        b=base(pred);features=[{'suspect_ink':False} for _ in range(81)];features[80]['suspect_ink']=True
        routes=c.route(b,features)
        self.assertIn('sudoku_conflict',routes[0]);self.assertIn('low_margin_rank',routes[10])
        self.assertEqual(routes[80],['blank_with_ink'])
        self.assertNotIn('centering_disagreement',sum(routes,[]))
    def test_labels_and_identity_do_not_change_route(self):
        b=base();f=[{'suspect_ink':True}]*81;r=c.route(b,f)
        b.update(labels=[9]*81,key='R06');self.assertEqual(r,c.route(b,f))
    def test_invalid_multidigit_never_shortened(self):
        for value in ('13','18'):
            self.assertEqual(c.parse([([],value,.999)])['prediction'],-1)
    def test_blank_override_requires_ink_and_rejects_new_conflict(self):
        b=base();features=[{'suspect_ink':False} for _ in range(81)];features[0]['suspect_ink']=True
        o={'predictions':[5]+[None]*80};z=c.fuse(b,features,o)
        self.assertEqual(z['predictions'][0],5)
        b=base([0,5]+[0]*79);z=c.fuse(b,features,o)
        self.assertEqual(z['predictions'][0],0);self.assertTrue(z['abstain'][0])
    def test_nonblank_disagreement_abstains_without_override(self):
        b=base([3]+[0]*80);f=[{'suspect_ink':False}]*81
        z=c.fuse(b,f,{'predictions':[5]+[None]*80})
        self.assertEqual(z['predictions'][0],3);self.assertTrue(z['abstain'][0])
    def test_unrouted_none_is_never_an_invalid_prediction_in_output(self):
        z=c.fuse(base(),[{'suspect_ink':False}]*81,{'predictions':[None]*81})
        self.assertEqual(z['predictions'],[0]*81);self.assertFalse(any(z['abstain']))
    def test_selective_cell_resume_skips_recognizer(self):
        with TemporaryDirectory() as d,patch.object(c.e,'digest',return_value='candidate'):
            im=np.full((42,42),255,np.uint8);p=Path(d)/'cell.json';predict=Mock(return_value=[([], '3', .8)])
            plan={'cache':{}};one,_=c.get_cell(im,p,plan,predict)
            predict.assert_called_once();predict.side_effect=AssertionError('completed')
            two,_=c.get_cell(im,p,plan,predict);self.assertEqual(one,two)
            with self.assertRaises(ValueError):c.get_cell(im-1,p,plan,predict)
    def test_exact_cache_reuse_never_loads_ocr(self):
        with TemporaryDirectory() as d,patch.object(c.e,'digest',return_value='candidate'),patch.object(c,'cached') as cache,patch.object(c.e,'predictor') as load:
            cache.return_value={'prediction':3,'raw':[{'text':'3','score':.8}],'reason':'test'}
            z,predict=c.get_cell(np.zeros((42,42),np.uint8),Path(d)/'cell.json',{},None)
            self.assertEqual(z['source'],'verified_exact_cache');load.assert_not_called();self.assertIsNone(predict)
    def test_changed_cache_stops(self):
        im=np.zeros((42,42),np.uint8)
        with patch.object(c.e,'digest',return_value='changed'),patch.object(c.e,'path',return_value=Path('fake')):
            with self.assertRaises(ValueError):c.cached({'cache':{c.e.bhash(im):{'path':'fake','sha256':'expected'}}},im)
    def test_partial_ocr_checkpoint_does_not_invent_complete_output(self):
        with TemporaryDirectory() as d,patch.object(c.e,'digest',return_value='candidate'):
            p=Path(d)/'cell.json';call=Mock(side_effect=KeyboardInterrupt())
            with self.assertRaises(KeyboardInterrupt):c.get_cell(np.zeros((42,42),np.uint8),p,{'cache':{}},call)
            self.assertFalse(p.exists())
    def test_timing_measures_real_selective_calls_no_cache(self):
        raw=np.full((81,42,42),255,np.uint8);model=Mock()
        scores=np.zeros((81,10));scores[:,0]=2;model.decision_function.return_value=scores
        call=Mock(return_value=[([], '3', .8)])
        f=[{'suspect_ink':False} for _ in range(81)];f[0]['suspect_ink']=True
        with patch.object(c.e,'ink',side_effect=f),patch('src.benchmark_recognition.hog_features',return_value=np.zeros((81,900))):
            z=c.timed_board(raw,model,call)
        call.assert_called_once();self.assertEqual(z['queries'],1)
        self.assertEqual(z['policy']['predictions'][0],3)
        self.assertEqual(set(z['times_seconds']),{'preprocessing','hog','svm','routing_and_pixel','selective_easyocr','fusion','total_warm'})
    def test_metrics_keep_review_errors_in_raw_denominator(self):
        row={'key':'x','puzzle_id':'p','cohort':'validation','labels':[0]*81}
        policy={'predictions':[1]+[0]*80,'abstain':[True]+[False]*80}
        with patch.object(c.e,'baseline',return_value=base()):
            z=c.comparison([row],[{'policy':policy,'query_count':1,'new_calls':1,'cache_reuses':0}])
        self.assertFalse(z['protective_pass']);self.assertEqual(z['review_error_cells'],1)
        self.assertEqual(z['candidate_metrics']['cells'],81);self.assertEqual(z['unreviewed_boards'],0)
        self.assertEqual(z['new_blank_errors'],1)
    def test_safety_gate_prevents_worker(self):
        from src import svm_memory_benchmark as safety
        with TemporaryDirectory() as d,patch.object(c,'OUT',Path(d)),patch.object(c.e,'OUT',Path(d)),patch.object(safety,'system_sample',return_value={'available_bytes':2*1024**3,'commit_ratio':.5}),patch.object(c.subprocess,'Popen') as spawn:
            with self.assertRaisesRegex(RuntimeError,'NOT_STARTED_SAFETY_GATE'):c.supervise('protect')
            spawn.assert_not_called();self.assertFalse((Path(d)/'active-run.lock').exists())

if __name__=='__main__':main()
