"""Tiny synthetic arrays and fake predictors only. No project data/models or heavy jobs."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,main
from unittest.mock import Mock,patch
from types import SimpleNamespace
import json
import numpy as np
from src import ocr_improvement_experiments as e

def fixture():
    x=np.full((42,42),255,np.uint8);x[15:24,11:16]=30;return x
def base(pred=None):
    pred=pred or [0]*81;s=np.zeros((81,10));s[np.arange(81),pred]=2
    return {'predictions':pred,'scores':{'values':s.tolist(),'classes':list(range(10))},'labels':[0]*81}
def row():return {'key':'fixture','cohort':'real','puzzle_id':'p','labels':[0]*81,'baseline':{'sha256':'fixture-sha'}}
def identity():return {'plan_sha256':'test','scope':'real'}

class PureTests(TestCase):
    def test_uniform_bright_dark_and_low_contrast_do_not_invent_components(self):
        for value in (0,20,120,255):
            x=np.full((42,42),value,np.uint8);self.assertFalse(e.ink(x)['suspect_ink'])
            z,info=e.center_cell(x);np.testing.assert_array_equal(z,x);self.assertFalse(info['applied'])
        x=np.full((42,42),240,np.uint8);x[15:25,15:20]=225
        self.assertFalse(e.ink(x)['suspect_ink'])
    def test_shadow_is_a_proxy_not_certified_glyph(self):
        x=np.full((42,42),230,np.uint8);x[6:36,:]=70
        self.assertTrue(e.ink(x)['suspect_ink']);z,info=e.center_cell(x)
        self.assertFalse(info['applied']);np.testing.assert_array_equal(x,z)
    def test_grid_lines_are_not_centered(self):
        for x in (np.full((42,42),255,np.uint8),np.full((42,42),255,np.uint8)):
            x[18:20,:]=0;z,info=e.center_cell(x)
            self.assertFalse(info['applied']);self.assertEqual(info['reason'],'grid_like_long_structure')
    def test_translation_is_bounded_integer_and_preserves_every_nonwhite_pixel(self):
        x=fixture();original=x.copy();z,info=e.center_cell(x)
        self.assertTrue(info['applied']);self.assertLessEqual(abs(info['dx']),4);self.assertLessEqual(abs(info['dy']),4)
        np.testing.assert_array_equal(x,original);self.assertEqual(z.shape,(42,42))
        self.assertEqual(sorted(z[z!=255].tolist()),sorted(x[x!=255].tolist()))
        self.assertEqual(info['nonwhite_pixels_lost'],0)
    def test_faint_boundary_pixel_prevents_loss_instead_of_silently_dropping_it(self):
        x=fixture();x[12,-1]=254;z,info=e.center_cell(x)
        self.assertEqual(info['reason'],'would_discard_nonwhite_pixels');np.testing.assert_array_equal(x,z)
    def test_component_touching_proxy_window_is_unchanged(self):
        x=np.full((42,42),255,np.uint8);x[3:20,10:14]=0
        z,info=e.center_cell(x);self.assertEqual(info['reason'],'component_touches_proxy_window');np.testing.assert_array_equal(z,x)
    def test_schema_rejects_non_gray42(self):
        with self.assertRaises(ValueError):e.center_cell(np.ones((40,42),np.uint8))
    def test_ocr_multidigit_and_multiple_tokens_are_not_shortened(self):
        self.assertEqual(e.legacy.ocr_decision([([], '13', .99)])[0],-1)
        self.assertEqual(e.legacy.ocr_decision([([], '1', .99),([], '3', .99)])[0],-1)
        self.assertEqual(e.legacy.ocr_decision([([], '3', .01)])[0],3)
        self.assertEqual(e.legacy.ocr_decision([([], '', 0)])[0],0)
    def test_ocr_factory_disables_downloads_detector_gpu_and_uses_frozen_call_contract(self):
        torch=Mock();ocr=Mock();reader=Mock();ocr.Reader.return_value=reader
        reader.recognize.return_value=[([], '3', .8)]
        with patch.dict('sys.modules',{'torch':torch,'easyocr':ocr}):
            predict=e.predictor('easyocr-auto');predict(np.full((42,42),255,np.uint8))
        torch.use_deterministic_algorithms.assert_called_once_with(True)
        self.assertFalse(ocr.Reader.call_args.kwargs['download_enabled']);self.assertFalse(ocr.Reader.call_args.kwargs['detector']);self.assertFalse(ocr.Reader.call_args.kwargs['gpu'])
        self.assertEqual(reader.recognize.call_args.kwargs['allowlist'],'123456789');self.assertEqual(reader.recognize.call_args.kwargs['horizontal_list'],[[0,42,0,42]])
    def test_routing_does_not_use_labels_or_image_ids(self):
        b=base([1]*81);c={'predictions':[1]*81};f=[{'suspect_ink':False}]*81
        first=e.routing(b,c,f);b['labels']=[9]*81;b['image_id']='R06_diffuse'
        self.assertEqual(first,e.routing(b,c,f));self.assertEqual(sum(bool(x) for x in first),81) # all conflict, not just low margins
    def test_low_margin_tie_is_row_major_and_bounded_when_no_conflicts(self):
        p=[0]*81
        for i in range(8):p[i]=i+1
        b=base(p);r=e.routing(b,{'predictions':p},[{'suspect_ink':False}]*81)
        self.assertEqual([i for i,rs in enumerate(r) if 'low_margin_rank' in rs],list(range(5)))
    def test_pixel_evidence_required_and_raw_score_scale_not_used(self):
        b=base();c={'predictions':[0]*81,'centering':[{'applied':False}]*81};o={'predictions':[5]*81};f=[{'suspect_ink':False} for _ in range(81)]
        z=e.fuse(b,c,o,f,'ink-ocr');self.assertEqual(z['predictions'],b['predictions'])
        f[0]['suspect_ink']=True;z=e.fuse(b,c,o,f,'ink-ocr');self.assertEqual(z['predictions'][0],5)
    def test_new_conflict_rejects_override_and_abstains(self):
        p=[0]*81;p[1]=5;b=base(p);f=[{'suspect_ink':False} for _ in range(81)];f[0]['suspect_ink']=True
        c={'predictions':p,'centering':[{'applied':False}]*81};o={'predictions':[5]*81}
        z=e.fuse(b,c,o,f,'ink-ocr');self.assertEqual(z['predictions'][0],0);self.assertTrue(z['abstain'][0])
    def test_disagreement_or_higher_ocr_score_alone_does_not_override_nonblank(self):
        p=[0]*81;p[0]=5;b=base(p);c={'predictions':[6]+[0]*80,'centering':[{'applied':False}]*81}
        z=e.fuse(b,c,{'predictions':[6]+[0]*80},[{'suspect_ink':False}]*81,'consensus')
        self.assertEqual(z['predictions'][0],5);self.assertTrue(z['abstain'][0])
    def test_invalid_ocr_retains_baseline_but_not_silent_acceptance(self):
        b=base();f=[{'suspect_ink':False} for _ in range(81)];f[0]['suspect_ink']=True
        z=e.fuse(b,{'predictions':[0]*81,'centering':[{'applied':False}]*81},{'predictions':[-1]*81},f,'ink-ocr')
        self.assertEqual(z['predictions'][0],0);self.assertTrue(z['abstain'][0]);self.assertFalse(z['manual_corrections'])
    def test_agreeing_models_do_not_hide_existing_sudoku_conflicts(self):
        p=[0]*81;p[0]=p[1]=5;b=base(p)
        z=e.fuse(b,{'predictions':p,'centering':[{'applied':False}]*81},{'predictions':p},[{'suspect_ink':False}]*81,'consensus')
        self.assertTrue(z['abstain'][0]);self.assertTrue(z['abstain'][1])

class ResumeTests(TestCase):
    def deps(self,x=None):
        return {'loader':Mock(return_value=np.stack([fixture()]*81) if x is None else x),
                'baseline':Mock(return_value=base()),'factory':Mock(),'verify_source':Mock()}
    def test_center_resume_does_not_reload_predictor_or_recompute_completed_cases(self):
        with TemporaryDirectory() as d:
            deps=self.deps();pred=Mock(return_value=np.tile(np.arange(10),(81,1)));deps['factory'].return_value=pred
            one=e.execute_cases([row()],Path(d),'center-b',identity(),deps=deps)
            self.assertEqual(pred.call_count,1);self.assertTrue((Path(d)/one[0]['centered_array']).exists())
            deps['factory'].side_effect=AssertionError('must not load');deps['loader'].side_effect=AssertionError('must not load')
            two=e.execute_cases([row()],Path(d),'center-b',identity(),deps=deps);self.assertEqual(one,two)
    def test_unchanged_centering_reuses_all_saved_predictions(self):
        with TemporaryDirectory() as d:
            deps=self.deps(np.full((81,42,42),255,np.uint8));deps['factory'].side_effect=AssertionError('no inference')
            z=e.execute_cases([row()],Path(d),'center-b',identity(),deps=deps)[0]
            self.assertEqual(z['inference_cells'],0);self.assertEqual(z['unchanged_predictions_reused'],81)
    def test_cell_level_easyocr_resume_after_interruption(self):
        with TemporaryDirectory() as d:
            deps=self.deps();counter=[0]
            def call(im):
                counter[0]+=1
                if counter[0]==4:raise KeyboardInterrupt()
                return [([], '13', .9)]
            deps['factory'].return_value=call
            with self.assertRaises(KeyboardInterrupt):e.execute_cases([row()],Path(d),'easyocr-auto',identity(),deps=deps)
            self.assertEqual(len(list((Path(d)/'cells/fixture').glob('*.json'))),3)
            resumed=Mock(return_value=[([], '3', .8)]);deps['factory'].return_value=resumed
            z=e.execute_cases([row()],Path(d),'easyocr-auto',identity(),deps=deps)[0]
            self.assertEqual(resumed.call_count,78);self.assertEqual(z['predictions'][:3],[-1]*3)
            deps['factory'].side_effect=AssertionError('completed');e.execute_cases([row()],Path(d),'easyocr-auto',identity(),deps=deps)
    def test_corrupt_completed_result_or_changed_identity_stops(self):
        with TemporaryDirectory() as d:
            deps=self.deps();e.execute_cases([row()],Path(d),'blank-audit',identity(),deps=deps)
            with self.assertRaises(ValueError):e.execute_cases([row()],Path(d),'blank-audit',{'plan_sha256':'changed'},deps=deps)
            p=Path(d)/'cases/fixture.json';data=json.loads(p.read_text());data['predictions'][0]=9;p.write_text(json.dumps(data))
            with self.assertRaises(ValueError):e.execute_cases([row()],Path(d),'blank-audit',identity(),deps=deps)
    def test_source_B_mismatch_stops_before_predictor(self):
        with TemporaryDirectory() as d:
            r=row();r['B_bytes_sha256']='wrong';deps=self.deps()
            with self.assertRaises(ValueError):e.execute_cases([r],Path(d),'center-b',identity(),deps=deps)
            deps['factory'].assert_not_called()
    def test_changed_source_on_resume_stops_without_loading_model(self):
        with TemporaryDirectory() as d:
            deps=self.deps();e.execute_cases([row()],Path(d),'blank-audit',identity(),deps=deps)
            deps['verify_source'].side_effect=ValueError('source hash changed')
            with self.assertRaises(ValueError):e.execute_cases([row()],Path(d),'blank-audit',identity(),deps=deps)
            deps['factory'].assert_not_called()
    def test_offline_cascade_never_loads_a_model(self):
        with TemporaryDirectory() as d:
            deps=self.deps();deps['factory'].side_effect=AssertionError('no models')
            c={'predictions':[0]*81,'centering':[{'applied':False}]*81,'payload_sha256':'c'}
            o={'predictions':[-1]*81,'payload_sha256':'o'}
            deps['dependency']=lambda name,*args:c if name=='center-b' else o
            z=e.execute_cases([row()],Path(d),'cascade-offline',identity(),deps=deps)[0]
            self.assertEqual(z['inference_calls'],0);self.assertEqual(set(z['policies']),{'ink-ocr','consensus'})
    def test_abstain_and_invalid_predictions_remain_in_metric_denominators(self):
        rows=[row()];records=[dict(predictions=[-1]+[0]*80,queried=[True]*81)]
        report=e.summarize_records(rows,records,'easyocr-auto',old_loader=lambda r:base())
        self.assertEqual(report['candidate']['metrics']['cells'],81)
        self.assertEqual(report['candidate']['metrics']['invalid_on_blank'],1)
        self.assertFalse(report['candidate']['screen_pass'])
    def test_protected_equal_baseline_can_pass_without_artificial_gain_requirement(self):
        r=row();r['cohort']='validation';report=e.summarize_records([r],[{'predictions':[0]*81,'centering':[{'reason':'no_component'}]*81}],'center-b',old_loader=lambda r:base())
        # Center summary also needs the per-cell guard decisions.
        self.assertTrue(report['candidate']['screen_pass'])

class SafetyTests(TestCase):
    def test_low_memory_does_not_launch_worker_and_releases_only_own_lock(self):
        with TemporaryDirectory() as d,patch.object(e,'OUT',Path(d)):
            from src import svm_memory_benchmark as safety
            args=SimpleNamespace(scope='real',experiment='easyocr-auto',candidate=None)
            with patch.object(safety,'system_sample',return_value={'available_bytes':1024**3,'commit_ratio':.5}),patch.object(e.subprocess,'Popen') as spawn:
                with self.assertRaisesRegex(RuntimeError,'NOT_STARTED_SAFETY_GATE'):e.supervise(args)
                spawn.assert_not_called()
            self.assertFalse((Path(d)/'active-run.lock').exists())
    def test_active_run_lock_blocks_concurrent_worker_without_overwrite(self):
        with TemporaryDirectory() as d,patch.object(e,'OUT',Path(d)):
            lock=Path(d)/'active-run.lock';lock.write_text('123')
            args=SimpleNamespace(scope='real',experiment='center-b',candidate=None)
            with patch.object(e.subprocess,'Popen') as spawn:
                with self.assertRaises(FileExistsError):e.supervise(args)
                spawn.assert_not_called()
            self.assertEqual(lock.read_text(),'123')

if __name__=='__main__':main()
