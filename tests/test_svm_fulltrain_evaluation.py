"""Tiny fake scores only: never load/run trained models or project data."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,main
from unittest.mock import Mock,patch
import numpy as np
from src import svm_fulltrain_evaluation as e


def row(cohort='real-reference',key='test',old=True):
    return {'cohort':cohort,'case_id':key,'puzzle_id':'p','labels':[0]*81,
      'metadata':{'font_id':'font','family':'real','severity':'diffuse','condition':'R01_diffuse','parameters':{}},
      'source':{'kind':'test'},'old':{'A':None,'B':None} if not old else {'A':{'path':'dummy','sha256':'h'},'B':{'path':'dummy','sha256':'h'}}}


def identity(arm='A'):
    return {'version':e.VERSION,'plan_sha256':'p','arm':arm,'model_path':'new.joblib',
      'model_sha256':'new','old_model_sha256':'old','threads':2}


class FakeModel:
    classes_=np.arange(10)
    def __init__(self):self.calls=0
    def decision_function(self,h):
        self.calls+=1;s=np.zeros((len(h),10));s[:,0]=1;return s


class EvaluationTests(TestCase):
    def fixture(self,tmp,arm='A'):
        r=row();original={'labels':r['labels'],'predictions':r['labels'],'scores':None}
        loader=Mock(return_value=np.full((81,42,42),100,np.uint8))
        features=Mock(return_value=np.zeros((81,900),np.float32));model=FakeModel();factory=Mock(return_value=model)
        return r,original,loader,features,model,factory

    def test_only_new_fake_model_runs_and_completed_cases_resume_without_models(self):
        with TemporaryDirectory() as tmp,patch.object(e,'OUT',Path(tmp)):
            r,old,load,h,m,factory=self.fixture(tmp)
            with patch.object(e,'old_record',return_value=(old,'h')):
                result=e.evaluate_rows([r],identity(),factory=factory,loader=load,feature_fn=h)
                self.assertEqual(result['predictions'],81);self.assertEqual(m.calls,1);self.assertEqual(factory.call_count,1)
                factory.reset_mock();load.reset_mock();h.reset_mock()
                result=e.evaluate_rows([r],identity(),factory=factory,loader=load,feature_fn=h)
                factory.assert_not_called();load.assert_not_called();h.assert_not_called()
                self.assertEqual(result['new_cases_this_invocation'],0)

    def test_corrupt_resume_stops_before_model_load(self):
        with TemporaryDirectory() as tmp,patch.object(e,'OUT',Path(tmp)):
            r,old,load,h,m,factory=self.fixture(tmp)
            with patch.object(e,'old_record',return_value=(old,'h')):
                e.evaluate_rows([r],identity(),factory=factory,loader=load,feature_fn=h)
                path=Path(tmp)/'A/real-reference/test.json';v=e.safety.read(path);v['labels'][0]=9;e.safety.atomic(path,v)
                factory.reset_mock()
                with self.assertRaises(ValueError):e.evaluate_rows([r],identity(),factory=factory,loader=load,feature_fn=h)
                factory.assert_not_called()

    def test_first_validation_B_cannot_run_without_extra_approval(self):
        with TemporaryDirectory() as tmp,patch.object(e,'OUT',Path(tmp)):
            r=row('validation',old=False);factory=Mock()
            with self.assertRaisesRegex(ValueError,'explicit|approval|requires'):
                e.evaluate_rows([r],identity('B'),factory=factory)
            factory.assert_not_called()

    def test_first_validation_B_shares_features_and_never_reruns_valid_old_reference(self):
        with TemporaryDirectory() as tmp,patch.object(e,'OUT',Path(tmp)):
            r=row('validation',old=False);new=FakeModel();old=FakeModel()
            factory=Mock(side_effect=[new,old]);load=Mock(return_value=np.full((81,42,42),100,np.uint8))
            h=Mock(return_value=np.zeros((81,900),np.float32))
            e.evaluate_rows([r],identity('B'),True,factory=factory,loader=load,feature_fn=h)
            self.assertEqual(new.calls,1);self.assertEqual(old.calls,1);self.assertEqual(h.call_count,1)
            # Simulate interruption after old B was committed but new case is absent.
            (Path(tmp)/'B/validation/test.json').unlink();(Path(tmp)/'B/completion.json').unlink()
            factory=Mock(return_value=new);h.reset_mock()
            result=e.evaluate_rows([r],identity('B'),False,factory=factory,loader=load,feature_fn=h)
            self.assertEqual(result['old_Validation_B_first_cases_this_invocation'],0)
            self.assertEqual(factory.call_count,1);self.assertEqual(old.calls,1)

    def test_preprocessing_hash_mismatch_detects_input_incomparability(self):
        with TemporaryDirectory() as tmp,patch.object(e,'OUT',Path(tmp)):
            r,old,load,h,m,factory=self.fixture(tmp);old['source_crop_sha256']='wrong'
            with patch.object(e,'old_record',return_value=(old,'h')):
                with self.assertRaisesRegex(ValueError,'pixel pipeline'):e.evaluate_rows([r],identity('B'),factory=factory,loader=load,feature_fn=h)
            self.assertEqual(m.calls,0);h.assert_not_called()

    def test_invalid_score_class_order_and_shape_rejected(self):
        model=FakeModel();model.classes_=np.arange(10)[::-1]
        with self.assertRaises(ValueError):e.infer(model,np.zeros((81,900),np.float32))
        model=FakeModel();model.decision_function=Mock(return_value=np.zeros((80,10)))
        with self.assertRaises(ValueError):e.infer(model,np.zeros((81,900),np.float32))

    def test_record_reference_hash_and_timing_integrity(self):
        with TemporaryDirectory() as tmp,patch.object(e,'OUT',Path(tmp)):
            r,old,load,h,m,factory=self.fixture(tmp)
            with patch.object(e,'old_record',return_value=(old,'h')):
                e.evaluate_rows([r],identity(),factory=factory,loader=load,feature_fn=h)
            v=e.safety.read(Path(tmp)/'A/real-reference/test.json')
            with self.assertRaises(ValueError):e.check_record(v,identity(),r,'other')
            v['timing']['decision']=-1;v.pop('payload_sha256');v['payload_sha256']=e.io.payload_hash(v)
            with self.assertRaises(ValueError):e.check_record(v,identity(),r,'h')

    def test_metrics_and_puzzle_bootstrap_not_independent_image_count(self):
        rows=[row(key=str(i)) for i in range(6)]
        for i,r in enumerate(rows):r['puzzle_id']='p'+str(i//3)
        y=np.zeros((6,81),int);n=y.copy();old=y.copy();old[:3,0]=1
        stats=e.paired(rows,n,old,20261125)
        self.assertEqual(stats['puzzle_clusters'],2);self.assertEqual(stats['board_delta'],.5)
        self.assertEqual(stats,e.paired(rows,n,old,20261125))
        metrics=e.metric(y,old);self.assertEqual(metrics['blank_to_digit'],3)
        self.assertIsNone(metrics['digit_accuracy'])

    def test_summarize_targets_old_failed_and_newly_regressed_photos(self):
        with TemporaryDirectory() as tmp,patch.object(e,'OUT',Path(tmp)),patch.dict(e.COHORTS,{'real-reference':1},clear=True):
            r,old,load,h,m,factory=self.fixture(tmp);old['predictions']=[1]+[0]*80
            with patch.object(e,'old_record',return_value=(old,'h')):
                e.evaluate_rows([r],identity(),factory=factory,loader=load,feature_fn=h)
                e.summarize([r],identity())
            report=e.safety.read(Path(tmp)/'A/comparison.json')['cohorts']['real-reference']
            self.assertEqual(report['gained_boards'],1);self.assertEqual(report['per_case'][0]['new_errors'],0)

    def test_gate_failure_preserves_completed_record_and_resume(self):
        with TemporaryDirectory() as tmp,patch.object(e,'OUT',Path(tmp)):
            r,old,load,h,m,factory=self.fixture(tmp)
            gate=Mock(side_effect=[None,RuntimeError('safety')])
            with patch.object(e,'old_record',return_value=(old,'h')):
                with self.assertRaises(RuntimeError):e.evaluate_rows([r],identity(),factory=factory,loader=load,feature_fn=h,gate=gate)
                factory.reset_mock()
                e.evaluate_rows([r],identity(),factory=factory,loader=load,feature_fn=h)
                factory.assert_not_called()

    def test_validation_A_reuses_HOG_without_feature_generation(self):
        with TemporaryDirectory() as tmp,patch.object(e,'OUT',Path(tmp)):
            r,old,load,h,m,factory=self.fixture(tmp)
            r['cohort']='validation';r['source']={'kind':'validation-cache','board_index':0}
            with patch.object(e,'old_record',return_value=(old,'h')),patch.object(e.np,'load',return_value=np.zeros((81,900),np.float32)):
                e.evaluate_rows([r],identity(),factory=factory,loader=load,feature_fn=h)
            h.assert_not_called();self.assertEqual(m.calls,1)

    def test_fixed_latency_panel_is_bounded_and_completed_result_reused(self):
        with TemporaryDirectory() as tmp,patch.object(e,'OUT',Path(tmp)):
            rows=[row('real-automatic',str(i)) for i in range(18)]
            plan={'new_model_sha256':'n','old_model_sha256':'o','model_path':'new.joblib'}
            old=FakeModel();new=FakeModel();factory=Mock(side_effect=[old,new])
            loader=Mock(return_value=np.full((81,42,42),100,np.uint8));h=Mock(return_value=np.zeros((81,900),np.float32))
            sample={'available_bytes':8*e.full.G,'commit_ratio':.3}
            e.safety.atomic(Path(tmp)/'plan.json',{})
            with patch.object(e,'verify_plan',return_value=(plan,rows)),patch.object(e.safety,'system_sample',return_value=sample),\
                 patch.object(e.safety,'process_sample',return_value=(100,100,False)):
                result=e.latency(factory,loader,h)
                self.assertEqual(old.calls,40);self.assertEqual(new.calls,40);self.assertEqual(h.call_count,40)
                self.assertEqual(len(result['arms']['A']['raw_decision_seconds']['new']),18)
                factory.reset_mock();e.latency(factory,loader,h);factory.assert_not_called()

    def test_completed_summary_does_not_prevent_resume_or_overwrite_completion(self):
        with TemporaryDirectory() as tmp,patch.object(e,'OUT',Path(tmp)),patch.dict(e.COHORTS,{'real-reference':1},clear=True):
            r,old,load,h,m,factory=self.fixture(tmp)
            with patch.object(e,'old_record',return_value=(old,'h')):
                e.evaluate_rows([r],identity(),factory=factory,loader=load,feature_fn=h)
                e.summarize([r],identity());path=Path(tmp)/'A/completion.json';saved=path.read_bytes()
                factory.reset_mock();e.evaluate_rows([r],identity(),factory=factory,loader=load,feature_fn=h)
                factory.assert_not_called();self.assertEqual(path.read_bytes(),saved)

    def test_missing_accepted_prediction_is_corruption_not_automatic_inference(self):
        with TemporaryDirectory() as tmp,patch.object(e,'OUT',Path(tmp)):
            r,old,load,h,m,factory=self.fixture(tmp)
            with patch.object(e,'old_record',return_value=(old,'h')):
                e.evaluate_rows([r],identity(),factory=factory,loader=load,feature_fn=h)
                (Path(tmp)/'A/real-reference/test.json').unlink();factory.reset_mock()
                with self.assertRaisesRegex(ValueError,'missing/corrupt'):
                    e.evaluate_rows([r],identity(),factory=factory,loader=load,feature_fn=h)
                factory.assert_not_called()


if __name__=='__main__':main()
