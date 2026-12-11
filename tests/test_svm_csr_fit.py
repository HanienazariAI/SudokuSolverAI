"""Tiny/mocked Fit protocol tests. NO real estimator is trained or inferred."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase,main
from unittest.mock import Mock,patch
import warnings
import numpy as np
from scipy import sparse
from src import svm_csr_fit as f


class FakeEstimator:
    """Preset fake state and fake scores, not a learned model."""
    def __init__(self,delta=0):
        self.classes_=np.arange(10);self.coef_=np.zeros((10,3));self.coef_[0,0]=delta
        self.intercept_=np.zeros(10);self.n_iter_=14;self.fit_calls=0;self.score_calls=0
    def get_params(self):return f.PARAMS.copy()
    def fit(self,x,y):self.fit_calls+=1;return self
    def decision_function(self,x):
        self.score_calls+=1;v=np.zeros((len(x),10));v[:,0]=1;return v


class FitTests(TestCase):
    def plan(self):return {'parameters':f.PARAMS.copy(),'train_class_counts':[1]*10,
         'balanced_class_weights':[1.]*10,'rtol':1e-6,'atol':1e-8,'prediction_batch_rows':27}
    def fixture(self,folder,new=None,validator=None):
        reference=FakeEstimator();reference.fit=Mock(side_effect=AssertionError('Dense retraining forbidden'))
        reference.decision_function=Mock(side_effect=AssertionError('Dense inference forbidden'))
        new=new or FakeEstimator();x=sparse.csr_matrix(np.eye(10,3));y=np.arange(10,dtype=np.uint8)
        events=[]
        def save(model,path):Path(path).write_bytes(b'fake-unit-test-model')
        result=f.fit_compare(self.plan(),folder,reference,new,x,y,np.zeros((81,3)),np.zeros(81,np.uint8),
                             np.zeros(81,np.int8),validator or (lambda m,a,b:(a,b)),save,
                             lambda name,details:events.append((name,details)))
        reference.fit.assert_not_called();reference.decision_function.assert_not_called()
        return result,new,events

    def test_reference_never_runs_and_only_new_fake_fits_once(self):
        with TemporaryDirectory() as tmp:
            result,new,events=self.fixture(Path(tmp))
            self.assertEqual(new.fit_calls,1);self.assertEqual(new.score_calls,3)
            self.assertEqual(result['status'],'EQUIVALENCE_PASS')
            self.assertTrue(all(result['external_validation_sharing'].values()))
            names=[x[0] for x in events];self.assertLess(names.index('fit_finished'),names.index('new_model_Validation_inference_started'))

    def test_coefficient_difference_with_same_predictions_is_not_silent_pass(self):
        with TemporaryDirectory() as tmp:
            result,_,_=self.fixture(Path(tmp),FakeEstimator(delta=1e-3))
            self.assertEqual(result['status'],'COMPARISON_REVIEW_REQUIRED')
            self.assertTrue(result['practical_comparison']['prediction_agreement'])
            self.assertFalse(result['coefficient_comparison']['within_tolerance'])
            self.assertTrue((Path(tmp)/'csr-C1.0.joblib').exists())

    def test_tolerances_and_nonfinite_mismatch(self):
        self.assertTrue(f.difference([1e-10],[0])['within_tolerance'])
        self.assertFalse(f.difference([1e-5],[0])['within_tolerance'])
        self.assertFalse(f.difference([np.nan],[0])['within_tolerance'])
        self.assertFalse(f.difference([1,2],[1])['within_tolerance'])

    def test_reference_payload_hash_distinguished_from_npy_file_hash(self):
        import hashlib
        a=np.array([0,1,9],np.int8)
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'pred.npy';np.save(p,a)
            self.assertEqual(f.prediction_payload_hash(a),hashlib.sha256(a.tobytes()).hexdigest())
            self.assertNotEqual(f.prediction_payload_hash(a),f.safety.digest(p))

    def test_validation_copies_are_measured(self):
        with TemporaryDirectory() as tmp:
            result,_,_=self.fixture(Path(tmp),validator=lambda m,a,b:(a.copy(),b.copy()))
            self.assertTrue(all(v is False for v in result['external_validation_sharing'].values()))

    def test_changed_labels_rejected_before_fit(self):
        estimator=FakeEstimator()
        with TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):self.fixture(Path(tmp),estimator,validator=lambda m,a,b:(a,np.roll(b,1)))
            self.assertEqual(estimator.fit_calls,0)

    def test_convergence_warning_is_not_accepted(self):
        from sklearn.exceptions import ConvergenceWarning
        estimator=FakeEstimator()
        def warned(x,y):warnings.warn('fake did not converge',ConvergenceWarning);return estimator
        estimator.fit=warned
        with TemporaryDirectory() as tmp:
            result,_,_=self.fixture(Path(tmp),estimator)
            self.assertFalse(result['converged']);self.assertEqual(result['status'],'COMPARISON_REVIEW_REQUIRED')

    def test_prediction_mismatch_saved_and_rejected(self):
        estimator=FakeEstimator()
        def wrong(x):
            v=np.zeros((len(x),10));v[:,1]=1;return v
        estimator.decision_function=wrong
        with TemporaryDirectory() as tmp:
            result,_,_=self.fixture(Path(tmp),estimator)
            self.assertEqual(result['practical_comparison']['different_cells'],81)
            self.assertEqual(result['status'],'COMPARISON_REVIEW_REQUIRED')

    def test_cli_gates_and_worker_guard(self):
        with patch('sys.argv',['fit','run']),patch.object(f,'run') as run:
            with self.assertRaises(SystemExit):f.main()
            run.assert_not_called()
        with patch.dict('os.environ',{},clear=True):
            with self.assertRaises(ValueError):f.worker('not-read.json','unused')

    def test_preflight_low_memory_never_starts_worker(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);plan={'train_shape':[124416,900],'prediction_batch_rows':972}
            with patch.object(f,'OUT',root),patch.object(f,'verify_plan',return_value=plan),\
                 patch.object(f.safety,'system_sample',return_value={'available_bytes':1,'commit_ratio':.1}),\
                 patch.object(f.subprocess,'Popen') as spawn:
                self.assertFalse(f.run());spawn.assert_not_called()
                self.assertEqual(f.safety.read(root/'case/supervisor.json')['status'],'NOT_STARTED_SAFETY_GATE')

    def test_stop_record_cannot_be_retried(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);case=root/'case';case.mkdir();f.safety.atomic(case/'supervisor.json',{'status':'STOPPED_SAFETY_LIMIT'})
            with patch.object(f,'OUT',root),patch.object(f,'verify_plan',return_value={'train_shape':[124416,900],'prediction_batch_rows':972}),patch.object(f.subprocess,'Popen') as spawn:
                with self.assertRaises(ValueError):f.run()
                spawn.assert_not_called()

    def test_actual_sklearn_validation_of_tiny_CSR_without_fit(self):
        from sklearn.svm import LinearSVC
        from sklearn.utils.validation import validate_data
        x=sparse.csr_matrix(np.eye(3));y=np.array([0,1,2],np.uint8);model=LinearSVC(**f.PARAMS)
        a,b=validate_data(model,x,y,accept_sparse='csr',dtype=np.float64,order='C',accept_large_sparse=False)
        self.assertTrue(np.array_equal(y,b));self.assertTrue(all(f.sharing(x,a).values()))
        self.assertFalse(hasattr(model,'coef_'))

    def test_runtime_memory_stop_preserves_fixed_cap_and_does_not_train(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);plan={'train_shape':[124416,900],'prediction_batch_rows':972}
            f.safety.atomic(root/'plan.json',plan);child=Mock();child.poll.return_value=None
            with patch.object(f,'OUT',root),patch.object(f,'verify_plan',return_value=plan),\
                 patch.object(f.safety,'system_sample',return_value={'available_bytes':10*f.GiB,'commit_ratio':.2}),\
                 patch.object(f.subprocess,'Popen',return_value=child),\
                 patch.object(f.safety,'process_sample',return_value=(8*f.GiB,1,False)),\
                 patch.object(f.safety,'terminate_child') as terminate:
                self.assertFalse(f.run());terminate.assert_called_once_with(child)
            r=f.safety.read(root/'case/supervisor.json')
            self.assertEqual(r['effective_cap_bytes'],7*f.GiB);self.assertLessEqual(r['worker_time_limit_seconds'],120)
            self.assertEqual(r['reason'],'process_tree_memory_cap')

    def test_interrupt_cleans_owned_child_and_retains_evidence(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);plan={'train_shape':[124416,900],'prediction_batch_rows':972}
            child=Mock();child.poll.return_value=None
            with patch.object(f,'OUT',root),patch.object(f,'verify_plan',return_value=plan),\
                 patch.object(f.safety,'system_sample',return_value={'available_bytes':10*f.GiB,'commit_ratio':.2}),\
                 patch.object(f.subprocess,'Popen',return_value=child),\
                 patch.object(f.safety,'process_sample',side_effect=KeyboardInterrupt()),\
                 patch.object(f.safety,'terminate_child') as terminate:
                with self.assertRaises(KeyboardInterrupt):f.run()
                terminate.assert_called_once_with(child)
            self.assertIn('KeyboardInterrupt',f.safety.read(root/'case/supervisor.json')['error'])

    def test_complete_verified_run_reuses_artifacts_without_model_or_child(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);case=root/'case';case.mkdir();plan={'train_shape':[124416,900],'prediction_batch_rows':972}
            cfg={'plan':plan,'preflight_projected_tree_bytes':f.projection(plan)}
            hashes={}
            for name in f.RESULT_FILES:
                (case/name).write_bytes(b'fake completed unit-test artifact');hashes[name]=f.safety.digest(case/name)
            f.safety.atomic(case/'result.json',{'config':cfg,'files_sha256':hashes})
            f.safety.atomic(case/'supervisor.json',{'status':'EQUIVALENCE_PASS','config':cfg,'result_sha256':f.safety.digest(case/'result.json')})
            with patch.object(f,'OUT',root),patch.object(f,'verify_plan',return_value=plan),patch.object(f.subprocess,'Popen') as spawn:
                self.assertTrue(f.run());spawn.assert_not_called()
                (case/'csr-C1.0.joblib').write_bytes(b'corrupt')
                with self.assertRaises(ValueError):f.run()
                spawn.assert_not_called()


if __name__=='__main__':main()
