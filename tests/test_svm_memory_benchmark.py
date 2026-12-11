"""Tiny conversion and mocked-supervisor tests; never run the real benchmark."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase,main
from unittest.mock import Mock,patch
import subprocess
import numpy as np
from src import svm_memory_benchmark as b


class AllocationTests(TestCase):
    def test_all_representations_preserve_values_and_input(self):
        x=np.array([[0,.125,0,3],[4,0,0,0],[0,0,0,0],[0,2,1,0]],np.float32);before=x.copy()
        for mode in b.MODES:
            phases=[];r=b.conversion(x,mode,lambda name,detail:phases.append((name,detail)))
            self.assertEqual(r['dtype'],'float64');self.assertTrue(np.array_equal(x,before))
            self.assertEqual(r['shape'],[4,4]);self.assertTrue(r['all_feature_values_verified_exact'])
            if mode!='dense64':
                self.assertEqual(r['nnz'],5);self.assertTrue(r['has_canonical_format'])
                self.assertEqual(r['data_bytes'],40)
            self.assertEqual(phases[-1][0],'final_representation_live')

    def test_zero_rows_have_no_fake_sparse_features(self):
        for mode in b.MODES[1:]:
            r=b.conversion(np.zeros((3,5),np.float32),mode,lambda *_:None)
            self.assertEqual(r['nnz'],0);self.assertEqual(r['data_bytes'],0)

    def test_invalid_conversion_rejected(self):
        with self.assertRaises(ValueError):b.conversion(np.zeros((2,3)),b.MODES[0],Mock())
        with self.assertRaises(ValueError):b.conversion(np.zeros((0,3),np.float32),b.MODES[0],Mock())
        with self.assertRaises(ValueError):b.conversion(np.zeros((2,3),np.float32),'fit',Mock())

    def test_sizes_do_not_expand_beyond_existing_Train(self):
        b.validate_sizes([64,128,256])
        for bad in ([],[0],[257],[128,64],[64,64]):
            with self.assertRaises(ValueError):b.validate_sizes(bad)

    def test_process_memory_and_time_caps(self):
        policy=b.Safety(100,20,60)
        self.assertEqual(policy.reason(1,100,10,{'available_bytes':50}),'process_tree_memory_cap')
        self.assertEqual(policy.reason(1,10,100,{'available_bytes':50}),'process_tree_memory_cap')
        self.assertEqual(policy.reason(60,10,10,{'available_bytes':50}),'wall_time_limit')

    def test_free_memory_grace_recovers_and_then_stops(self):
        p=b.Safety(100,20,60,low_grace=2)
        self.assertIsNone(p.reason(0,10,10,{'available_bytes':19}))
        self.assertIsNone(p.reason(1,10,10,{'available_bytes':30}))
        self.assertIsNone(p.reason(2,10,10,{'available_bytes':19}))
        self.assertEqual(p.reason(4,10,10,{'available_bytes':19}),'system_available_memory_reserve')

    def test_commit_gate_and_unavailable_counter_are_distinguished(self):
        p=b.Safety(100,20,60)
        self.assertEqual(p.reason(1,10,10,{'available_bytes':50,'commit_ratio':.85}),'system_commit_limit')
        self.assertIsNone(p.reason(1,10,10,{'available_bytes':50,'commit_ratio':None}))

    def test_preflight_insufficient_memory_never_starts_child(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);cfg={'preflight_projected_tree_bytes':1000}
            b.atomic(root/'config.json',cfg)
            with patch.object(b,'system_sample',return_value={'available_bytes':10,'commit_ratio':None}),patch.object(b.subprocess,'Popen') as spawn:
                r=b.supervise(root/'config.json',root,100,20,60)
                self.assertEqual(r['status'],'NOT_STARTED_SAFETY_GATE');spawn.assert_not_called()

    def test_supervisor_terminates_only_its_child_on_memory_cap(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);b.atomic(root/'config.json',{'preflight_projected_tree_bytes':1,'input_sha256':'source'})
            child=Mock();child.poll.return_value=None
            with patch.object(b,'system_sample',return_value={'available_bytes':10000,'commit_ratio':None}),\
                 patch.object(b.subprocess,'Popen',return_value=child),\
                 patch.object(b,'process_sample',return_value=(101,10,False)):
                result=b.supervise(root/'config.json',root,100,20,60)
            self.assertEqual(result['status'],'STOPPED_SAFETY_LIMIT');child.terminate.assert_called_once()
            self.assertTrue((root/'supervisor.json').exists())

    def test_interrupt_always_terminates_child_and_saves_evidence(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);b.atomic(root/'config.json',{'preflight_projected_tree_bytes':1,'input_sha256':'source'})
            child=Mock();child.poll.return_value=None
            with patch.object(b,'system_sample',return_value={'available_bytes':10000,'commit_ratio':None}),\
                 patch.object(b.subprocess,'Popen',return_value=child),\
                 patch.object(b,'process_sample',side_effect=KeyboardInterrupt()):
                with self.assertRaises(KeyboardInterrupt):b.supervise(root/'config.json',root,100,20,60)
            child.terminate.assert_called_once();self.assertIn('KeyboardInterrupt',b.read(root/'supervisor.json')['error'])

    def test_termination_fallback_waits_and_kills_exact_child(self):
        child=Mock();child.poll.return_value=None;child.wait.side_effect=[subprocess.TimeoutExpired('child',5),0]
        b.terminate_child(child);child.kill.assert_called_once()

    def test_cli_requires_owner_authorization(self):
        with patch('sys.argv',['memory-benchmark','run']),patch.object(b,'run') as run:
            with self.assertRaises(SystemExit):b.main()
            run.assert_not_called()

    def test_worker_requires_supervisor_marker(self):
        with patch.dict('os.environ',{},clear=True):
            with self.assertRaises(ValueError):b.worker('not-read.json','unused')

    def test_changed_identity_rejected_without_overwrite(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'identity.json';b.pin(p,{'mode':'dense'})
            with self.assertRaises(ValueError):b.pin(p,{'mode':'different'})
            self.assertEqual(b.read(p),{'mode':'dense'})

    def test_no_estimator_or_feature_extraction_calls_exist(self):
        import ast
        tree=ast.parse(Path(b.__file__).read_text())
        forbidden={'fit','partial_fit','predict','decision_function','hog_features'}
        calls=[n.func.attr for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)]
        self.assertFalse(forbidden.intersection(calls))

    def fixture(self,root):
        base=root/'base';base.mkdir();m=root/'metadata/manifests';m.mkdir(parents=True)
        (base/'train-hog.npy').write_bytes(b'unit-test-source-not-a-real-array')
        (m/'stage5c-comparison-puzzles.csv').write_text('unit-test')
        b.atomic(base/'hog-train.json',{'complete':True,'sha256':b.digest(base/'train-hog.npy')})
        b.atomic(base/'cache-train.json',{'complete':True})
        b.atomic(base/'plan.json',{'subset_sha256':b.digest(m/'stage5c-comparison-puzzles.csv')})
        return base

    def test_completed_cases_resume_without_spawning_or_allocating(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);base=self.fixture(root)
            def fake_supervise(config_path,folder,*limits):
                cfg=b.read(config_path);b.atomic(folder/'result.json',{'unit_test_fake_result':True})
                r={'status':'ALLOCATION_ONLY_COMPLETE','config':cfg,'result_sha256':b.digest(folder/'result.json')}
                b.atomic(folder/'supervisor.json',r);return r
            with patch.object(b,'ROOT',root),patch.object(b,'BASE',base),patch.object(b,'OUT',root/'out'),\
                 patch.object(b,'inspect_input',return_value=(486,100)) as inspect,\
                 patch.object(b,'supervise',side_effect=fake_supervise) as supervise:
                self.assertEqual(b.run([1]),'ALLOCATION_ONLY_COMPLETE');self.assertEqual(supervise.call_count,3)
                inspect.reset_mock();supervise.reset_mock()
                self.assertEqual(b.run([1]),'ALLOCATION_ONLY_COMPLETE')
                inspect.assert_not_called();supervise.assert_not_called()

    def test_invocation_time_budget_stops_before_next_child(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);base=self.fixture(root)
            with patch.object(b,'ROOT',root),patch.object(b,'BASE',base),patch.object(b,'OUT',root/'out'),\
                 patch.object(b.time,'perf_counter',side_effect=[0]+[10]*12),\
                 patch.object(b,'supervise') as supervise,patch.object(b,'inspect_input') as inspect:
                self.assertEqual(b.run([1],total_seconds=1),'STOPPED_TOTAL_TIME')
                inspect.assert_not_called();supervise.assert_not_called()


if __name__=='__main__':main()
