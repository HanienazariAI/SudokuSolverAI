"""Tiny exact-array tests and mocked supervision only; no real benchmarks/fits."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase,main
from unittest.mock import Mock,patch
import gc
import numpy as np
from scipy import sparse
from src import csr64_blocks as c
from src import svm_csr_tools as t


class BlockBuilderTests(TestCase):
    def example(self):
        return np.array([[0,1,0,3,0],[0,0,0,0,0],[.125,0,-2,0,1e-30],[0,4,0,0,0],[2,0,0,1,0]],np.float32)

    def test_exact_values_labels_order_and_shared_final_buffers(self):
        x=self.example();original=x.copy();y=np.arange(5,dtype=np.uint8)
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)/'arrays';r=c.build(x,y,folder,int(np.count_nonzero(x)),block_rows=2)
            csr,maps,shares=c.open_shared(folder,x.shape)
            self.assertTrue(np.array_equal(csr.toarray(),x));self.assertTrue(all(shares.values()))
            self.assertTrue(np.array_equal(np.load(folder/'labels.npy'),y));self.assertTrue(np.array_equal(x,original))
            self.assertTrue(r['verification']['all_values_exact']);self.assertEqual(c.check_complete(folder,x.shape),r)
            del csr,maps;gc.collect()

    def test_tiny_subnormal_nonzero_is_not_approximated_or_removed(self):
        tiny=np.nextafter(np.float32(0),np.float32(1));x=np.array([[tiny,0,-tiny]],np.float32)
        with TemporaryDirectory() as tmp:
            r=c.build(x,np.array([2],np.uint8),Path(tmp)/'out',2,block_rows=1)
            self.assertEqual(r['nnz'],2)
            self.assertTrue(np.array_equal(np.load(Path(tmp)/'out/data.npy'),[np.float64(tiny),-np.float64(tiny)]))

    def test_all_zero_matrix_and_empty_rows(self):
        with TemporaryDirectory() as tmp:
            r=c.build(np.zeros((3,4),np.float32),np.zeros(3,np.uint8),Path(tmp)/'out',0,block_rows=2)
            self.assertEqual(r['nnz'],0);self.assertEqual(np.load(Path(tmp)/'out/indptr.npy').tolist(),[0,0,0,0])

    def test_verification_never_makes_full_dense_matrix(self):
        x=self.example();calls=[];real=sparse.csr_matrix.toarray
        def watch(matrix,*args,**kwargs):
            calls.append(matrix.shape);self.assertLessEqual(matrix.shape[0],2);return real(matrix,*args,**kwargs)
        with TemporaryDirectory() as tmp,patch.object(sparse.csr_matrix,'toarray',watch):
            c.build(x,np.zeros(5,np.uint8),Path(tmp)/'out',int(np.count_nonzero(x)),block_rows=2)
        self.assertEqual(calls,[(2,5),(2,5),(1,5)])

    def test_wrong_nnz_or_nonfinite_source_cannot_complete(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            with self.assertRaises(ValueError):c.build(self.example(),np.zeros(5,np.uint8),root/'wrong',999)
            x=self.example();x[0,0]=np.nan
            with self.assertRaises(ValueError):c.build(x,np.zeros(5,np.uint8),root/'nan',10)
            self.assertFalse((root/'wrong/completion.json').exists());self.assertFalse((root/'nan/completion.json').exists())

    def test_overflow_and_invalid_labels_rejected_before_output(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):c.build(self.example(),np.zeros(5,np.uint8),Path(tmp)/'bad',2**31)
            with self.assertRaises(ValueError):c.build(self.example(),np.zeros(4,np.uint8),Path(tmp)/'bad',1)

    def test_interruption_preserves_evidence_but_no_false_completion(self):
        def stop(name,detail):
            if name=='fill_block':raise KeyboardInterrupt()
        with TemporaryDirectory() as tmp:
            target=Path(tmp)/'out';x=self.example()
            with self.assertRaises(KeyboardInterrupt):c.build(x,np.zeros(5,np.uint8),target,int(np.count_nonzero(x)),stop,block_rows=2)
            self.assertTrue((target/'data.npy').exists());self.assertFalse((target/'completion.json').exists())
            with self.assertRaises(ValueError):c.build(x,np.zeros(5,np.uint8),target,int(np.count_nonzero(x)))

    def test_changed_array_rejected_by_completed_hash(self):
        with TemporaryDirectory() as tmp:
            target=Path(tmp)/'out';x=self.example();c.build(x,np.zeros(5,np.uint8),target,int(np.count_nonzero(x)))
            data=np.load(target/'data.npy',mmap_mode='r+');data[0]+=1;data.flush();del data
            with self.assertRaises(ValueError):c.check_complete(target,x.shape)

    def test_missing_hash_or_forced_binding_copy_rejected(self):
        with TemporaryDirectory() as tmp:
            target=Path(tmp)/'out';x=self.example();c.build(x,np.zeros(5,np.uint8),target,int(np.count_nonzero(x)))
            real=sparse.csr_matrix
            def copied(*args,**kwargs):kwargs['copy']=True;return real(*args,**kwargs)
            with patch.object(sparse,'csr_matrix',copied):
                with self.assertRaises(ValueError):c.open_shared(target,x.shape)
            result=t.safety.read(target/'completion.json');result['files_sha256'].pop('labels.npy')
            t.safety.atomic(target/'completion.json',result)
            with self.assertRaises(ValueError):c.check_complete(target,x.shape)


class OrchestrationTests(TestCase):
    def plan(self):return {'rows':124416,'columns':900,'expected_nnz':25678494,'input_sha256':t.INPUT_SHA}

    def test_single_matches_original_projection_exactly(self):
        self.assertEqual(t.configuration(self.plan(),'single')['preflight_projected_tree_bytes'],1798155243)

    def test_single_uses_unchanged_legacy_supervisor_and_new_directory(self):
        with TemporaryDirectory() as tmp,redirect_stdout(StringIO()):
            folder=Path(tmp);plan=self.plan();t.safety.atomic(folder/'plan.json',plan)
            def fake(config,case,cap,reserve,timeout):
                self.assertEqual((cap,reserve),(7*t.GiB,2*t.GiB));self.assertLessEqual(timeout,60)
                cfg=t.safety.read(config);self.assertEqual(cfg['mode'],'csr_via_csr32')
                t.safety.atomic(case/'result.json',{'fake':True})
                result={'status':'ALLOCATION_ONLY_COMPLETE','config':cfg,'result_sha256':t.safety.digest(case/'result.json')}
                t.safety.atomic(case/'supervisor.json',result);return result
            with patch.object(t,'verify_plan',return_value=(folder,plan)),patch.object(t.safety,'supervise',side_effect=fake) as run:
                self.assertTrue(t.run('single'));self.assertEqual(run.call_count,1)
                run.reset_mock();self.assertTrue(t.run('single'));run.assert_not_called()

    def test_previous_single_stop_not_retried_or_overwritten(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp);case=folder/'case';case.mkdir();plan=self.plan()
            t.safety.atomic(case/'supervisor.json',{'status':'NOT_STARTED_SAFETY_GATE'})
            checksum=t.safety.digest(case/'supervisor.json')
            with patch.object(t,'verify_plan',return_value=(folder,plan)),patch.object(t.safety,'supervise') as run:
                with self.assertRaises(ValueError):t.run('single')
                run.assert_not_called();self.assertEqual(checksum,t.safety.digest(case/'supervisor.json'))

    def test_builder_prelaunch_rule_matches_previous_recorded_stop(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp);cfg={'preflight_projected_tree_bytes':2488024823}
            t.safety.atomic(folder/'config.json',cfg)
            system={'available_bytes':4191444992,'commit_ratio':.47297347539796686}
            process=Mock();process.memory_info.return_value=SimpleNamespace(rss=57290752,private=57290752)
            with patch.object(t.safety,'system_sample',return_value=system),patch.object(t.psutil,'Process',return_value=process),patch.object(t.subprocess,'Popen') as spawn:
                result=t.supervise_build(folder/'config.json',folder,60)
                self.assertEqual(result['effective_cap_bytes'],2101252096)
                self.assertEqual(result['status'],'NOT_STARTED_SAFETY_GATE');spawn.assert_not_called()

    def test_builder_runtime_cap_and_interrupt_terminate_only_its_child(self):
        for interruption in (False,True):
            with TemporaryDirectory() as tmp:
                folder=Path(tmp);t.safety.atomic(folder/'config.json',{'preflight_projected_tree_bytes':1})
                child=Mock();child.poll.return_value=None
                with patch.object(t.safety,'system_sample',return_value={'available_bytes':10*t.GiB,'commit_ratio':.2}),\
                     patch.object(t.subprocess,'Popen',return_value=child),\
                     patch.object(t.safety,'process_sample',side_effect=KeyboardInterrupt() if interruption else None,return_value=(8*t.GiB,1,False)),\
                     patch.object(t.safety,'terminate_child') as terminate:
                    if interruption:
                        with self.assertRaises(KeyboardInterrupt):t.supervise_build(folder/'config.json',folder,60)
                    else:self.assertEqual(t.supervise_build(folder/'config.json',folder,60)['status'],'STOPPED_SAFETY_LIMIT')
                    terminate.assert_called_once_with(child)
                self.assertTrue((folder/'supervisor.json').exists())

    def test_cli_requires_explicit_owner_authorization(self):
        for action in ('single','build'):
            with patch('sys.argv',['csr-tools',action]),patch.object(t,'run') as run:
                with self.assertRaises(SystemExit):t.main()
                run.assert_not_called()

    def test_worker_cannot_be_called_outside_supervisor(self):
        with patch.dict('os.environ',{},clear=True):
            with self.assertRaises(ValueError):t.build_worker('not-opened.json','not-created')

    def test_no_model_training_or_feature_extraction_entrypoints(self):
        import ast
        for module in (c,t):
            tree=ast.parse(Path(module.__file__).read_text())
            for node in ast.walk(tree):
                if isinstance(node,ast.Call):
                    name=getattr(node.func,'attr',getattr(node.func,'id',''))
                    self.assertNotIn(name,{'fit','partial_fit','predict','decision_function','hog','hog_features'})


if __name__=='__main__':main()
