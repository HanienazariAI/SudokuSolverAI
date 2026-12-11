"""Tiny synthetic data / fake-estimator tests, no production extraction or Fit."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,main
from unittest.mock import patch,Mock
import warnings
import numpy as np
from scipy import sparse
from src import svm_fulltrain as f


def row(pid='p',variant='v00_clean',reuse=None,index=0):
    return {'puzzle_id':pid,'split':'train','variant_id':variant,'font_id':'roboto','puzzle':'012345678'*9,
      'reused_board_index':reuse,'board_index':index,'first_feature_row':index*81}


class FullTrainTests(TestCase):
    def test_map_reuses_correct_boards_not_old_sort_position(self):
        sources=[{'puzzle_id':p,'split':'train','puzzle':'012345678'*9} for p in ('b','a')]
        fonts=[{'puzzle_id':p,'split':'train','font_id':'roboto'} for p in ('a','b')]
        records=[{'puzzle_id':p,'split':'train','variant_id':v,'font_id':'roboto'} for p in ('b','a') for v in f.crops.VARIANTS]
        old=records[:6];labels=np.tile(np.array(list(map(int,sources[0]['puzzle'])),np.uint8),(6,1))
        mapped=f.board_map(sources,fonts,records,old,labels,2)
        self.assertEqual(mapped[0]['puzzle_id'],'a');self.assertIsNone(mapped[0]['reused_board_index'])
        self.assertEqual(mapped[6]['reused_board_index'],0)
        self.assertEqual(mapped[-1]['first_feature_row'],11*81)
        for bad in (records+[records[0]],records[:-1]):
            with self.assertRaises(ValueError):f.board_map(sources,fonts,bad,old,labels,2)
        labels[0,0]=9
        with self.assertRaises(ValueError):f.board_map(sources,fonts,records,old,labels,2)

    def test_no_extractor_call_for_reuse_and_resume_checks_hashes(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)/'block';rows=[row(reuse=0)]
            x=np.zeros((81,900),np.float32);x[:,8]=.123
            y=np.array([list(map(int,rows[0]['puzzle']))],np.uint8)
            extract=Mock(side_effect=AssertionError('reused crop/HOG must never run'))
            state=f.write_feature_block(folder,rows,'hash',x,y,extract)
            self.assertEqual(state['reused_boards'],1);extract.assert_not_called()
            self.assertEqual(f.write_feature_block(folder,rows,'hash',x,y,extract),state)
            with (folder/'hog.npy').open('ab') as stream:stream.write(b'corrupt')
            with self.assertRaises(ValueError):f.write_feature_block(folder,rows,'hash',x,y,extract)

    def test_mixed_reuse_and_new_preserve_values_labels(self):
        with TemporaryDirectory() as tmp:
            rows=[row(reuse=0),row(pid='q',index=1)]
            a=np.ones((81,900),np.float32);b=np.full_like(a,.25)
            y=np.array(list(map(int,rows[0]['puzzle'])),np.uint8)
            extract=Mock(return_value=(b,y))
            f.write_feature_block(Path(tmp),rows,'hash',a,y[None],extract)
            out=np.load(Path(tmp)/'hog.npy');self.assertTrue(np.array_equal(out[:81],a))
            self.assertTrue(np.array_equal(out[81:],b));self.assertEqual(extract.call_count,1)

    def test_partial_block_is_replaced_but_completed_identity_is_immutable(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp);(path/'hog.npy.partial').write_bytes(b'interrupted')
            r=row();x=np.ones((81,900),np.float32);y=np.array(list(map(int,r['puzzle'])),np.uint8)
            f.write_feature_block(path,[r],'a',None,None,lambda _: (x,y))
            with self.assertRaises(ValueError):f.write_feature_block(path,[r],'b',None,None,Mock())

    def test_new_labels_and_nan_rejected(self):
        r=row();x=np.ones((81,900),np.float32);y=np.zeros(81,np.uint8)
        with TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):f.write_feature_block(Path(tmp),[r],'h',None,None,lambda _: (x,y))
        x[0,0]=np.nan;y=np.array(list(map(int,r['puzzle'])),np.uint8)
        with TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):f.write_feature_block(Path(tmp),[r],'h',None,None,lambda _: (x,y))

    def test_block_source_cross_boundary_and_exact_real_builder(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);source=np.arange(20*900,dtype=np.float32).reshape(20,900)%7
            for i,block in enumerate((source[:10],source[10:])):
                p=root/'features'/f'{i:04d}';p.mkdir(parents=True);np.save(p/'hog.npy',block)
            reader=f.BlockSource(root/'features',source.shape,10)
            self.assertTrue(np.array_equal(reader[8:14],source[8:14]))
            y=np.arange(20,dtype=np.uint8)%10
            result=f.csr.build(reader,y,root/'csr',np.count_nonzero(source),block_rows=7)
            self.assertTrue(result['verification']['all_values_exact'])
            self.assertTrue(all(result['verification']['shares_memory'].values()))
            big=f.BlockSource(root/'features',(1000,900),10)
            with self.assertRaises(ValueError):big[:487]

    def test_preflight_safety_unchanged(self):
        sample={'available_bytes':8*f.G,'commit_ratio':.5}
        ok,cap=f.preflight(5*f.G,sample,100*2**20)
        self.assertTrue(ok);self.assertLessEqual(cap,7*f.G)
        for s in ({'available_bytes':f.G,'commit_ratio':.5},
                  {'available_bytes':8*f.G,'commit_ratio':.85},
                  {'available_bytes':8*f.G,'commit_ratio':None}):
            self.assertFalse(f.preflight(5*f.G,s,0)[0])
        self.assertFalse(f.preflight(7*f.G,sample,0)[0])
        self.assertEqual(f.TIMEOUTS,{'features':3600,'csr':600,'fit':900})

    def test_budget_native_separate_and_no_density_assumption(self):
        b=f.budget(100,500)
        self.assertEqual(b['CSR_bytes'],6404)
        self.assertEqual(b['native_node_bytes'],12000)
        self.assertEqual(b['extra_CSR_tree_bytes']-b['no_extra_CSR_tree_bytes'],6404)

    def test_fake_fit_same_parameters_weights_and_no_predict(self):
        x=sparse.csr_matrix(np.eye(20,3,dtype=np.float64));y=np.arange(20,dtype=np.uint8)%10
        fake=Mock();fake.n_iter_=14;fake.coef_=np.zeros((10,3));fake.intercept_=np.zeros(10)
        factory=Mock(return_value=fake)
        with patch('sklearn.utils.validation.validate_data',side_effect=lambda m,a,b,**k:(a,b)):
            _,result=f.fit_core(x,y,f.probe.PARAMS,factory,lambda *_:None)
        factory.assert_called_once_with(**f.probe.PARAMS);fake.fit.assert_called_once()
        fake.predict.assert_not_called();fake.decision_function.assert_not_called()
        self.assertTrue(result['converged']);self.assertEqual(result['class_weights'],[1.]*10)

    def test_fit_rejects_full_input_copy_before_fake_training(self):
        x=sparse.csr_matrix(np.eye(20,3,dtype=np.float64));y=np.arange(20,dtype=np.uint8)%10
        fake=Mock()
        with patch('sklearn.utils.validation.validate_data',side_effect=lambda m,a,b,**k:(a.copy(),b)):
            with self.assertRaises(ValueError):f.fit_core(x,y,f.probe.PARAMS,lambda **_:fake,lambda *_:None)
        fake.fit.assert_not_called()

    def test_completed_training_reuse_does_not_fit(self):
        with TemporaryDirectory() as tmp,patch.object(f,'OUT',Path(tmp)),patch.object(f,'verify_csr',return_value={'array_relative':'csr/v1'}):
            out=Path(tmp);(out/'model').mkdir();model=out/'model/svm-C1.0-fulltrain.joblib';model.write_bytes(b'fake')
            f.safety.atomic(out/'plan.json',{});f.safety.atomic(out/'csr-complete.json',{})
            state={'status':'TRAINING_COMPLETE_NOT_SELECTED','plan_sha256':f.safety.digest(out/'plan.json'),
              'csr_sha256':f.safety.digest(out/'csr-complete.json'),'model_sha256':f.safety.digest(model)}
            f.safety.atomic(out/'fit-complete.json',state)
            with patch.object(f,'fit_core',side_effect=AssertionError('must reuse')):
                self.assertEqual(f.fit_model({},Mock()),state)
            model.write_bytes(b'corrupt')
            with self.assertRaises(ValueError):f.fit_model({},Mock())

    def test_interrupted_fit_never_restarts(self):
        with TemporaryDirectory() as tmp,patch.object(f,'OUT',Path(tmp)),patch.object(f,'verify_csr',return_value={'array_relative':'csr/v1'}):
            p=Path(tmp)/'model';p.mkdir();(p/'started.json').write_text('{}')
            with self.assertRaises(ValueError):f.fit_model({},Mock())

    def test_dataset_path_escape_rejected(self):
        with self.assertRaises(ValueError):f.owned_dataset_path('../../../../outside')

    def test_equal_labels_do_not_mask_reordered_reused_features(self):
        with TemporaryDirectory() as tmp:
            rows=[row(reuse=0)];x=np.ones((81,900),np.float32)
            y=np.array([list(map(int,rows[0]['puzzle']))],np.uint8)
            f.write_feature_block(Path(tmp),rows,'h',x,y,Mock())
            altered=x.copy();altered[30,50]=.123
            with self.assertRaises(ValueError):f.verify_reused_values(Path(tmp),rows,altered,y)

    def test_annotation_provenance_row_order_and_approved_crop_without_extraction(self):
        r=row();r.update(image_path='x',annotation_path='a',image_sha256='h',annotation_sha256='h')
        a={'puzzle_id':'p','split':'train','variant_id':'v00_clean','puzzle':r['puzzle'],
          'renderer':{'font':{'font_id':'roboto'},'crop_policy':{'version':'inner-cell-crop-v2','inset_px':4}},
          'geometry':{'cells':[{'row':i//9+1,'column':i%9+1,'label':int(c),'is_blank':c=='0'} for i,c in enumerate(r['puzzle'])]}}
        with patch.object(f,'owned_dataset_path',return_value=Path('dummy')),patch.object(f.safety,'digest',return_value='h'),\
             patch.object(f.safety,'read',return_value=a),patch.object(f.crops,'annotation_crops',side_effect=AssertionError('no extraction')):
            self.assertIsNone(f.verify_source_pair(r))
            a['geometry']['cells'][2]['column']=9
            with self.assertRaises(ValueError):f.verify_source_pair(r)

    def test_worker_guard_and_versioned_attempt_before_any_work(self):
        with patch.dict('os.environ',{'SUDOKU_FULLTRAIN_WORKER':''}):
            with self.assertRaises(ValueError):f.worker('fit','v1','0000')
        with self.assertRaises(ValueError):f.supervise('fit','../escape')

    def test_supervisor_low_ram_never_launches_child(self):
        with TemporaryDirectory() as tmp,patch.object(f,'OUT',Path(tmp)),patch.object(f,'verify_plan',return_value={}),\
             patch.object(f,'projected',return_value=f.G),patch.object(f.safety,'system_sample',return_value={
                 'available_bytes':f.G,'commit_ratio':.5}),patch.object(f.subprocess,'Popen') as launch:
            f.safety.atomic(Path(tmp)/'plan.json',{})
            self.assertFalse(f.supervise('features','v1'));launch.assert_not_called()
            record=f.safety.read(Path(tmp)/'operations/features/v1/runs/0000/supervisor.json')
            self.assertEqual(record['status'],'NOT_STARTED_SAFETY_GATE')

    def test_supervisor_interrupt_stops_exact_owned_child_and_retains_record(self):
        sample={'available_bytes':8*f.G,'commit_ratio':.5}
        child=Mock();child.poll.return_value=None
        with TemporaryDirectory() as tmp,patch.object(f,'OUT',Path(tmp)),patch.object(f,'verify_plan',return_value={}),\
             patch.object(f,'projected',return_value=100),patch.object(f.safety,'system_sample',return_value=sample),\
             patch.object(f.safety,'process_sample',return_value=(100,100,False)),\
             patch.object(f.subprocess,'Popen',return_value=child),patch.object(f.time,'sleep',side_effect=KeyboardInterrupt),\
             patch.object(f.safety,'terminate_child') as terminate:
            f.safety.atomic(Path(tmp)/'plan.json',{})
            with self.assertRaises(KeyboardInterrupt):f.supervise('features','v1')
            terminate.assert_called_once_with(child)
            record=f.safety.read(Path(tmp)/'operations/features/v1/runs/0000/supervisor.json')
            self.assertIn('KeyboardInterrupt',record['error'])

    def test_mutated_prepared_plan_rejected_before_inputs_or_work(self):
        with TemporaryDirectory() as tmp,patch.object(f,'OUT',Path(tmp)):
            p=Path(tmp);f.safety.atomic(p/'plan.json',{'board_order_sha256':'h'})
            f.safety.atomic(p/'preparation.json',{'board_order_sha256':'h','plan_sha256':'wrong'})
            with self.assertRaisesRegex(ValueError,'plan hash'):f.verify_plan()


if __name__=='__main__':main()
