import unittest
import numpy as np
from src.diagnostic_preprocessing import transform
from src.preprocessing_experiment import verify_saved
from src import stage5d_evaluation as io


class PreprocessingTests(unittest.TestCase):
    def test_arm_A_cannot_be_executed(self):
        from src.preprocessing_experiment import run
        with self.assertRaisesRegex(ValueError,'never rerun A'):run('svm','A')

    def test_uniform_preserves_blank_without_noise(self):
        for value in (0,64,200,255):
            x=np.full((2,42,42),value,np.uint8)
            for arm in ('B','C'):
                z=transform(x,arm);self.assertTrue(np.all(z==255));self.assertTrue(np.all(x==value))

    def test_identity_not_shared(self):
        x=np.arange(1764,dtype=np.uint16).reshape(42,42).astype(np.uint8)
        z=transform(x,'A');self.assertTrue(np.array_equal(x,z));self.assertFalse(np.shares_memory(x,z))

    def test_faint_digit_and_shadow_formula(self):
        x=np.tile(np.linspace(80,180,42),(42,1)).astype(np.uint8)
        x[10:32,19:23]-=15
        lo,hi=np.quantile(x,[.05,.95],method='linear')
        for arm,expected in [('B',x.astype(float)+255-hi),('C',255+(x.astype(float)-hi)*255/max(hi-lo,64))]:
            expected=np.floor(np.clip(expected,0,255)+.5).astype(np.uint8)
            self.assertTrue(np.array_equal(transform(x,arm),expected))

    def test_noise_amplification_is_bounded_but_present(self):
        x=np.full((42,42),100,np.uint8);x[:,::2]=101
        z=transform(x,'C')
        self.assertLessEqual(int(z.max())-int(z.min()),4)
        self.assertGreater(int(z.max())-int(z.min()),1)

    def test_faint_stroke_not_claimed_exact_preserved(self):
        x=np.full((42,42),180,np.uint8);x[10:32,20:22]=170
        for arm in ('B','C'):
            z=transform(x,arm);self.assertLess(z[20,20],z[0,0])

    def test_monotonic_polarity_no_digit_mask_or_grid_removal(self):
        x=np.full((42,42),160,np.uint8);x[:,0]=0;x[15:25,20]=120
        for arm in ('B','C'):
            z=transform(x,arm)
            self.assertLessEqual(z[20,0],z[20,20]);self.assertLess(z[20,20],z[20,10])

    def test_batch_independent_and_invalid_inputs(self):
        rng=np.random.default_rng(7);x=rng.integers(0,256,(3,42,42),dtype=np.uint8)
        for arm in ('B','C'):
            self.assertTrue(np.array_equal(transform(x,arm),np.stack([transform(v,arm) for v in x])))
        with self.assertRaises(ValueError):transform(x.astype(float),'B')
        with self.assertRaises(ValueError):transform(x,'D')

    def test_resume_corruption_and_identity_rejected(self):
        identity={'arm':'B'};row={'case_id':'a','annotation_sha256':'b'};original={'labels':[0]*81}
        record={'identity':identity,**row,'labels':original['labels'],'predictions':[0]*81}
        record['payload_sha256']=io.payload_hash(record)
        verify_saved(record,identity,row,original)
        with self.assertRaises(ValueError):verify_saved(record,{'arm':'C'},row,original)
        record['predictions'][0]=1
        with self.assertRaises(ValueError):verify_saved(record,identity,row,original)

    def test_interruption_resume_reuses_first_case_and_completed_run_never_loads_model(self):
        import tempfile,json
        from pathlib import Path
        from unittest.mock import patch
        from contextlib import ExitStack,redirect_stdout
        from io import StringIO
        from src import preprocessing_experiment as exp
        rows=[{'case_id':str(i)*64,'annotation_sha256':'ann'+str(i),'domain':d,'parameters':{}}
              for i,d in [(1,'synthetic'),(2,'real')]]
        originals={r['case_id']:{'labels':[0]*81,'metadata':{'domain':r['domain']}} for r in rows}
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack,redirect_stdout(StringIO()):
            root=Path(tmp);out=root/'new';out.mkdir();base=root/'base';(base/'svm').mkdir(parents=True)
            (base/'svm'/'completion.json').write_text('{}')
            for row in rows:(base/'svm'/(row['case_id']+'.json')).write_text('{}')
            plan={'source_hashes':{},'baseline_completions':{'svm':exp.digest(base/'svm'/'completion.json')},'cases':[r['case_id'] for r in rows]}
            io.atomic(out/'plan.json',plan);io.atomic(out/'preparation.json',{'plan_sha256':exp.digest(out/'plan.json')})
            stack.enter_context(patch.object(exp,'OUT',out));stack.enter_context(patch.object(io,'OUT',base))
            stack.enter_context(patch.object(exp,'sources',return_value={}))
            stack.enter_context(patch.object(io,'inventory',return_value=rows))
            stack.enter_context(patch.object(exp,'verify_inputs'))
            stack.enter_context(patch.object(exp,'baseline_records',return_value=({},originals)))
            stack.enter_context(patch.object(io,'load_case',return_value=(np.full((81,42,42),180,np.uint8),np.zeros(81,dtype=np.uint8))))
            fake=([0]*81,{'kind':'unit-test-fake','values':[]})
            from unittest.mock import Mock
            first=Mock(side_effect=[fake,KeyboardInterrupt()])
            with patch.object(io,'make_predictor',return_value=first):
                with self.assertRaises(KeyboardInterrupt):exp.run('svm','B')
            saved=out/'svm-B'/(rows[0]['case_id']+'.json');checksum=exp.digest(saved)
            second=Mock(return_value=fake)
            with patch.object(io,'make_predictor',return_value=second):exp.run('svm','B')
            self.assertEqual(second.call_count,1);self.assertEqual(exp.digest(saved),checksum)
            with patch.object(io,'make_predictor',side_effect=AssertionError('must not load')):exp.run('svm','B')


if __name__=='__main__':unittest.main()
