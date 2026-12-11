"""Lightweight fake-score tests only; no trained estimator is loaded."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,main
from unittest.mock import Mock,patch
import hashlib
import numpy as np
from src import stage6_2_ocr as s


def fake_scores(pred=0):
    values=np.zeros((81,10));values[:,pred]=1
    return [pred]*81,{'kind':'uncalibrated_class_margin','classes':list(range(10)),'values':values.tolist()}


class GeometryOCRTests(TestCase):
    def fixture(self,root):
        rows=[]
        for i in range(2):
            slot='R0'+str(i+1)+'_diffuse';path=root/(slot+'.npy')
            x=np.full((81,42,42),150+i,np.uint8);np.save(path,x)
            pred,scores=fake_scores()
            manual={'labels':[0]*81,'predictions':pred,'scores':scores}
            manual['payload_sha256']=s.io.payload_hash(manual)
            mp=root/(slot+'-manual.json');s.io.atomic(mp,manual)
            info={'path':mp.name,'sha256':s.digest(mp)}
            rows.append({'slot':slot,'case_id':str(i)*64,'puzzle_id':'p'+str(i),'condition':'diffuse',
                'labels':[0]*81,'automatic_path':path.name,'automatic_file_sha256':s.digest(path),
                'automatic_bytes_sha256':s.byte_hash(x),'manual':{'A':info,'B':info},
                'transformed_sha256':{a:s.byte_hash(s.transform(x,a)) for a in ('A','B')}})
        return {'rows':rows,'model_sha256':'fixed-model','versions':{},'threads':2}

    def test_score_contract_rejects_bad_class_order_nan_and_argmax(self):
        pred,score=fake_scores();s.check_scores(pred,score)
        score['classes']=list(reversed(range(10)))
        with self.assertRaises(ValueError):s.check_scores(pred,score)
        pred,score=fake_scores();score['values'][0][0]=float('nan')
        with self.assertRaises(ValueError):s.check_scores(pred,score)
        pred,score=fake_scores()
        with self.assertRaises(ValueError):s.check_scores([1]*81,score)

    def test_prediction_float_labels_are_rejected(self):
        _,score=fake_scores()
        with self.assertRaises(ValueError):s.check_scores([0.0]*81,score)

    def test_A_and_B_input_geometry_identical_and_source_unmodified(self):
        with TemporaryDirectory() as tmp,patch.object(s,'ROOT',Path(tmp)):
            plan=self.fixture(Path(tmp));row=plan['rows'][0];before=s.digest(Path(tmp)/row['automatic_path'])
            a=s.automatic_inputs(row,'A');b=s.automatic_inputs(row,'B')
            self.assertEqual(a.shape,b.shape);self.assertTrue(np.all(a==150));self.assertTrue(np.all(b==255))
            self.assertEqual(before,s.digest(Path(tmp)/row['automatic_path']))

    def test_changed_crop_file_fails_closed(self):
        with TemporaryDirectory() as tmp,patch.object(s,'ROOT',Path(tmp)):
            row=self.fixture(Path(tmp))['rows'][0]
            np.save(Path(tmp)/row['automatic_path'],np.zeros((81,42,42),np.uint8))
            with self.assertRaises(ValueError):s.automatic_inputs(row,'A')

    def test_changed_transform_pin_fails_closed(self):
        with TemporaryDirectory() as tmp,patch.object(s,'ROOT',Path(tmp)):
            row=self.fixture(Path(tmp))['rows'][0];row['transformed_sha256']['B']='bad'
            with self.assertRaises(ValueError):s.automatic_inputs(row,'B')

    def test_manual_labels_not_recomputed_and_tampering_rejected(self):
        with TemporaryDirectory() as tmp,patch.object(s,'ROOT',Path(tmp)):
            row=self.fixture(Path(tmp))['rows'][0]
            with self.assertRaises(ValueError):s.manual_record(row['manual']['A'],[1]*81)

    def test_resume_only_pending_and_complete_run_never_loads_model(self):
        with TemporaryDirectory() as tmp,patch.object(s,'ROOT',Path(tmp)),patch.object(s,'OUT',Path(tmp)/'output'):
            plan=self.fixture(Path(tmp));first=Mock(side_effect=[fake_scores(),KeyboardInterrupt()])
            with self.assertRaises(KeyboardInterrupt):s.execute_arm(plan,'plan','A',lambda:first)
            self.assertEqual(first.call_count,2)
            second=Mock(return_value=fake_scores());s.execute_arm(plan,'plan','A',lambda:second)
            self.assertEqual(second.call_count,1)
            files={p.name:s.digest(p) for p in (s.OUT/'svm-A').glob('*.json')}
            no_load=Mock(side_effect=AssertionError('completed run loaded model'))
            s.execute_arm(plan,'plan','A',no_load);no_load.assert_not_called()
            self.assertEqual(files,{p.name:s.digest(p) for p in (s.OUT/'svm-A').glob('*.json')})

    def test_corrupt_finished_case_rejected_before_model_load(self):
        with TemporaryDirectory() as tmp,patch.object(s,'ROOT',Path(tmp)),patch.object(s,'OUT',Path(tmp)/'output'):
            plan=self.fixture(Path(tmp));s.execute_arm(plan,'plan','B',lambda:Mock(return_value=fake_scores()))
            path=s.OUT/'svm-B'/f"{plan['rows'][0]['slot']}.json"
            r=s.io.read(path);r['predictions'][0]=1;s.io.atomic(path,r)
            no_load=Mock(side_effect=AssertionError('must reject before load'))
            with self.assertRaises(ValueError):s.execute_arm(plan,'plan','B',no_load)
            no_load.assert_not_called()

    def test_changed_model_plan_identity_rejected(self):
        with TemporaryDirectory() as tmp,patch.object(s,'ROOT',Path(tmp)),patch.object(s,'OUT',Path(tmp)/'output'):
            plan=self.fixture(Path(tmp));s.execute_arm(plan,'plan','A',lambda:Mock(return_value=fake_scores()))
            with self.assertRaises(ValueError):s.execute_arm(plan,'other-plan','A',Mock())

    def test_C_not_authorized(self):
        with self.assertRaises(ValueError):s.execute_arm({},'plan','C',Mock())

    def test_cli_inference_requires_explicit_flag(self):
        with patch('sys.argv',['stage6_2_ocr','run','--arm','A']),patch.object(s,'run') as runner:
            with self.assertRaises(SystemExit):s.main()
            runner.assert_not_called()

    def test_metrics_keep_invalid_predictions_as_errors(self):
        y=np.zeros(81,int);p=y.copy();p[0]=-1
        m=s.io.metric(y,p)
        self.assertEqual(m['invalid_predictions'],1);self.assertEqual(m['board_exact'],0)


if __name__=='__main__':main()
