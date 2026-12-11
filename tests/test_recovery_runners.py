"""Tiny injected fixtures only: never load real model weights or project images."""
import tempfile,unittest
import io,contextlib,sys,subprocess
from pathlib import Path
from unittest.mock import patch,MagicMock
import numpy as np
from src import recovery_experiments as r,versioned_json as j

class ResumeTests(unittest.TestCase):
    def test_svm_resume_no_second_model_call_and_input_change_stops(self):
        raw=np.full((81,42,42),200,np.uint8);fake=MagicMock();fake.classes_=np.arange(10)
        scores=np.zeros((81,10));scores[:,0]=1;fake.decision_function.return_value=scores
        with tempfile.TemporaryDirectory() as d,patch.object(r,'OUT',Path(d)),patch.object(r,'checked'),patch.object(r,'all_screen_rows',return_value=[{'key':'tiny','cohort':'real'}]),patch.object(r,'raw_case',return_value=raw),patch('joblib.load',return_value=fake) as load,patch('src.benchmark_recognition.hog_features',return_value=np.zeros((81,900))):
            j.write(Path(d)/'candidate.json',{'test':True})
            r.hybrid_svm();r.hybrid_svm();self.assertEqual(load.call_count,1);self.assertEqual(fake.decision_function.call_count,1)
            raw[0,0,0]=10
            with self.assertRaises(ValueError):r.hybrid_svm()
            self.assertEqual(fake.decision_function.call_count,1)

    def test_raw_ocr_cache_only_resume_and_wrong_budget(self):
        raw=np.full((81,42,42),200,np.uint8);scores=np.zeros((81,10));scores[:,1]=1
        base={'predictions':[1]*81,'scores':{'values':scores.tolist()}};features=[{'suspect_ink':False}]*81
        previous={'predictions':[1]*81,'abstain':[False]*81};cache={i:{'prediction':1,'reason':'accepted_single_digit','raw':[{'text':'1','score':.3}]} for i in range(81)}
        rows=[{'key':co,'cohort':co,'labels':[1]*81,'puzzle_id':co} for co in ('real','monitor')]
        with tempfile.TemporaryDirectory() as d,patch.object(r,'OUT',Path(d)),patch.object(r,'checked'),patch.object(r,'all_screen_rows',return_value=rows),patch.object(r,'raw_case',return_value=raw),patch.object(r,'cache_cells',return_value=cache),patch.object(r,'base_and_features',return_value=(base,features,previous)),patch.object(r.e,'predictor',side_effect=AssertionError('No new OCR allowed')):
            j.write(Path(d)/'candidate.json',{'test':True})
            for row in rows:j.write(Path(d)/'hybrid-svm'/(row['key']+'.json'),dict(base,identity={'raw_sha256':r.array_sha(raw),'candidate_sha256':r.sha(Path(d)/'candidate.json')}))
            r.hybrid_plan();plan=j.read(Path(d)/'hybrid-plan.json');self.assertEqual(plan['new_ocr_calls'],0)
            r.hybrid_ocr(0);r.hybrid_ocr(0)
            with self.assertRaises(ValueError):r.hybrid_ocr(1)

    def test_geometry_resume_no_second_detector_call(self):
        plan={'test':True};job={'key':'tiny-negative','negative':'blank','repeat':0}
        candidate={'status':'uncertain','selected':None,'arms':{},'fallback_used':True}
        with tempfile.TemporaryDirectory() as d,patch.object(r,'OUT',Path(d)),patch.object(r,'checked',return_value=plan),patch.object(r,'geometry_jobs',return_value=[job]),patch.object(r.grid,'detect_grid',return_value={'status':'not_found'}) as detect,patch.object(r.geom,'fallback',return_value=candidate):
            j.write(Path(d)/'candidate.json',{'test':True});r.geometry_run();r.geometry_run();self.assertEqual(detect.call_count,1)
            (Path(d)/'geometry-screen/tiny-negative/detection.json').write_text('{}')
            with self.assertRaises(ValueError):r.geometry_run()
            self.assertEqual(detect.call_count,1)

    def test_memory_preflight_never_starts_worker(self):
        sample={'available_bytes':2*1024**3,'commit_ratio':.2}
        with tempfile.TemporaryDirectory() as d,patch.object(r,'OUT',Path(d)),patch.object(r,'checked'),patch('src.svm_memory_benchmark.system_sample',return_value=sample),patch.object(r.subprocess,'Popen',side_effect=AssertionError('Must not start')):
            self.assertEqual(r.supervised('hybrid-svm'),2);self.assertFalse((Path(d)/'active-run.lock').exists())
            record=j.read(next((Path(d)/'sessions').glob('*/summary.json')));self.assertEqual(record['reason'],'NOT_STARTED_SAFETY_GATE')

class SupervisorReportingTests(unittest.TestCase):
    def run_stopped(self,sample,action='geometry-screen',checked_error=None,popen_error=None):
        with tempfile.TemporaryDirectory() as d,patch.object(r,'OUT',Path(d)),patch.object(r,'checked',side_effect=checked_error),patch('src.svm_memory_benchmark.system_sample',return_value=sample),patch.object(r.subprocess,'Popen',side_effect=popen_error or AssertionError('No worker expected')):
            output=io.StringIO()
            with contextlib.redirect_stdout(output):code=r.supervised(action)
            path=next((Path(d)/'sessions').glob('*/summary.json'));record=j.read(path)
            return code,output.getvalue(),record,(path.parent/'runner.log').read_text(encoding='utf-8'),(Path(d)/'active-run.lock').exists()
    def test_exact_observed_low_memory_both_actions_report(self):
        for action in ('geometry-screen','hybrid-svm'):
            for free in (1586376704,1878163456):
                code,text,rec,log,locked=self.run_stopped({'available_bytes':free,'commit_ratio':.663},action)
                self.assertEqual(code,2);self.assertIn('NOT_STARTED_SAFETY_GATE',text);self.assertIn('required=3.000',text)
                self.assertIn('available_below_3GiB_preflight',log);self.assertFalse(rec['worker_started']);self.assertFalse(locked)
                self.assertEqual(rec['initial']['available_bytes'],free)
    def test_commit_gate_not_misreported_as_low_ram(self):
        code,text,rec,log,_=self.run_stopped({'available_bytes':4*1024**3,'commit_ratio':.85})
        self.assertEqual(code,2);self.assertEqual(rec['preflight_violations'],['commit_at_or_above_85_percent']);self.assertIn('commit=85.00%',log)
    def test_pin_failure_still_writes_report(self):
        code,text,rec,log,locked=self.run_stopped({},checked_error=ValueError('fixture hash mismatch'))
        self.assertEqual(code,2);self.assertIn('fixture hash mismatch',text);self.assertEqual(rec['exception']['type'],'ValueError');self.assertIn('Traceback',log);self.assertFalse(locked)
    def test_spawn_failure_reported_and_lock_released(self):
        code,text,rec,log,locked=self.run_stopped({'available_bytes':4*1024**3,'commit_ratio':.2},popen_error=OSError('fixture spawn failure'))
        self.assertEqual(code,2);self.assertIn('fixture spawn failure',text);self.assertFalse(rec['worker_started']);self.assertFalse(locked)
    def test_preflight_only_never_starts_detector_or_worker(self):
        with tempfile.TemporaryDirectory() as d,patch.object(r,'OUT',Path(d)),patch.object(r,'checked'),patch('src.svm_memory_benchmark.system_sample',return_value={'available_bytes':4*1024**3,'commit_ratio':.2}),patch.object(r.subprocess,'Popen',side_effect=AssertionError('No child allowed')),patch.object(r.grid,'detect_grid',side_effect=AssertionError('No Detector allowed')):
            with contextlib.redirect_stdout(io.StringIO()) as text:code=r.supervised('hybrid-svm',preflight_only=True)
            rec=j.read(next((Path(d)/'sessions').glob('*/summary.json')))
            self.assertEqual(code,0);self.assertEqual(rec['status'],'READY_NO_WORKER_STARTED');self.assertFalse(rec['worker_started']);self.assertIn('[READY]',text.getvalue())
    def test_existing_foreign_lock_not_removed(self):
        with tempfile.TemporaryDirectory() as d,patch.object(r,'OUT',Path(d)),patch.object(r,'checked'):
            lock=Path(d)/'active-run.lock';lock.write_text('other-owner')
            with contextlib.redirect_stdout(io.StringIO()):code=r.supervised('geometry-screen')
            self.assertEqual(code,2);self.assertEqual(lock.read_text(),'other-owner')
            rec=j.read(next((Path(d)/'sessions').glob('*/summary.json')));self.assertEqual(rec['exception']['type'],'FileExistsError')
    def test_system_sampling_exception_cleans_owned_lock(self):
        with tempfile.TemporaryDirectory() as d,patch.object(r,'OUT',Path(d)),patch.object(r,'checked'),patch('src.svm_memory_benchmark.system_sample',side_effect=RuntimeError('fixture sampling failure')):
            with contextlib.redirect_stdout(io.StringIO()):code=r.supervised('geometry-screen')
            self.assertEqual(code,2);self.assertFalse((Path(d)/'active-run.lock').exists());rec=j.read(next((Path(d)/'sessions').glob('*/summary.json')));self.assertIn('sampling failure',rec['reason'])
    def tiny_child(self,child_code,action='geometry-screen',during_sample=None):
        real_popen=subprocess.Popen
        def launch(_cmd,**kwargs):return real_popen([sys.executable,'-u','-c',child_code],**kwargs)
        with tempfile.TemporaryDirectory() as d,patch.object(r,'OUT',Path(d)),patch.object(r,'checked'),patch('src.svm_memory_benchmark.system_sample',return_value={'available_bytes':4*1024**3,'commit_ratio':.2}),patch('src.svm_memory_benchmark.process_sample',return_value=during_sample or (1024,1024,False)),patch.object(r.subprocess,'Popen',side_effect=launch):
            with contextlib.redirect_stdout(io.StringIO()) as text:code=r.supervised(action)
            path=next((Path(d)/'sessions').glob('*/summary.json'));rec=j.read(path);log=(path.parent/'runner.log').read_text(encoding='utf-8')
            return code,text.getvalue(),rec,log
    def test_nonzero_child_exit_and_stderr_are_mirrored(self):
        code,text,rec,log=self.tiny_child('import sys;print("fixture stdout");print("fixture stderr",file=sys.stderr);sys.exit(7)')
        self.assertEqual(code,2);self.assertEqual(rec['return_code'],7);self.assertEqual(rec['reason'],'worker_nonzero_exit:7')
        for phrase in ('fixture stdout','fixture stderr','[STOPPED]'):self.assertIn(phrase,text);self.assertIn(phrase,log)
    def test_successful_child_reports_pass(self):
        code,text,rec,log=self.tiny_child('print("fixture complete")','hybrid-svm')
        self.assertEqual(code,0);self.assertEqual(rec['status'],'PASS');self.assertIn('fixture complete',log)
    def test_live_cap_still_stops_child(self):
        code,text,rec,log=self.tiny_child('import time;time.sleep(3)',during_sample=(2*1024**3,2*1024**3,False))
        self.assertEqual(code,2);self.assertEqual(rec['reason'],'process_tree_memory_cap');self.assertIn('process_tree_memory_cap',text)
    def test_timeout_reason_is_reported_without_waiting(self):
        with patch('src.svm_memory_benchmark.Safety.reason',return_value='wall_time_limit'):
            code,text,rec,log=self.tiny_child('import time;time.sleep(3)')
        self.assertEqual(code,2);self.assertEqual(rec['reason'],'wall_time_limit');self.assertIn('wall_time_limit',log)
    def test_report_write_failure_cannot_return_success(self):
        with tempfile.TemporaryDirectory() as d,patch.object(r,'OUT',Path(d)),patch.object(r,'checked'),patch('src.svm_memory_benchmark.system_sample',return_value={'available_bytes':4*1024**3,'commit_ratio':.2}),patch.object(r.j,'write',side_effect=PermissionError('fixture disk denied')):
            with contextlib.redirect_stdout(io.StringIO()) as text:code=r.supervised('geometry-screen',preflight_only=True)
            self.assertEqual(code,2);self.assertIn('REPORT_WRITE_FAILED',text.getvalue());self.assertFalse((Path(d)/'active-run.lock').exists())
    def test_cli_both_argument_orders_dispatch_same_supervisor(self):
        for action in ('geometry-screen','hybrid-svm'):
            for args in ([action,'--authorized-local-run'],['--authorized-local-run',action]):
                with patch.object(sys,'argv',['recovery_experiments']+args),patch.object(r,'supervised',return_value=2) as supervise:
                    self.assertEqual(r.main(),2);supervise.assert_called_once_with(action,None,False)

if __name__=='__main__':unittest.main()
