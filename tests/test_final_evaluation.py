from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock,patch
from io import BytesIO
import json
import numpy as np
from PIL import Image
from src import final_evaluation as f,versioned_json as j
from src.final_evaluation_metrics import recognition_metrics,cluster_interval,recognition_intervals,solver_summary

ANSWER=list(map(int,'534678912672195348198342567859761423426853791713924856961537284287419635345286179'))
OTHER=[2 if x==1 else 1 if x==2 else x for x in ANSWER]
MATRIX=lambda p:[p[i:i+9] for i in range(0,81,9)]

class MetricsTests(TestCase):
    def test_detector_failure_never_disappears_from_denominator(self):
        r=recognition_metrics([0,5],[-1,-1],[True,True])
        self.assertEqual(r['cell_accuracy'],0);self.assertEqual(r['unavailable_cells'],2)
        self.assertEqual(r['confusion_matrix'][0][10],1);self.assertEqual(r['confusion_matrix'][5][10],1)
        self.assertEqual(r['digit_to_blank'],0);self.assertEqual(r['unflagged_errors'],0)
    def test_types_and_unflagged_error(self):
        r=recognition_metrics([0,1,2,3],[5,0,9,3],[False,True,False,False])
        self.assertEqual((r['blank_to_digit'],r['digit_to_blank'],r['digit_to_wrong_digit']),(1,1,1))
        self.assertEqual(r['unflagged_errors'],2)
    def test_cluster_bootstrap_is_deterministic_and_groups_variants(self):
        x=[1]*6+[0]*6;groups=['a']*6+['b']*6
        a=cluster_interval(x,groups,repeats=128);b=cluster_interval(x,groups,repeats=128)
        self.assertEqual(a,b);self.assertEqual(a['groups'],2);self.assertEqual(a['estimate'],.5)
        self.assertIsNone(cluster_interval([1]*6,['a']*6)['low'])
        self.assertTrue(cluster_interval([1,1],['a','b'])['degenerate_observed_values'])
    def test_confusion_bootstrap_uses_puzzle_groups(self):
        r=recognition_intervals([([0,1],[0,1]),([0,1],[-1,-1])],['a','b'],repeats=32)
        self.assertEqual(r['groups'],2);self.assertLessEqual(r['intervals']['cell_accuracy']['low'],.5)
    def test_solvable_wrong_board_does_not_equal_correct_solution(self):
        rows=[{'status':'unique_solution','reference_unique':True,'exact_reference_solution':False},
          {'status':'not_transcribed','reference_unique':True,'exact_reference_solution':False}]
        r=solver_summary(rows);self.assertEqual(r['solve_success_rate'],.5);self.assertEqual(r['exact_reference_solution_rate_all_inputs'],0)

class IsolationAndGeometryTests(TestCase):
    def test_correct_geometry_identity(self):
        from src.grid_detection import TARGET
        r=f.geometry_score({'detection':{'board_corners_edge_xy':TARGET.tolist()}},TARGET.tolist())
        self.assertEqual(r['corner_max_reference_canonical_px'],0);self.assertAlmostEqual(r['iou'],1)
    def test_raw_solver_diagnostic_does_not_claim_human_confirmation(self):
        auto={'response':{'status':'review_required','raw_grid':MATRIX(OTHER),'cells':[{'review_required':False} for _ in range(81)]},'phase_wall_seconds':.1}
        oracle={'response':{'policy':{'predictions':ANSWER,'abstain':[False]*81},'queries':0},'phase_wall_seconds':.1}
        def solve(values,key):return {'status':'unique_solution','solution':MATRIX(values),'elapsed_seconds':.01}
        with patch.object(f,'solve_offline',side_effect=solve):
            r=f.score_case({'group':'a','cohort':'fixture','key':'a'},auto,oracle,ANSWER,[[31,31],[481,31],[481,481],[31,481]])
        self.assertFalse(r['branches']['automatic']['exact_board']);self.assertFalse(r['branches']['automatic']['solver']['exact_reference_solution'])
        self.assertTrue(r['branches']['oracle']['solver']['exact_reference_solution'])
        self.assertIn('not user-confirmed',r['branches']['automatic']['scope'])
    def test_automatic_checkpoint_precedes_reference_read_and_resume_skips_calls(self):
        with TemporaryDirectory() as d:
            root=Path(d);(root/'image.bin').write_bytes(b'image-only');(root/'label.bin').write_bytes(b'labels')
            row={'key':'fixture','cohort':'fixture','image':'image.bin','annotation':'label.bin','image_sha256':f.sha(root/'image.bin'),'annotation_sha256':f.sha(root/'label.bin')}
            out=root/'out';j.write(out/'plan.json',{'fixture':True})
            worker=Mock();worker.call.side_effect=[{'response':{'status':'fixture'},'crops':np.zeros((81,42,42),np.uint8)}, {'response':{'status':'fixture'}}]
            def reference(_):
                self.assertEqual(worker.call.call_args_list[0].args,('automatic',b'image-only'))
                self.assertTrue((out/'cases/fixture/fixture/automatic.json').exists())
                return ANSWER,[],None
            with patch.object(f,'ROOT',root),patch.object(f,'OUT',out),patch.object(f,'read_reference',side_effect=reference),patch.object(f,'oracle_crops',return_value=np.zeros((81,42,42),np.uint8)),patch.object(f,'score_case',return_value={'fixture_score':True}):
                a=f.execute_one(row,worker);b=f.execute_one(row,worker);self.assertEqual(a,b);self.assertEqual(worker.call.call_count,2)
                # Byte corruption is detected even if the scored case already exists.
                (root/'image.bin').write_bytes(b'changed')
                with self.assertRaises(ValueError):f.execute_one(row,worker)
    def test_stage5b_test_guard_is_not_weakened(self):
        from src.recognition_crops import annotation_crops
        with self.assertRaisesRegex(ValueError,'excludes Test'):annotation_crops(np.zeros((512,512),np.uint8),{'split':'test'})
    def test_oracle_geometry_uses_pixels_not_cell_labels(self):
        b=BytesIO();Image.new('RGB',(512,512),'white').save(b,format='PNG');cells=[]
        for i in range(81):
            l=35+50*(i%9);t=35+50*(i//9)
            cells.append({'row':i//9+1,'column':i%9+1,'inner_crop_quad_final_px':[[l,t],[l+42,t],[l+42,t+42],[l,t+42]],'label':'never supplied to classifier'})
        crops=f.oracle_crops(b.getvalue(),{'cohort':'synthetic-test'},{'geometry':{'cells':cells}},[])
        self.assertEqual(crops.shape,(81,42,42));self.assertTrue((crops==255).all())
    def test_preflight_refusal_never_starts_worker(self):
        from src import svm_memory_benchmark as safety
        with patch.object(safety,'system_sample',return_value={'available_bytes':2*1024**3,'commit_ratio':.2}),patch.object(f.mp,'get_context') as start:
            with self.assertRaises(f.ResourceStop):f.EvaluationWorker().call('automatic',b'data')
            start.assert_not_called()
    def test_cli_cannot_start_test_inference_without_flag(self):
        with patch('sys.argv',['final_evaluation','run','--cohort','synthetic-test']),patch.object(f,'run') as run:
            with self.assertRaises(SystemExit) as ex:f.main()
            self.assertEqual(ex.exception.code,2);run.assert_not_called()
    def test_severity_bins_are_fixed_not_result_quantiles(self):
        tags=f.severity_tags({'parameters':{'rotation_degrees':-1.5,'jpeg_quality':79}})
        self.assertEqual(tags['abs_rotation_degrees'],'middle_numeric');self.assertEqual(tags['jpeg_quality'],'low_numeric')
    def test_two_case_report_includes_detection_failure_and_oracle_separation(self):
        with TemporaryDirectory() as d:
            root=Path(d);b=BytesIO();Image.new('RGB',(512,512),'white').save(b,format='PNG');(root/'image.png').write_bytes(b.getvalue());(root/'reference.bin').write_bytes(b'fixture')
            out=root/'out';rows=[]
            for key in ('success','failure'):
                rows.append({'key':key,'cohort':'fixture','group':key,'font':'fixture','variant':'fixture','image':'image.png','annotation':'reference.bin',
                  'image_sha256':f.sha(root/'image.png'),'annotation_sha256':f.sha(root/'reference.bin')})
            plan={'rows':rows};j.write(out/'plan.json',plan)
            q=[[31,31],[481,31],[481,481],[31,481]]
            success={'response':{'status':'review_required','raw_grid':MATRIX(ANSWER),'cells':[{'review_required':False} for _ in range(81)],'detection':{'status':'detected','board_corners_edge_xy':q}},'crops':np.full((81,42,42),255,np.uint8)}
            oracle={'response':{'policy':{'predictions':ANSWER,'abstain':[False]*81},'queries':0}}
            worker=Mock();worker.call.side_effect=[success,oracle,{'response':{'status':'not_found','detection':{'status':'not_found'}},'crops':None},oracle]
            def solver(values,key):return {'status':'not_transcribed','solution':None} if values is None else {'status':'unique_solution','solution':MATRIX(values),'elapsed_seconds':.01}
            with patch.object(f,'ROOT',root),patch.object(f,'OUT',out),patch.object(f,'checked',return_value=plan),patch.object(f,'read_reference',return_value=(ANSWER,q,None)),patch.object(f,'oracle_crops',return_value=np.full((81,42,42),254,np.uint8)),patch.object(f,'solve_offline',side_effect=solver):
                for row in rows:f.execute_one(row,worker)
                report=f.report('fixture')
                self.assertEqual(report['branches']['automatic']['exact_board_accuracy'],.5)
                self.assertEqual(report['branches']['automatic']['all_inputs']['cell_accuracy'],.5)
                self.assertEqual(report['branches']['automatic']['conditional_available']['cell_accuracy'],1.)
                self.assertEqual(report['branches']['oracle']['exact_board_accuracy'],1.)
                self.assertEqual(report['branches']['automatic']['solver']['solve_success_rate'],.5)
                self.assertEqual(report['raw_user_confirmation'],'NOT_PERFORMED; offline only')
                self.assertTrue(list((out/'fixture/qa').glob('contact-*.png')))
    def test_identical_oracle_pixels_reuse_automatic_without_another_model_call(self):
        with TemporaryDirectory() as d:
            root=Path(d);(root/'image.bin').write_bytes(b'image');(root/'reference.bin').write_bytes(b'reference')
            out=root/'out';j.write(out/'plan.json',{'fixture':True})
            row={'key':'same','cohort':'fixture','image':'image.bin','annotation':'reference.bin','image_sha256':f.sha(root/'image.bin'),'annotation_sha256':f.sha(root/'reference.bin')}
            x=np.zeros((81,42,42),np.uint8);worker=Mock();worker.call.return_value={'response':{'status':'review_required','raw_grid':MATRIX(ANSWER),'cells':[{'review_required':False} for _ in range(81)]},'crops':x}
            with patch.object(f,'ROOT',root),patch.object(f,'OUT',out),patch.object(f,'read_reference',return_value=(ANSWER,[],None)),patch.object(f,'oracle_crops',return_value=x),patch.object(f,'score_case',return_value={'fixture_score':True}):
                f.execute_one(row,worker);worker.call.assert_called_once()
                record=j.read(out/'cases/fixture/same/oracle.json')
                self.assertTrue(record['reused_automatic_inputs']);self.assertEqual(record['response']['policy']['predictions'],ANSWER)
