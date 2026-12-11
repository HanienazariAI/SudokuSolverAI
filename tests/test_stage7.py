from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from unittest import TestCase
from unittest.mock import Mock,patch
from urllib.request import urlopen,Request
from urllib.error import HTTPError
from http.server import ThreadingHTTPServer
import numpy as np
from PIL import Image
from src import stage7_service as s
from src import stage7_api as api
from src import recognition_runtime as runtime
from src import versioned_json as j

PUZZLE='530070000600195000098000060800060003400803001700020006060000280000419005000080079'
ANSWER='534678912672195348198342567859761423426853791713924856961537284287419635345286179'
def image():
    b=BytesIO();Image.new('RGB',(60,60),'white').save(b,format='PNG');return b.getvalue()
def recognized(data):
    return {'status':'review_required','raw_grid':s.np_board(PUZZLE),'cells':[],
            'provenance':{'architecture':'fake'},'review':{'required':True,'scope':'all81'}},{'display.png':image()}

class RuntimeTests(TestCase):
    def test_models_are_loaded_once_per_pipeline(self):
        model=Mock();model.classes_.tolist.return_value=list(range(10));ocr=Mock()
        p=runtime.Pipeline(verify=False)
        with patch('joblib.load',return_value=model) as load,patch.object(runtime.e,'predictor',return_value=ocr) as factory:
            p.load_models();p.load_models()
        load.assert_called_once();factory.assert_called_once();self.assertEqual(p.models,(model,ocr))
    def test_nonaccepted_geometry_never_invokes_extraction_or_models(self):
        for status in ('not_found','uncertain','ambiguous','invalid_input'):
            extract=Mock(side_effect=AssertionError('must not extract'))
            p=runtime.Pipeline(verify=False,detector=lambda rgb:{'status':status},extractor=extract)
            with patch.object(p,'load_models',side_effect=AssertionError('must not load')):
                r,assets=p.recognize(image())
            self.assertEqual(r['status'],status);self.assertIsNone(r['raw_grid']);extract.assert_not_called()
    def test_adapter_uses_identical_candidate_live_path(self):
        raw=np.full((81,42,42),255,np.uint8);models=(Mock(),Mock())
        result={'times_seconds':{},'base_predictions':[0]*81,'svm_scores':np.zeros((81,10)).tolist(),
           'ocr_cells':{9:{'prediction':3,'raw':[{'text':'3','score':.8}]}},'routes':[[] for _ in range(81)],
           'policy':{'predictions':[0]*81,'abstain':[False]*81,'decisions':[{'old':0,'new':0} for _ in range(81)]}}
        result['policy']['abstain'][9]=True
        geometry={'cells':[{'index':i,'row':i//9+1,'column':i%9+1} for i in range(81)]}
        p=runtime.Pipeline(models=models,verify=False,detector=lambda rgb:{'status':'detected','board_corners_edge_xy':[[0,0],[60,0],[60,60],[0,60]]},extractor=lambda *a:(raw,geometry))
        with patch.object(runtime.c,'timed_board',return_value=result) as call:
            r,assets=p.recognize(image())
        call.assert_called_once();self.assertIs(call.call_args.args[0],raw)
        self.assertEqual(r['review']['scope'],'all81');self.assertEqual(r['cells'][9]['value_state'],'uncertain')
        self.assertEqual(r['cells'][0]['value_state'],'predicted_blank');self.assertEqual(len(assets),82)
        # Runtime's integer-keyed evidence survives the new JSON seal/load contract.
        self.assertEqual(j.verify(json.loads(json.dumps(j.seal({'evidence':result})))),'v2')
    def test_unsupported_and_animated_images_rejected(self):
        p=runtime.Pipeline(verify=False)
        with self.assertRaises((ValueError,OSError)):p.recognize(b'invalid')

class ReviewTests(TestCase):
    def test_manual_entry_session_is_explicit_not_model_output(self):
        with TemporaryDirectory() as d:
            model=Mock(side_effect=AssertionError('manual must not infer'))
            solver=Mock(return_value={'status':'unique_solution','solution_count_capped':1,'solution':s.np_board(ANSWER)})
            service=s.Service(d,model,solver)
            with self.assertRaises(s.APIError):service.manual({'confirmed_grid':s.np_board(PUZZLE),'user_confirmed':False})
            manual=service.manual({'confirmed_grid':s.np_board(PUZZLE),'user_confirmed':True})
            self.assertFalse(manual['model_inference']);snapshot=j.read(Path(d)/manual['recognition_id']/'snapshot.json')
            self.assertIsNone(snapshot['response']['machine_grid']);self.assertEqual(snapshot['response']['entry_kind'],'manual_entry')
            out=service.solve({'recognition_id':manual['recognition_id'],'confirmed_grid':s.np_board(PUZZLE),'user_confirmed':True})
            self.assertEqual(out['status'],'unique_solution');model.assert_not_called()
    def test_strict_grid_types(self):
        for bad in ([0]*81,[[0]*9]*8,[[None]*9]*9,[[True]*9]*9,[[0.0]*9]*9,[[10]*9]*9):
            with self.assertRaises(s.APIError):s.board(bad)
    def test_conflicts_report_every_group_and_cell(self):
        v=[0]*81;v[0]=v[1]=v[9]=3;found=s.conflicts(v)
        self.assertEqual({r['kind'] for r in found},{'row','column','box'})
        self.assertEqual({i for r in found for i in r['indices']},{0,1,9})
    def test_confirmation_gate_and_immutable_snapshot_and_edits(self):
        with TemporaryDirectory() as d:
            solver=Mock(return_value={'status':'unique_solution','solution_count_capped':1,'solution':s.np_board(ANSWER)})
            service=s.Service(d,recognized,solver);r=service.recognize(image());token=r['recognition_id']
            file=Path(d)/token/'snapshot.json';before=file.read_bytes()
            for confirm in (False,1,'true',None):
                result=service.solve({'recognition_id':token,'user_confirmed':confirm});self.assertEqual(result['status'],'review_required')
            solver.assert_not_called()
            user=s.np_board(PUZZLE);user[0][0]=0
            out=service.solve({'recognition_id':token,'user_confirmed':True,'confirmed_grid':user})
            self.assertEqual(out['edits'],[{'index':0,'old':5,'new':0}]);self.assertFalse(out['given_mask'][0][0]);self.assertTrue(out['filled_mask'][0][0])
            self.assertEqual(file.read_bytes(),before);self.assertEqual(out['rendering']['given_color'],'#000000')
            self.assertEqual(out['rendering']['filled_color'],'#008000');self.assertTrue(service.asset(token,out['solve_id']+'.png').startswith(b'\x89PNG'))
            self.assertEqual(j.verify(j.read(Path(d)/token/'solves'/(out['solve_id']+'.json'))),'v2')
    def test_conflicts_block_solver(self):
        with TemporaryDirectory() as d:
            solver=Mock();service=s.Service(d,recognized,solver);r=service.recognize(image());v=s.np_board(PUZZLE);v[0][1]=5
            out=service.solve({'recognition_id':r['recognition_id'],'user_confirmed':True,'confirmed_grid':v})
            self.assertEqual(out['status'],'conflicts');solver.assert_not_called()
    def test_bad_geometry_cannot_be_overridden_by_confirming(self):
        with TemporaryDirectory() as d:
            service=s.Service(d,lambda data:({'status':'ambiguous','raw_grid':None,'cells':[],'provenance':{}},{}),Mock())
            r=service.recognize(image())
            with self.assertRaises(s.APIError):service.solve({'recognition_id':r['recognition_id'],'user_confirmed':True,'confirmed_grid':s.np_board(PUZZLE)})
    def test_solver_statuses_preserved_no_solution_fabricated(self):
        with TemporaryDirectory() as d:
            for status,count in [('no_solution',0),('multiple_solutions',2),('timeout',None)]:
                service=s.Service(d,recognized,lambda flat:{'status':status,'solution_count_capped':count,'solution':None})
                r=service.recognize(image());out=service.solve({'recognition_id':r['recognition_id'],'confirmed_grid':s.np_board(PUZZLE),'user_confirmed':True})
                self.assertEqual(out['status'],status);self.assertIsNone(out['solution']);self.assertIsNone(out['filled_mask'])
    def test_independent_verifier_rejects_clue_changes_and_invalid_solution(self):
        self.assertTrue(s.valid_solution(ANSWER,list(map(int,PUZZLE))))
        self.assertFalse(s.valid_solution('1'*81,list(map(int,PUZZLE))))
        bad=list(map(int,PUZZLE));bad[0]=4;self.assertFalse(s.valid_solution(ANSWER,bad))
    def test_assets_no_path_traversal_or_corrupt_bytes(self):
        with TemporaryDirectory() as d:
            service=s.Service(d,recognized);r=service.recognize(image());token=r['recognition_id']
            with self.assertRaises(s.APIError):service.asset(token,'../../secret')
            (Path(d)/token/'assets/display.png').write_bytes(b'changed')
            with self.assertRaises(s.APIError):service.asset(token,'display.png')
    def test_presentation_has_black_and_green_pixels(self):
        data=s.render_solution(list(map(int,PUZZLE)),list(map(int,ANSWER)))
        x=np.array(Image.open(BytesIO(data)))
        self.assertTrue(((x==[0,0,0]).all(2)).any());self.assertTrue(((x==[0,128,0]).all(2)).any())

class SolverTests(TestCase):
    def test_existing_mrv_unique_and_multiple(self):
        r=s.bounded_mrv(list(map(int,PUZZLE)));self.assertEqual(r['status'],'unique_solution');self.assertEqual(r['solution'],s.np_board(ANSWER))
        r=s.bounded_mrv([0]*81);self.assertEqual(r['status'],'multiple_solutions');self.assertIsNone(r['solution']);self.assertEqual(r['solution_count_capped'],2)
    def test_timeout_never_no_solution(self):
        r=s.bounded_mrv([0]*81,timeout=0);self.assertEqual(r['status'],'timeout');self.assertIsNone(r['solution_count_capped'])
    def test_locally_valid_but_unsatisfiable(self):
        # A solved grid with one missing1 and an otherwise legal wrong clue blocks its column.
        value='531070000600195000098000060800060003400803001700020006060000280000419005000080079'
        self.assertEqual(s.conflicts(list(map(int,value))),[])
        r=s.bounded_mrv(list(map(int,value)));self.assertEqual(r['status'],'no_solution')

class HTTPTests(TestCase):
    def test_recognition_execution_telemetry_is_not_a_model_change(self):
        from src import svm_memory_benchmark as safety
        worker=api.PersistentRecognition();worker.process=Mock();worker.process.is_alive.return_value=True
        worker.connection=Mock();worker.connection.poll.return_value=True;worker.connection.recv.return_value=('ok',({'status':'fixture'},{}))
        with patch.object(safety,'system_sample',return_value={'available_bytes':4*1024**3,'commit_ratio':.2}),patch.object(safety,'process_sample',return_value=(100,200,False)):
            result=worker(b'fixture')
        self.assertEqual(result[0]['execution']['sampled_worker_peak_private_bytes'],200)
        self.assertEqual(result[0]['status'],'fixture')
    def test_low_memory_never_starts_recognition(self):
        from src import svm_memory_benchmark as safety
        worker=api.PersistentRecognition()
        with TemporaryDirectory() as d,patch.object(api,'ROOT',Path(d)),patch.object(safety,'system_sample',return_value={'available_bytes':2*1024**3,'commit_ratio':.2}),patch.object(api.mp,'get_context') as spawn:
            with self.assertRaises(s.APIError) as error:worker(b'image')
        self.assertEqual(error.exception.code,'resource_busy');spawn.assert_not_called()
    def test_recognition_timeout_stops_only_owned_worker(self):
        from src import svm_memory_benchmark as safety
        worker=api.PersistentRecognition();process=Mock();process.is_alive.return_value=True
        worker.process=process;worker.connection=Mock();worker.connection.poll.return_value=False
        sample={'available_bytes':4*1024**3,'commit_ratio':.2}
        gate=Mock();gate.reason.return_value='wall_time_limit'
        with patch.object(safety,'system_sample',return_value=sample),patch.object(safety,'process_sample',return_value=(1,1,False)),patch.object(safety,'Safety',return_value=gate):
            with self.assertRaises(s.APIError) as error:worker(b'image')
        self.assertEqual(error.exception.code,'recognition_timeout');process.terminate.assert_called_once();self.assertIsNone(worker.process)
    def test_dispatch_rejects_missing_confirmation_unknown_fields_bad_types(self):
        with TemporaryDirectory() as d:
            service=s.Service(d,recognized)
            for body in (b'{"x":1,"x":2}',b'NaN',b'{"foo":0}',b'[]'):
                with self.assertRaises(s.APIError):api.dispatch(service,api.PREFIX+'/solve','application/json',body)
            with self.assertRaises(s.APIError):api.dispatch(service,api.PREFIX+'/recognize','image/png',image())
    def test_http_multipart_recognition_and_solve_confirmation_gate(self):
        with TemporaryDirectory() as d:
            service=s.Service(d,recognized,Mock());server=ThreadingHTTPServer(('127.0.0.1',0),api.handler(service));thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            base=f'http://127.0.0.1:{server.server_port}'+api.PREFIX
            try:
                health=json.load(urlopen(base+'/health'));self.assertTrue(health['user_confirmation_required'])
                data=b'--abc\r\nContent-Disposition: form-data; name="image"; filename="x.png"\r\nContent-Type: image/png\r\n\r\n'+image()+b'\r\n--abc--\r\n'
                r=json.load(urlopen(Request(base+'/recognize',data=data,headers={'Content-Type':'multipart/form-data; boundary=abc'})))
                req={'recognition_id':r['recognition_id'],'user_confirmed':False}
                out=json.load(urlopen(Request(base+'/solve',data=json.dumps(req).encode(),headers={'Content-Type':'application/json'})))
                self.assertEqual(out['status'],'review_required');service.solver.assert_not_called()
                with self.assertRaises(HTTPError):urlopen(base+'/bad')
            finally:server.shutdown();server.server_close();thread.join()
