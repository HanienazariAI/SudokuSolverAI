from tempfile import TemporaryDirectory
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock
import json
from src import versioned_json as j

class HashTests(TestCase):
    def test_nested_integer_keys_round_trip_and_hash(self):
        with TemporaryDirectory() as d:
            p=Path(d)/'r.json';value={'ocr_cells':{9:{'x':1},14:{'x':2},2:{'x':3}}}
            record=j.write(p,value);self.assertEqual(record,j.read(p));self.assertEqual(j.verify(record),'v2')
            self.assertEqual(set(record['ocr_cells']),{'2','9','14'})
            before=p.read_bytes();self.assertEqual(j.write(p,value),record);self.assertEqual(before,p.read_bytes())
    def test_resume_avoids_recompute(self):
        with TemporaryDirectory() as d:
            p=Path(d)/'r.json';call=Mock(return_value={'output':{9:2,10:3}})
            for _ in range(2):
                result=j.read(p) if p.exists() else j.write(p,call())
            call.assert_called_once();self.assertEqual(result['output'],{'9':2,'10':3})
    def test_legacy_timing_hash_without_mutating(self):
        b={'candidate_sha256':'a','repeat':0,'key':'case','times_seconds':{},'svm_scores':[],
           'ocr_cells':{9:{'text':'3'},14:{'text':'5'}},'policy':{},'routes':[],'raw_sha256':'b'}
        r=dict(b,payload_sha256=j.digest(b));loaded=json.loads(json.dumps(r))
        before=json.dumps(loaded);self.assertEqual(j.verify(loaded),'legacy-timing-integer-keys-v1');self.assertEqual(before,json.dumps(loaded))
        loaded['ocr_cells']['14']['text']='8'
        with self.assertRaises(ValueError):j.verify(loaded)
    def test_legacy_normal(self):
        self.assertEqual(j.verify(dict(x=1,payload_sha256=j.digest({'x':1}))),'legacy-v1')
    def test_bad_types_collisions_and_unknown_version(self):
        for value in ({'x':float('nan')},{'x':{1:2,'1':3}},{'x':{True:1}}):
            with self.assertRaises(ValueError):j.seal(value)
        with self.assertRaises(ValueError):j.verify({'hash_format':'v3','payload_sha256':'x'})
    def test_corruption_refuses_resume_overwrite(self):
        with TemporaryDirectory() as d:
            p=Path(d)/'r.json';j.write(p,{'x':1});before=p.read_bytes()
            with self.assertRaises(ValueError):j.write(p,{'x':2})
            self.assertEqual(before,p.read_bytes());p.write_text('{"x":1,"x":2}')
            with self.assertRaises(ValueError):j.read(p)
    def test_verified_payload_can_be_resealed_without_reserved_fields(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'source.json'
            record = j.write(path, {'result': {'status': 'verified'}})
            verified = j.read(path)
            with self.assertRaisesRegex(ValueError, 'Reserved envelope'):
                j.seal(verified)
            payload = {key: value for key, value in verified.items()
                       if key not in ('hash_format', 'payload_sha256')}
            new_path = Path(folder) / 'replay.json'
            self.assertEqual(j.write(new_path, payload), record)
            self.assertEqual(j.read(new_path), record)
