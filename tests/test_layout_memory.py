from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock,patch
import numpy as np
from PIL import Image
from src.board_preview import add_board_preview
from src import stage7_api as api
from src.stage7_service import APIError

class PreviewTests(TestCase):
    def test_preview_uses_only_recorded_source_board_pixels(self):
        rgb=np.full((512,512,3),[200,30,10],np.uint8);rgb[31:481,31:481]=[40,50,60]
        b=BytesIO();Image.fromarray(rgb).save(b,format='PNG');original=b.getvalue()
        result={'status':'review_required','extraction':{'forward_edge_matrix':np.eye(3).tolist()}}
        assets={'display.png':original};add_board_preview(result,assets)
        preview=np.array(Image.open(BytesIO(assets['detected.png'])))
        self.assertEqual(preview.shape,(450,450,3));self.assertTrue((preview==[40,50,60]).all())
        self.assertEqual(original,assets['display.png']);self.assertEqual(result['board_preview']['source'],'original_display_pixels')
    def test_no_geometry_no_fabricated_preview(self):
        result={'status':'uncertain'};assets={};add_board_preview(result,assets);self.assertEqual(assets,{})

class LifecycleTests(TestCase):
    def resident(self):
        w=api.PersistentRecognition();w.process=Mock();w.process.is_alive.return_value=True;w.process.pid=123
        w.connection=Mock();w.connection.poll.return_value=True
        w.connection.recv.side_effect=lambda:('ok',({'status':'fixture'},{}))
        return w
    def test_three_sequential_requests_reuse_worker_and_no_new_process(self):
        from src import svm_memory_benchmark as safety
        w=self.resident();original=w.process
        with TemporaryDirectory() as d,patch.object(api,'ROOT',Path(d)),patch.object(safety,'system_sample',return_value={'available_bytes':4*1024**3,'commit_ratio':.2}),patch.object(safety,'process_sample',return_value=(100,200,False)),patch.object(api.mp,'get_context') as spawn:
            for i in range(3):self.assertEqual(w(bytes([i]))[0]['execution']['worker_pid'],123)
        spawn.assert_not_called();self.assertIs(w.process,original);self.assertEqual(w.connection.send_bytes.call_count,3)
    def test_busy_rejects_without_starting_or_replacing_worker(self):
        w=self.resident();w._inflight.acquire()
        try:
            with self.assertRaises(APIError) as error:w(b'x')
            self.assertEqual(error.exception.code,'busy');w.connection.send_bytes.assert_not_called()
        finally:w._inflight.release()
    def test_rejected_warm_request_preserves_worker_and_can_retry(self):
        from src import svm_memory_benchmark as safety
        w=self.resident();original=w.process
        with TemporaryDirectory() as d,patch.object(api,'ROOT',Path(d)),patch.object(safety,'system_sample') as sample,patch.object(safety,'process_sample',return_value=(100,200,False)):
            sample.return_value={'available_bytes':2*1024**3,'commit_ratio':.2}
            with self.assertRaises(APIError):w(b'low')
            self.assertIs(w.process,original);self.assertFalse(w._inflight.locked())
            sample.return_value={'available_bytes':4*1024**3,'commit_ratio':.2};self.assertEqual(w(b'retry')[0]['status'],'fixture')
