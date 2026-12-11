from pathlib import Path
import os,unittest
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from src import group_gridfix_runtime as new,group_recognition_runtime as parent,final_recognition_selection as selection
from src import stage7_final_api as api, svm_memory_benchmark as safety

ROOT=Path(__file__).resolve().parents[1]

class FinalGridfixProductTests(unittest.TestCase):
    def test_exact_bounded_source_changes(self):
        old=(ROOT/'src/grid_detection.py').read_text();current=(ROOT/'src/grid_detection_v2.py').read_text()
        expected=old.replace("VERSION = 'opencv-grid-baseline-v1'","VERSION = 'opencv-grid-valid-dedup-v2'")
        expected=expected.replace('candidates = [];checked = [];overflow = False','candidates = [];checked = [];accepted = [];overflow = False')
        expected=expected.replace('if any(iou(q,old) > .85 for old in checked):','if any(iou(q,old) > .85 for old in accepted):')
        expected=expected.replace("if evidence['valid']:\n                edges", "if evidence['valid']:\n                accepted.append(q)\n                edges")
        self.assertEqual(current,expected)
        oldapi=(ROOT/'src/stage7_api.py').read_text();newapi=(ROOT/'src/stage7_final_api.py').read_text()
        # The product API also accepts the release branch. Compare everything outside its startup guard.
        guard_start = '    import subprocess\n'
        guard_end = "    for key in ('OMP_NUM_THREADS'"
        def without_branch_guard(api):
            return api[:api.index(guard_start)] + api[api.index(guard_end):]

        expected_api = oldapi.replace('src.recognition_selection', 'src.final_recognition_selection')
        # The HTTP contract starts after the product-only recognition supervisor.
        start = '\ndef request_id('
        cleanup_start = '                path = urlsplit(self.path).path\n'
        cleanup_end = '                self._json(200, result)\n'
        original_dispatch = next(line for line in expected_api.splitlines(keepends=True)
                                 if 'result=dispatch(service,' in line)
        contract = newapi[newapi.index(start):]
        contract = (contract[:contract.index(cleanup_start)] + original_dispatch
                    + contract[contract.index(cleanup_end) + len(cleanup_end):])
        self.assertEqual(without_branch_guard(contract),
                         without_branch_guard(expected_api[expected_api.index(start):]))
        self.assertIn("('main', 'experiment/ocr-improvement')", newapi)

    def test_recognition_preflight_rejects_low_memory_and_kernel_pressure(self):
        worker = api.PersistentRecognition()
        cases = [
            ('normal', api.MACOS_RECOGNITION_MINIMUM - 1),
            ('warning', 4 * api.GiB),
            ('critical', 4 * api.GiB),
            (None, 2 * api.GiB),
        ]
        with TemporaryDirectory() as temporary, patch.object(api, 'ROOT', Path(temporary)):
            for pressure, available in cases:
                with (
                    self.subTest(pressure=pressure, available=available),
                    patch.object(api, 'macos_memory_pressure', return_value=pressure),
                    patch.object(safety, 'system_sample', return_value={
                        'available_bytes': available, 'commit_ratio': None,
                    }),
                    patch.object(api.mp, 'get_context') as start,
                ):
                    with self.assertRaises(api.APIError) as error:
                        worker(b'image')
                    self.assertEqual(error.exception.code, 'resource_busy')
                    start.assert_not_called()
                    self.assertFalse(worker._inflight.locked())

    def test_macos_reuses_warm_worker_and_accounts_for_its_resident_memory(self):
        worker = api.PersistentRecognition()
        worker.process = process = Mock()
        process.is_alive.return_value = True
        worker.connection = Mock()
        worker.connection.poll.return_value = True
        worker.connection.recv.return_value = ('ok', ({'status': 'fixture'}, {}))
        available = api.MACOS_RECOGNITION_MINIMUM
        resident = 400 * api.MiB
        with (
            patch.object(api, 'macos_memory_pressure', return_value='normal'),
            patch.object(safety, 'system_sample', return_value={
                'available_bytes': available, 'commit_ratio': None,
            }),
            patch.object(safety, 'process_sample', return_value=(resident, resident, False)),
            patch.object(api.mp, 'get_context') as start,
        ):
            result, _ = worker(b'image')
        self.assertEqual(result['execution']['worker_cap_bytes'],
                         resident + available - api.MACOS_RECOGNITION_RESERVE)
        self.assertIs(worker.process, process)
        start.assert_not_called()

    def test_macos_critical_pressure_stops_only_owned_worker_and_releases_lock(self):
        worker = api.PersistentRecognition()
        worker.process = process = Mock()
        process.is_alive.side_effect = [True, True, True, False]
        worker.connection = Mock()
        worker.connection.poll.return_value = False
        with (
            patch.object(api, 'macos_memory_pressure', side_effect=['normal', 'critical']),
            patch.object(safety, 'system_sample', return_value={
                'available_bytes': 2 * api.GiB, 'commit_ratio': None,
            }),
            patch.object(safety, 'process_sample', return_value=(100, 100, False)),
        ):
            with self.assertRaises(api.APIError) as error:
                worker(b'image')
        self.assertEqual((error.exception.code, error.exception.status), ('resource_limit', 503))
        process.terminate.assert_called_once()
        self.assertIsNone(worker.process)
        self.assertFalse(worker._inflight.locked())

    def test_old_and_new_freezes_verify_and_models_fusion_unchanged(self):
        result=new.verify_freeze();before=parent.verify_freeze()
        self.assertEqual(result['models'],before['models']);self.assertEqual(result['versions'],before['versions'])
        self.assertEqual({k:v for k,v in new.POLICY.items() if k not in ('architecture','detector_version')},
                         {k:v for k,v in parent.POLICY.items() if k not in ('architecture','detector_version')})
        self.assertIs(new.Pipeline.recognize,parent.Pipeline.recognize)
        self.assertIs(new.Pipeline.load_models,parent.Pipeline.load_models)

    def test_final_selector_and_reversible_previous_versions(self):
        from src import recognition_runtime as baseline
        for choice,module in [('group',new),('group-v1',parent),('baseline',baseline)]:
            with patch.dict(os.environ,{'SUDOKU_RECOGNITION_ARCHITECTURE':choice}):self.assertIs(selection.runtime_module(),module)
        with patch.dict(os.environ,{'SUDOKU_RECOGNITION_ARCHITECTURE':'unknown'}):
            with self.assertRaises(ValueError):selection.runtime_module()
        pipeline=new.Pipeline(verify=False)
        self.assertIs(pipeline.detector,new.grid.detect_grid)
        self.assertIs(pipeline.extractor,parent.grid.extract_cells)

if __name__=='__main__':unittest.main()
