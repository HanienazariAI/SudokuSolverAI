from pathlib import Path
import os,unittest
from unittest.mock import patch
from src import group_gridfix_runtime as new,group_recognition_runtime as parent,final_recognition_selection as selection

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
        self.assertEqual(without_branch_guard(newapi), without_branch_guard(expected_api))
        self.assertIn("('main', 'experiment/ocr-improvement')", newapi)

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
