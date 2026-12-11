"""Product wiring tests with injected evidence; no model inference or holdout access."""
from io import BytesIO
import os
import unittest
from unittest.mock import Mock, patch
import numpy as np
from PIL import Image
from src import group_recognition_runtime as runtime, recognition_selection as selection
from src import recognition_runtime as previous


class GroupProductTests(unittest.TestCase):
    def test_both_frozen_versions_verify_and_explicit_rollback(self):
        self.assertEqual(runtime.verify_freeze()['architecture_version'], runtime.VERSION)
        self.assertEqual(previous.verify_freeze()['architecture_version'], 'recognition-ink-ocr-v1')
        for choice, module in [('group', runtime), ('baseline', previous)]:
            with patch.dict(os.environ, {'SUDOKU_RECOGNITION_ARCHITECTURE': choice}):
                self.assertIs(selection.runtime_module(), module)
        with patch.dict(os.environ, {'SUDOKU_RECOGNITION_ARCHITECTURE': 'invalid'}):
            with self.assertRaises(ValueError): selection.runtime_module()

    def test_real_adapter_exposes_group_review_and_original_evidence(self):
        raw=np.full((81,42,42),255,np.uint8)
        scores=np.zeros((81,10));scores[:,0]=2
        # Same-column competing proposals must both remain uncertain, never become definite blanks.
        features=[{'suspect_ink':i in (1,28)} for i in range(81)]
        base={'predictions':[0]*81,'scores':{'values':scores.tolist()}}
        ocr=[None]*81;ocr[1]=ocr[28]=5
        policy=runtime.fusion.group_fuse(base,features,{'predictions':ocr})
        result={'policy':policy,'base_predictions':base['predictions'],'svm_scores':scores.tolist(),
                'ocr_cells':{i:{'prediction':5,'raw':[{'text':'5','score':.3}]} for i in (1,28)},
                'routes':[d['route'] for d in policy['decisions']],'times_seconds':{}}
        geometry={'cells':[{'index':i,'row':i//9+1,'column':i%9+1} for i in range(81)]}
        p=runtime.Pipeline(models=(object(),object()),verify=False,
            detector=lambda rgb:{'status':'detected','board_corners_edge_xy':[[0,0],[60,0],[60,60],[0,60]]},
            extractor=lambda *args:(raw,geometry))
        image=BytesIO();Image.new('RGB',(60,60),'white').save(image,format='PNG')
        with patch.object(runtime,'timed_board',return_value=result) as call:
            response,assets=p.recognize(image.getvalue())
        call.assert_called_once()
        self.assertEqual(response['provenance']['architecture'],runtime.VERSION)
        self.assertEqual(response['review']['flagged_indices'],[1,28])
        self.assertEqual(response['review']['scope'],'all81')
        for i in (1,28):
            cell=response['cells'][i]
            self.assertEqual(cell['value_state'],'uncertain')
            self.assertEqual(cell['prediction'],0)
            self.assertEqual(cell['review_group_indices'],[1,28])
            self.assertEqual(cell['baseline_prediction'],0)
            self.assertEqual(cell['ocr']['raw'][0]['text'],'5')
        self.assertEqual(len(assets),82)
        self.assertEqual(response['cells'][0]['value_state'],'predicted_blank')

    def test_live_path_uses_frozen_routes_raw_ocr_and_group_policy(self):
        raw=np.full((81,42,42),255,np.uint8)
        scores=np.zeros((81,10));scores[:,0]=2
        model=Mock();model.decision_function.return_value=scores
        ocr=Mock(return_value=[([[0,0],[1,0],[1,1],[0,1]],'5',.3)])
        features=[{'suspect_ink':i in (1,28)} for i in range(81)]
        with patch('src.benchmark_recognition.hog_features',return_value=np.zeros((81,1))), \
             patch.object(runtime.e,'ink',side_effect=features):
            result=runtime.timed_board(raw,model,ocr)
        self.assertEqual(ocr.call_count,2)
        for call,i in zip(ocr.call_args_list,(1,28)):
            np.testing.assert_array_equal(call.args[0],raw[i])
        self.assertEqual(result['policy']['components'],[[1,28]])
        self.assertEqual([i for i,x in enumerate(result['policy']['abstain']) if x],[1,28])
        self.assertEqual(result['policy']['predictions'],[0]*81)

    def test_uncertain_geometry_does_not_load_models(self):
        image=BytesIO();Image.new('RGB',(60,60),'white').save(image,format='PNG')
        for status in ('not_found','uncertain','ambiguous','invalid_input'):
            extract=Mock(side_effect=AssertionError('no extraction permitted'))
            p=runtime.Pipeline(verify=False,detector=lambda rgb:{'status':status},extractor=extract)
            with patch.object(p,'load_models',side_effect=AssertionError('no inference permitted')):
                response,_=p.recognize(image.getvalue())
            self.assertIsNone(response['raw_grid']);extract.assert_not_called()

    def test_inherited_model_cache_loads_once(self):
        model=Mock();model.classes_.tolist.return_value=list(range(10));ocr=Mock()
        p=runtime.Pipeline(verify=False)
        with patch('joblib.load',return_value=model) as load,patch.object(runtime.e,'predictor',return_value=ocr) as factory:
            p.load_models();p.load_models()
        load.assert_called_once();factory.assert_called_once()


if __name__=='__main__': unittest.main()
