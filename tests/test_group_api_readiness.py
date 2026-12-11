"""Exercise the unmodified serializer with injected Candidate evidence, not live inference."""
from io import BytesIO
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
from src import recovery_fusion as group,recognition_runtime as runtime

class GroupSerializerTests(unittest.TestCase):
    def serialize(self,indices):
        raw=np.full((81,42,42),200,np.uint8);scores=np.zeros((81,10));scores[:,0]=2
        base={'predictions':[0]*81,'scores':{'values':scores.tolist()}};features=[{'suspect_ink':i in indices} for i in range(81)]
        op=[None]*81
        for i in indices:op[i]=5
        policy=group.group_fuse(base,features,{'predictions':op})
        result={'policy':policy,'base_predictions':base['predictions'],'svm_scores':scores.tolist(),'times_seconds':{},
           'ocr_cells':{i:{'prediction':5,'reason':'accepted_single_digit','raw':[{'text':'5','score':.3}]} for i in indices},
           'routes':[d['route'] for d in policy['decisions']]}
        cells=[{'index':i,'row':i//9+1,'column':i%9+1} for i in range(81)]
        pipeline=runtime.Pipeline(models=(object(),object()),verify=False,
           detector=lambda rgb:{'status':'detected','board_corners_edge_xy':[[0,0],[42,0],[42,42],[0,42]]},
           extractor=lambda rgb,q:(raw,{'cells':cells}))
        data=BytesIO();Image.fromarray(np.full((42,42,3),200,np.uint8)).save(data,format='PNG')
        with patch.object(runtime.c,'timed_board',return_value=result):return pipeline.recognize(data.getvalue())
    def test_uncertain_zero_remains_distinct_from_predicted_blank(self):
        response,assets=self.serialize((1,28))
        self.assertEqual(len(response['cells']),81);self.assertEqual(response['review']['scope'],'all81')
        for i in (1,28):
            cell=response['cells'][i];self.assertEqual(cell['prediction'],0);self.assertEqual(cell['value_state'],'uncertain');self.assertTrue(cell['review_required'])
            self.assertEqual(cell['decision']['reason'],'unresolved_proposal_component')
        self.assertEqual(response['cells'][0]['value_state'],'predicted_blank');self.assertEqual(response['review']['flagged_indices'],[1,28])
        self.assertEqual(len(assets),82)
    def test_machine_baseline_and_edit_provenance_preserved(self):
        response,_=self.serialize((1,))
        self.assertEqual(response['baseline_grid'][0][1],0);self.assertEqual(response['raw_grid'][0][1],5)
        self.assertEqual(response['automatic_edits'][0]['reason'],'simultaneous_nonconflicting_proposal')
        self.assertEqual(response['status'],'review_required');self.assertTrue(response['review']['required'])

if __name__=='__main__':unittest.main()
