import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from src import recovery_fusion as f,recovery_geometry as g,recovery_experiments as r,versioned_json as j

def data(digits=None,ink_indices=()):
    p=[0]*81
    for i,v in (digits or {}).items():p[i]=v
    scores=np.zeros((81,10));scores[np.arange(81),p]=2.
    return {'predictions':p,'scores':{'values':scores.tolist()}},[{'suspect_ink':i in ink_indices} for i in range(81)]

class FusionTests(unittest.TestCase):
    def test_conflicting_component_no_early_weak_winner(self):
        b,features=data(ink_indices=(1,28));ocr={'predictions':[None]*81};ocr['predictions'][1]=ocr['predictions'][28]=5
        result=f.group_fuse(b,features,ocr)
        self.assertEqual(result['predictions'],b['predictions'])
        self.assertTrue(result['abstain'][1] and result['abstain'][28]);self.assertEqual(result['components'],[[1,28]])
        rng=np.random.default_rng(42)
        for _ in range(100):self.assertEqual(f.group_fuse(b,features,ocr,rng.permutation(81).tolist()),result)
        self.assertEqual(result['decisions'][1]['value_status'],'uncertain')
    def test_nonconflicting_simultaneous_and_chain(self):
        b,features=data(ink_indices=(0,1,10,80));o=[None]*81
        for i in (0,1,10):o[i]=5
        o[80]=2;result=f.group_fuse(b,features,{'predictions':o})
        self.assertEqual(result['components'],[[0,1,10],[80]])
        self.assertEqual(result['predictions'][80],2);self.assertEqual(sum(result['abstain']),3)
    def test_baseline_conflict_retains_original_nonblank(self):
        b,features=data({0:5},(1,));o=[None]*81;o[1]=5
        result=f.group_fuse(b,features,{'predictions':o})
        self.assertEqual(result['predictions'][0],5);self.assertEqual(result['predictions'][1],0)
        self.assertTrue(result['abstain'][1])
    def test_invalid_multidigit_and_bool_not_accepted(self):
        for value in (None,-1,0,10,'5',True):
            b,features=data(ink_indices=(0,));o=[None]*81;o[0]=value
            result=f.group_fuse(b,features,{'predictions':o})
            self.assertEqual(result['predictions'][0],0);self.assertTrue(result['abstain'][0])
    def test_remaining_baseline_conflict_flags_both(self):
        b,features=data({0:2,1:2});result=f.group_fuse(b,features,{'predictions':[None]*81})
        self.assertEqual(result['predictions'],b['predictions']);self.assertTrue(all(result['abstain'][:2]))
    def test_invalid_order_or_scores(self):
        b,features=data()
        with self.assertRaises(ValueError):f.group_fuse(b,features,{'predictions':[None]*81},[0]*81)
        b['scores']['values'][0][0]=float('nan')
        with self.assertRaises(ValueError):f.group_fuse(b,features,{'predictions':[None]*81})

class GeometryTests(unittest.TestCase):
    def test_primary_success_exact_and_no_fallback_calls(self):
        rgb=np.full((100,100,3),255,np.uint8);primary={'status':'detected','board_corners_edge_xy':[[1,1],[98,1],[98,98],[1,98]]}
        with patch.object(g.g,'detect_grid',side_effect=AssertionError('Should reuse primary')):
            x=g.fallback(rgb,primary)
        self.assertEqual(x['selected'],primary);self.assertFalse(x['fallback_used'])
    def test_multiple_candidates_never_promoted(self):
        for status in ('ambiguous','uncertain'):
            with patch.object(g.g,'detect_grid',side_effect=AssertionError('Not allowed')):
                result=g.fallback(np.full((100,100,3),255,np.uint8),{'status':status,'reason':'multiple_supported_grids'})
            self.assertEqual(result['status'],status)
    def test_photometry_uniform_dark_shadow_faint(self):
        x=np.tile(np.linspace(30,240,100,dtype=np.uint8),(100,1));x[25:75,48:51]-=10
        for arm in ('clahe','background'):
            for im in (np.zeros((100,100),np.uint8),np.full((100,100),127,np.uint8),x):
                out=g.photometry(im,arm);self.assertEqual(out.shape,im.shape);self.assertEqual(out.dtype,np.uint8)
                self.assertTrue(np.array_equal(out,g.photometry(im,arm)))
    def test_dual_disagreement_abstains(self):
        a={'status':'detected','board_corners_edge_xy':[[10,10],[90,10],[90,90],[10,90]]}
        b={'status':'detected','board_corners_edge_xy':[[25,10],[95,10],[95,90],[25,90]]}
        with patch.object(g.g,'detect_grid',side_effect=[a,b]):x=g.fallback(np.full((100,100,3),255,np.uint8),{'status':'not_found'})
        self.assertEqual(x['status'],'uncertain');self.assertIsNone(x['selected'])
    def test_dual_agreement_and_original_pixels_unchanged(self):
        a={'status':'detected','board_corners_edge_xy':[[10,10],[90,10],[90,90],[10,90]]};rgb=np.full((100,100,3),180,np.uint8);copy=rgb.copy()
        with patch.object(g.g,'detect_grid',side_effect=[a,a]):x=g.fallback(rgb,{'status':'not_found'})
        self.assertEqual(x['status'],'detected');np.testing.assert_array_equal(rgb,copy)
    def test_resized_fallback_all_corners_and_metadata_use_original_frame(self):
        import copy
        points=[[100,100],[1400,100],[1400,650],[100,650]]
        arm={'status':'detected','board_corners_edge_xy':points,'candidates':[{'board_corners_edge_xy':points}]}
        with patch.object(g.g,'detect_grid',side_effect=[copy.deepcopy(arm),copy.deepcopy(arm)]):
            result=g.fallback(np.full((1000,2000,3),200,np.uint8),{'status':'not_found'})
        self.assertEqual(result['status'],'detected')
        for output in result['arms'].values():
            self.assertEqual(output['display_dimensions'],[2000,1000])
            self.assertEqual(output['enhancement_working_dimensions'],[1536,768])
            np.testing.assert_allclose(output['board_corners_edge_xy'],np.array(points)*2000/1536)
            np.testing.assert_allclose(output['candidates'][0]['board_corners_edge_xy'],output['board_corners_edge_xy'])
    def test_actual_negative_fixtures(self):
        for kind in ('blank','rectangle','stripes','incomplete','multiple','non_sudoku_grid'):
            self.assertNotEqual(g.detect(r.fixture(kind,0))['status'],'detected',kind)

class RunnerTests(unittest.TestCase):
    def test_hash_roundtrip_resume_and_changed_identity(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'result.json';a={'inputs':{0:'a'},'scores':[1.,2.]};first=j.write(p,a)
            self.assertEqual(first,j.read(p));self.assertEqual(first,j.write(p,a))
            with self.assertRaises(ValueError):j.write(p,{'inputs':{0:'b'}})
    def test_candidate_rejects_test_paths(self):
        for path in ('artifacts/stage8-final-v1/plan.json','data/external/icosys-v2/v2_test/a.jpg','../other.json'):
            with self.assertRaises(ValueError):r.safe_path(path)
    def test_hybrid_gaussian_frozen_values(self):
        x=np.full((81,42,42),180,np.uint8);x[:,20:22,20]=50
        y=r.gaussian(x);self.assertEqual(y.shape,x.shape);np.testing.assert_array_equal(x[:,20,20],50)
        self.assertFalse(np.array_equal(x,y))
    def test_gate_does_not_confuse_more_abstain_with_accuracy(self):
        rows=[{'labels':[0]*81,'puzzle_id':'p'}];prev={'predictions':[0]*81,'abstain':[False]*81};policy={'predictions':[0]*81,'abstain':[True]*81}
        m=r.comparison(rows,[{'previous':prev,'policy':policy}]);self.assertEqual(m['corrected_errors'],0);self.assertEqual(m['candidate_exact'],m['baseline_exact'])

if __name__=='__main__':unittest.main()
