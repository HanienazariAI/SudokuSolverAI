import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import cv2,numpy as np
from src import adaptive_preprocessing_candidate as a,versioned_json as j

class FFTTests(unittest.TestCase):
    def pattern(self):
        yy,xx=np.mgrid[:42,:42];x=180+12*np.cos(2*np.pi*xx/4)+.2*xx+.1*yy
        return np.tile(np.rint(x).astype(np.uint8),(81,1,1))
    def test_strong_periodic_texture(self):
        d=a.decide(self.pattern());self.assertTrue(d['blur_enabled']);self.assertEqual(d['coherent_cells'],81)
    def test_uniform_gradient_and_grid_edges_do_not_trigger(self):
        for value in (0,127,255):self.assertFalse(a.decide(np.full((81,42,42),value,np.uint8))['blur_enabled'])
        yy,xx=np.mgrid[:42,:42];x=np.rint(50+2*xx+yy).astype(np.uint8);raw=np.tile(x,(81,1,1));raw[:,:3]=0;raw[:,-3:]=0;raw[:,:,:3]=0;raw[:,:,-3:]=0
        self.assertFalse(a.decide(raw)['blur_enabled'])
    def test_random_noise_not_narrowband(self):
        raw=np.clip(np.random.default_rng(42).normal(180,10,(81,42,42)),0,255).astype(np.uint8)
        self.assertFalse(a.decide(raw)['blur_enabled'])
    def test_already_blurred_or_weak_periodic_retain_original(self):
        raw=self.pattern();blur=np.stack([cv2.GaussianBlur(x,(0,0),2.) for x in raw]);self.assertFalse(a.decide(blur)['blur_enabled'])
        raw=np.rint(180+(raw.astype(float)-180)/20).clip(0,255).astype(np.uint8);self.assertFalse(a.decide(raw)['blur_enabled'])
    def test_minority_periodic_not_whole_board(self):
        raw=self.pattern();raw[40:]=180;self.assertFalse(a.decide(raw)['blur_enabled'])
    def test_cell_permutation_invariance_and_pixels_unchanged(self):
        raw=self.pattern();old=raw.copy();left=a.decide(raw);right=a.decide(raw[::-1]);self.assertEqual(left,right);np.testing.assert_array_equal(raw,old)
    def test_invalid_input_rejected(self):
        with self.assertRaises(ValueError):a.decide(np.zeros((1,42,42),np.uint8))
        with self.assertRaises(ValueError):a.decide(np.zeros((81,42,42),np.float32))
    def test_missing_ocr_cannot_launch_when_gate_stopped(self):
        with tempfile.TemporaryDirectory() as d,patch.object(a,'OUT',Path(d)),patch.object(a,'checked'),patch.object(a.r.e,'predictor',side_effect=AssertionError('No model allowed')):
            j.write(Path(d)/'new-call-plan.json',{'eligible_to_request':False,'new_calls':1})
            with self.assertRaises(ValueError):a.owner_fill(1)
    def test_pending_resume_promotes_only_after_exact_raw_ocr(self):
        from src import recovery_fusion as group
        raw=np.full((81,42,42),200,np.uint8);scores=np.zeros((81,10));scores[:,1]=1
        base={'predictions':[1]*81,'scores':{'values':scores.tolist()}};features=[{'suspect_ink':False}]*81
        rows=[{'key':co,'cohort':co,'labels':[1]*81,'puzzle_id':co} for co in ('real','monitor')]
        def caches(row,_raw):return {i:{'prediction':1} for i in range(81) if row['cohort']=='real' or i!=4}
        previous={'predictions':[1]*81,'abstain':[True]*81}
        with tempfile.TemporaryDirectory() as d,patch.object(a,'OUT',Path(d)/'adaptive'),patch.object(a.r,'OUT',Path(d)/'prior'),patch.object(a,'checked'),patch.object(a.r,'all_screen_rows',return_value=rows),patch.object(a.r,'raw_case',return_value=raw),patch.object(a.r,'cache_cells',side_effect=caches),patch.object(a.r,'base_and_features',return_value=(base,features,previous)),patch.object(a,'decide',return_value={'blur_enabled':True}),patch.object(a.r.e,'predictor',side_effect=AssertionError('No real model allowed')):
            j.write(a.OUT/'candidate.json',{'fixture':True})
            for row in rows:
                j.write(a.r.OUT/'hybrid-svm'/(row['key']+'.json'),dict(base,identity={'raw_sha256':a.r.array_sha(raw)}))
                cache=caches(row,raw);op={'predictions':[cache[i]['prediction'] if i in cache else None for i in range(81)]}
                j.write(a.r.OUT/'group-screen/cases'/(row['key']+'.json'),{'policy':group.group_fuse(base,features,op)})
            a.screen();a.screen()
            self.assertFalse((a.OUT/'cases/monitor.json').exists())
            j.write(a.OUT/'new-raw-ocr/monitor/04.json',{'candidate_sha256':a.r.sha(a.OUT/'candidate.json'),'input_sha256':a.r.array_sha(raw[4]),'prediction':1,'reason':'accepted_single_digit','raw':[{'text':'1','score':.3}]})
            a.screen();a.screen();self.assertTrue((a.OUT/'cases/monitor.json').exists())
            self.assertEqual(j.read(a.OUT/'new-call-plan.json')['new_calls'],1)

if __name__=='__main__':unittest.main()
