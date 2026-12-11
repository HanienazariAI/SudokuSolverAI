"""Bounded regression and conservative geometric guards; no OCR/model calls."""
import unittest
from unittest.mock import patch
import cv2,numpy as np
from src import grid_detection as old,grid_detection_v2 as new
from tests.test_grid_detection import fixture

class ValidDedupTests(unittest.TestCase):
    def test_invalid_large_candidate_cannot_hide_valid_nested_candidate(self):
        outer=np.array([[45,45],[525,45],[525,525],[45,525]],np.int32).reshape(-1,1,2)
        inner=np.array([[60,60],[510,60],[510,510],[60,510]],np.int32).reshape(-1,1,2)
        self.assertGreater(old.iou(outer.reshape(4,2),inner.reshape(4,2)),.85)
        calls=[]
        def evidence(ink,q,cfg):
            calls.append(q.copy());return {'valid':bool(q[0,0]==60),'score':1.,'border_support':4}
        for module,expected,count in [(old,'not_found',1),(new,'detected',2)]:
            calls.clear()
            with patch.object(module.cv2,'findContours',return_value=([outer,inner],None)),patch.object(module,'grid_evidence',side_effect=evidence),patch.object(module,'line_candidates',return_value=[]):
                result=module.detect_grid(fixture())
            self.assertEqual(result['status'],expected);self.assertEqual(len(calls),count)

    def test_positive_rotation_perspective_and_no_false_accepts(self):
        rgb=fixture();rotation=cv2.getRotationMatrix2D((300,300),5,1)
        rotated=cv2.warpAffine(rgb,rotation,(600,600),borderValue=(255,255,255))
        src=np.array([[60,60],[510,60],[510,510],[60,510]],np.float32)
        dst=np.array([[80,65],[495,80],[520,500],[65,520]],np.float32)
        perspective=cv2.warpPerspective(rgb,cv2.getPerspectiveTransform(src,dst),(600,600),borderValue=(255,255,255))
        for im in (rgb,rotated,perspective):self.assertEqual(new.detect_grid(im)['status'],'detected')
        blank=np.full((600,600,3),255,np.uint8);rectangle=blank.copy();cv2.rectangle(rectangle,(60,60),(510,510),(0,0,0),3)
        negatives=[blank,rectangle,fixture(missing=tuple(('h',i) for i in range(10))),
          fixture(missing=tuple(('h',i) for i in (0,1,2,9))),fixture(missing=(('h',0),)),fixture(origin=(0,0)),fixture()[:450,:]]
        for im in negatives:self.assertNotEqual(new.detect_grid(im)['status'],'detected')
        multiple=np.minimum(fixture(size=1100,origin=(30,100)),fixture(size=1100,origin=(600,100)))
        self.assertEqual(new.detect_grid(multiple)['status'],'ambiguous')

    def test_all_thresholds_and_caps_unchanged(self):
        self.assertEqual(new.GridConfig().__dict__,old.GridConfig().__dict__)
        self.assertEqual(new._axis_lattices(list(np.arange(10)*50+60)),old._axis_lattices(list(np.arange(10)*50+60)))

if __name__=='__main__':unittest.main()
