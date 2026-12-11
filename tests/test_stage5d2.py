import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image
from src import stage5d2_diagnostics as d
from src import stage5d1_pilot as pilot

class DiagnosticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases=d.build_plan();cls.rows=d.sources()
        cls.row=next(r for r in cls.rows.values() if r['stress_panel']=='1')
        cls.image,cls.ann,cls.mask=pilot.render(cls.row,'roboto')
        cls.grid=np.asarray(Image.fromarray(255-d.base._draw_grid()[:,:,0],mode='L').resize((512,512),Image.Resampling.LANCZOS))

    def test_counts_and_frozen_panel_membership(self):
        from collections import Counter
        self.assertEqual(Counter(c['family'] for c in self.cases),Counter(clean=360,**{'crop-translation':54,'board-corner':54,'blur':54,'shadow':54,'contrast':54,'jpeg':54}))
        ids={c['case_id'] for c in self.cases};panel=d.read_csv(d.PANEL)
        self.assertEqual(sum(r['case_id'] in ids for r in panel),234)
        self.assertEqual(sum(r['role']=='real-development-pilot' for r in panel),18)

    def test_parameter_generation_independent_of_global_rng_and_font(self):
        before=d.build_plan();np.random.seed(8);np.random.random(1000)
        self.assertEqual(before,d.build_plan())
        for family in ('board-corner','shadow'):
            group=[c for c in self.cases if c['puzzle_id']==self.row['puzzle_id'] and c['family']==family and c['severity']=='medium']
            self.assertEqual(len(group),3)
            self.assertTrue(all(c['parameters']==group[0]['parameters'] and c['seeds_u64_hex']==group[0]['seeds_u64_hex'] for c in group))

    def test_half_open_window_semantics(self):
        q=np.array([[0,0],[42,0],[42,42],[0,42]])
        np.testing.assert_array_equal(d.inside_quad(q,np.array([0,42,.5,.5]),np.array([.5,.5,0,42])),[True,False,True,False])

    def test_corner_displacement_mapping_and_unchanged_levels(self):
        for c in self.cases:
            if c['family'] not in ('crop-translation','board-corner'):continue
            estimated,fwd,inv=d.estimated_geometry(c)
            np.testing.assert_allclose(d.transform_edge_points(fwd,estimated),d.BOARD,atol=1e-4,rtol=0)
            radius=np.linalg.norm(estimated-d.BOARD,axis=1)
            expected=c['parameters'].get('displacement_px',c['parameters'].get('corner_displacement_px'))
            np.testing.assert_allclose(radius,expected,atol=1e-10,rtol=0)

    def test_perturbation_can_expose_grid_without_rewriting_scene(self):
        gray=np.asarray(self.image.convert('L'));original=gray.copy()
        _,baseline=d.measure(gray,self.ann,self.mask,self.grid,d.crop_quads(self.ann))
        qs=[q+np.array([2,0]) for q in d.crop_quads(self.ann)]
        crops,shifted=d.measure(gray,self.ann,self.mask,self.grid,qs)
        self.assertEqual(crops.shape,(81,42,42));np.testing.assert_array_equal(gray,original)
        self.assertGreater(sum(c['reference_grid_core_in_window'] for c in shifted),sum(c['reference_grid_core_in_window'] for c in baseline))

    def test_mask_loss_detector_is_not_vacuously_zero(self):
        gray=np.asarray(self.image.convert('L'));qs=[q+np.array([18,0]) for q in d.crop_quads(self.ann)]
        _,cells=d.measure(gray,self.ann,self.mask,self.grid,qs)
        self.assertGreater(sum(c['digit_core_lost'] for c in cells),0)

    def test_quality_is_single_effect_deterministic_and_monotone(self):
        rgb=np.asarray(self.image)
        for family in ('blur','shadow','contrast','jpeg'):
            c=next(c for c in self.cases if c['family']==family and c['puzzle_id']==self.row['puzzle_id'])
            a,meta=d.photo_transform(rgb,c);b,again=d.photo_transform(rgb,c)
            np.testing.assert_array_equal(a,b);self.assertEqual(meta,again)
            self.assertEqual(a.shape,rgb.shape);self.assertEqual(a.dtype,np.uint8)
            if family=='shadow':self.assertTrue((a.astype(int)<=rgb.astype(int)+1).all())
            if family=='contrast':self.assertGreater(int(a.min()),int(rgb.min()))

    def test_invalid_quad_fails_instead_of_becoming_blank(self):
        qs=d.crop_quads(self.ann);qs[0]=qs[0]-1000
        with self.assertRaises(ValueError):d.measure(np.asarray(self.image.convert('L')),self.ann,self.mask,self.grid,qs)

    def test_pixel_tamper_is_rejected_by_validator(self):
        from unittest.mock import patch
        selected=[c for c in self.cases if c['family']=='clean' and c['puzzle_id']==self.row['puzzle_id'] and c['font_id']=='roboto']
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            with patch.object(d,'PLAN',Path(d.MANIFEST)):
                records,_=d.generate(selected,root)
                d.validate(root,make_sheets=False)
                path=root/records[0]['image_path'];image=Image.open(path).copy();image.putpixel((0,0),(0,0,0));image.save(path)
                with self.assertRaises((ValueError,AssertionError)):d.validate(root,make_sheets=False)

    def test_small_all_family_pipeline_keeps_quality_geometry_identical(self):
        from unittest.mock import patch
        selected=[c for c in self.cases if c['puzzle_id']==self.row['puzzle_id'] and c['font_id']=='roboto']
        self.assertEqual(len(selected),13)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            with patch.object(d,'PLAN',Path(d.MANIFEST)):
                d.generate(selected,root);r=d.validate(root,make_sheets=False)
            self.assertEqual(r['cases'],13);self.assertEqual(r['generation_errors'],0)
            self.assertEqual(sum(r['photometric_exact_replays'].values()),8)
            self.assertEqual(r['geometric_crop_sets'],4)

    def test_print_layout_has_exact_clues_and_is_not_a_photo(self):
        from src.stage5d2_prints import draw_page
        row=next(r for r in d.read_csv(d.MANIFEST) if r['real_capture_id']=='R03')
        image,meta=draw_page(row,'dejavu_sans_mono')
        self.assertEqual(image.size,(1600,1800));self.assertEqual(meta['style'],'editorial')
        self.assertEqual(''.join(map(str,meta['labels_row_major'])),row['puzzle'])
        self.assertNotIn('solution',meta);self.assertGreaterEqual(meta['minimum_glyph_cell_clearance_px'],12)

if __name__=='__main__':unittest.main()
