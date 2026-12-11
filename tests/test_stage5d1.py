import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src import render_clean as production
from src import stage5d1_selection as selection
from src import stage5d1_pilot as pilot
from src.profile_sudoku import count_solutions


class Stage5D1Tests(unittest.TestCase):
    def test_largest_remainders_conserve_and_break_ties_by_clue(self):
        self.assertEqual(selection.quotas({29:1,30:1,31:1},2),{29:1,30:1,31:0})
        self.assertEqual(sum(selection.quotas({30:17,31:23,32:81},60).values()),60)

    def test_structural_key_preserves_dihedral_digit_renaming(self):
        p=selection.read_csv(selection.PRIOR)[0]['puzzle']
        transformed=''.join(p[i] for i in selection.PERMS[5]).translate(str.maketrans('123456789','987654321'))
        self.assertEqual(selection.structural_key(p),selection.structural_key(transformed))

    def test_content_roles_nested_panels_and_solution_independence(self):
        rows=selection.read_csv(selection.MANIFEST);prior=selection.read_csv(selection.PRIOR)
        self.assertEqual(len(rows),66);self.assertEqual(len({r['puzzle_id'] for r in rows}),66)
        self.assertFalse({r['puzzle'] for r in rows}&{r['puzzle'] for r in prior})
        self.assertFalse({r['solution'] for r in rows}&{r['solution'] for r in prior})
        self.assertEqual(len({r['solution'] for r in rows}),66)
        old_keys={selection.structural_key(r['puzzle']) for r in prior}
        self.assertFalse({selection.structural_key(r['puzzle']) for r in rows}&old_keys)
        for r in rows:
            if r['font_pilot']=='1':self.assertEqual(r['stress_panel'],'1')
            if r['stress_panel']=='1':self.assertEqual(r['ocr_clean_panel'],'1')
        self.assertEqual(sum(r['font_pilot']=='1' for r in rows),6)
        self.assertEqual(sum(r['stress_panel']=='1' for r in rows),9)
        self.assertEqual(sum(r['ocr_clean_panel']=='1' for r in rows),12)
        for r in rows:
            n,answer,_=count_solutions(r['puzzle']);self.assertEqual((n,answer),(1,r['solution']))

    def test_fixed_ocr_panel_reproduces_without_models(self):
        rows=selection.read_csv(selection.MANIFEST);cases=selection.panel(rows)
        self.assertEqual(len(cases),252)
        self.assertEqual(selection.csv_bytes(cases,list(cases[0])),selection.PANEL.read_bytes())
        self.assertEqual(sum(c['role']=='real-development-pilot' for c in cases),18)

    def test_adapter_preserves_production_pixels_and_registry(self):
        row=next(r for r in selection.read_csv(selection.MANIFEST) if r['font_pilot']=='1')
        registry=dict(production.FONT_SPECS)
        original,_=production.render_clean(puzzle_id=row['puzzle_id'],puzzle=row['puzzle'],split='train',font_id='roboto')
        diagnostic,a,mask=pilot.render(row,'roboto')
        np.testing.assert_array_equal(np.asarray(original),np.asarray(diagnostic))
        self.assertEqual(registry,production.FONT_SPECS)
        self.assertEqual(a['split'],'development');self.assertNotIn('solution',a)

    def test_all_new_fonts_geometry_masks_and_tamper_detection(self):
        row=next(r for r in selection.read_csv(selection.MANIFEST) if r['font_pilot']=='1')
        for font in selection.FONT_ORDER[3:]:
            image,ann,mask=pilot.render(row,font)
            with tempfile.TemporaryDirectory() as directory:
                ip=Path(directory)/'image.png';ap=Path(directory)/'image.json'
                ip.write_bytes(production._encode_png(image));ap.write_bytes(pilot.encode_json(ann))
                stats=pilot.verify(ip,ap,row,mask)
                self.assertEqual(stats['digit_support_lost'],0)
                ann['geometry']['cells'][0]['inner_crop_quad_final_px'][0][0]+=1
                ap.write_bytes(pilot.encode_json(ann))
                with self.assertRaises(AssertionError):pilot.verify(ip,ap,row,mask)

    def test_diagnostic_crops_use_shared_half_pixel_helper_without_split_relabeling(self):
        from src.recognition_crops import rectify_gray42
        row=next(r for r in selection.read_csv(selection.MANIFEST) if r['font_pilot']=='1')
        image,ann,_=pilot.render(row,'oswald');gray=np.asarray(image.convert('L'))
        for i,cell in enumerate(ann['geometry']['cells']):
            rr,cc=divmod(i,9)
            crop=rectify_gray42(gray,cell['inner_crop_quad_final_px'])
            self.assertEqual(crop.shape,(42,42))
            np.testing.assert_array_equal(crop,gray[35+rr*50:77+rr*50,35+cc*50:77+cc*50])
        self.assertEqual(ann['split'],'development')

    def test_saved_pilot_metadata_matches_files_and_font_register(self):
        paths=list((pilot.OUT/'annotations').glob('*.json'))
        if not paths:self.skipTest('Generate isolated Pilot before saved-artifact check')
        self.assertEqual(len(paths),36);specs,_=pilot.specifications()
        source_rows={r['puzzle_id']:r for r in selection.read_csv(selection.MANIFEST)}
        for path in paths:
            ann=json.loads(path.read_text());fid=ann['renderer']['font']['font_id'];spec=specs[fid]
            ip=pilot.OUT/ann['image_path']
            self.assertEqual(ann['image'],{'width':512,'height':512,'mode':'RGB','format':'PNG','sha256':pilot.digest(ip)})
            self.assertEqual(ann['puzzle'],source_rows[ann['puzzle_id']]['puzzle'])
            self.assertEqual(ann['renderer']['font']['sha256'],spec.sha256)
            self.assertEqual(ann['renderer']['font']['filename'],spec.filename)
            self.assertEqual(ann['diagnostic']['font_register_sha256'],pilot.digest(pilot.REGISTER))
            self.assertEqual(ann['diagnostic']['selection_manifest_sha256'],pilot.digest(selection.MANIFEST))
            self.assertEqual(ann['diagnostic']['easyocr_panel_sha256'],pilot.digest(selection.PANEL))
            self.assertEqual(ann['diagnostic']['adapter_source_sha256'],pilot.digest(Path(pilot.__file__)))

if __name__=='__main__':unittest.main()
