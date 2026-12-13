from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import threading
import unittest
from unittest.mock import patch
from urllib.request import Request, urlopen

import cv2
import numpy as np
from PIL import Image

from src import adaptive_grid_recovery as recovery, grid_detection_v2 as grid, versioned_json
from src.image_orientation import canonicalize
from src.product_recognition import Pipeline
from src.stage7_final_api import APIError, PREFIX, ThreadingHTTPServer, dispatch, handler
from src.stage7_service import Service

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = next((ROOT / 'examples/synthetic').glob('*.png'))


def tilted_image(rgb):
    axis = np.arange(512)
    points = [0, *range(31,482,50), 511]
    shifts = [0,0,9,11,7,-4,-10,-11,-7,4,0,0]
    x = np.interp(axis, np.array(points)+shifts, points)
    y = np.interp(axis, np.array(points)-shifts, points)
    tx, ty = np.meshgrid(x.astype('float32'), y.astype('float32'))
    remapped = cv2.remap(rgb, tx, ty, cv2.INTER_LINEAR, borderValue=(255,255,255))
    source = np.array([[0,0],[511,0],[511,511],[0,511]], np.float32)
    destination = np.array([[52,25],[593,68],[555,591],[37,541]], np.float32)
    return cv2.warpPerspective(remapped, cv2.getPerspectiveTransform(source,destination),
                               (640,640), borderValue=(255,255,255))


def png(array):
    file = BytesIO()
    Image.fromarray(array).save(file, format='PNG')
    return file.getvalue()


def form(image, angle=b'0'):
    return (b'--sample\r\nContent-Disposition: form-data; name="image"; filename="board.png"\r\n'
            b'Content-Type: image/png\r\n\r\n' + image +
            b'\r\n--sample\r\nContent-Disposition: form-data; name="rotation"\r\n\r\n' + angle +
            b'\r\n--sample--\r\n')


class ProductGeometryTests(unittest.TestCase):
    def setUp(self):
        self.rgb, _ = grid.decode_image(SAMPLE.read_bytes())

    def test_standard_bypasses_recovery_and_preserves_crops(self):
        primary = grid.detect_grid(self.rgb)
        with patch.object(recovery, '_observed_grid', side_effect=AssertionError):
            self.assertIs(recovery.recover(self.rgb, primary), primary)
        corners = np.asarray(primary['board_corners_edge_xy'])
        crops, metadata = grid.extract_cells(self.rgb, corners)
        pipeline = Pipeline()
        actual = pipeline.detect(self.rgb)
        self.assertEqual(primary['board_corners_edge_xy'],actual['board_corners_edge_xy'])
        current_crops, current_metadata = pipeline.extract(self.rgb, corners)
        np.testing.assert_array_equal(current_crops,crops)
        self.assertEqual(current_metadata,metadata)
        self.assertEqual(crops.shape, (81,42,42))
        self.assertIn('forward_edge_matrix', metadata)

    def test_local_grid_uses_all_ordered_convex_cells(self):
        rgb = tilted_image(self.rgb)
        primary = grid.detect_grid(rgb)
        self.assertEqual(primary['status'], 'not_found')
        detected = recovery.recover(rgb, primary)
        self.assertEqual(detected['geometry_path'], 'observed_local_grid')
        self.assertGreaterEqual(detected['recovery']['crossings_supported'], 90)
        crops, extraction = recovery.extract_observed(rgb, detected)
        self.assertEqual(crops.shape, (81,42,42))
        self.assertNotIn('forward_edge_matrix', extraction)
        for index, cell in enumerate(extraction['cells']):
            self.assertEqual((cell['index'],cell['row'],cell['column']), (index,index//9+1,index%9+1))
            self.assertTrue(cv2.isContourConvex(np.asarray(cell['source_cell_quad'],np.float32)))

    def test_recovery_does_not_accept_missing_lines_or_multiple_tables(self):
        blank = np.full_like(self.rgb, 255)
        missing = tilted_image(self.rgb)[:520]
        multiple = np.pad(np.concatenate((self.rgb, self.rgb), axis=1), ((20,20),(10,10),(0,0)), constant_values=255)
        for image in (blank, missing, multiple):
            primary = grid.detect_grid(image)
            output = recovery.recover(image, primary)
            self.assertNotEqual(output['status'], 'detected')

    def test_uniform_observed_grid_uses_fit_instead_of_local_cells(self):
        primary = {'status':'not_found','reason':'controlled_entry_point'}
        output = recovery.recover(self.rgb,primary)
        self.assertEqual(output['geometry_path'],'observed_global_grid')
        self.assertLessEqual(output['recovery']['global_fit_rms_px'],2)
        _, extraction = recovery.extract_observed(self.rgb,output)
        self.assertIn('forward_edge_matrix',extraction)

    def test_preview_through_service_snapshot_and_asset_http(self):
        def recognizer(data, angle):
            rgb, _ = grid.decode_image(data)
            detected = recovery.recover(rgb, grid.detect_grid(rgb))
            crops, geometry = (recovery.extract_observed(rgb,detected)
                              if detected.get('geometry_path') else
                              grid.extract_cells(rgb, np.asarray(detected['board_corners_edge_xy'])))
            names = [f'cell-{i:02}.png' for i in range(81)]
            assets = dict(zip(names,map(png,crops)))
            assets['display.png'] = png(rgb)
            return ({'status':'review_required','extraction':geometry,'detection':detected,
                     'cells':[{'crop_asset':name} for name in names]},assets)
        with TemporaryDirectory() as folder:
            service = Service(folder, recognizer)
            with ThreadingHTTPServer(('127.0.0.1',0), handler(service)) as server:
                thread = threading.Thread(target=server.serve_forever)
                thread.start()
                try:
                    base = f'http://127.0.0.1:{server.server_port}'
                    for rgb in (self.rgb, tilted_image(self.rgb)):
                        request = Request(base+PREFIX+'/recognize', data=form(png(rgb)),
                                          headers={'Content-Type':'multipart/form-data; boundary=sample'})
                        with urlopen(request,timeout=10) as response:
                            result = json.load(response)
                        record = versioned_json.read(Path(folder)/result['recognition_id']/'snapshot.json')
                        self.assertEqual(record['response'], result)
                        with urlopen(base+result['detected_board_url'],timeout=10) as response:
                            preview = response.read()
                        self.assertEqual(sha256(preview).hexdigest(), record['assets']['detected.png'])
                        self.assertEqual(Image.open(BytesIO(preview)).size, (450,450))
                finally:
                    server.shutdown()
                    thread.join()


class OrientationTests(unittest.TestCase):
    def test_all_rotations_are_lossless_for_identity_and_exif(self):
        array = np.arange(12*8*3,dtype=np.uint8).reshape(8,12,3)
        for exif, offset in ((1,0),(6,3),(8,1)):
            data = BytesIO()
            tags = Image.Exif()
            tags[274] = exif
            Image.fromarray(array).save(data,format='PNG',exif=tags)
            original = data.getvalue()
            for angle in (0,90,180,270):
                encoded, meta = canonicalize(original,angle)
                preview, _ = canonicalize(original,angle,preview=True)
                with Image.open(BytesIO(encoded)) as image, Image.open(BytesIO(preview)) as before:
                    np.testing.assert_array_equal(np.asarray(image), np.rot90(array,k=offset-angle//90))
                    np.testing.assert_array_equal(np.asarray(image),np.asarray(before))
                    self.assertIsNone(image.getexif().get(274))
                self.assertEqual(meta['original_sha256'],sha256(original).hexdigest())
                self.assertEqual(meta['pipeline_input_sha256'],sha256(encoded).hexdigest())

    def test_invalid_rotation_is_rejected_before_service_work(self):
        for path in ('recognize','orientation'):
            with self.assertRaises(APIError) as error:
                dispatch(None,PREFIX+'/'+path,'multipart/form-data; boundary=sample',form(b'image',b'45'))
            self.assertEqual(error.exception.code, 'invalid_rotation')
