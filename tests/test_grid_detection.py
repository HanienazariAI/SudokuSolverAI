import unittest
from io import BytesIO
import cv2
import numpy as np
from PIL import Image
from src.grid_detection import decode_image,detect_grid,extract_cells,order_quad,TARGET,_axis_lattices
from src.grid_diagnostics import process_image
from src.geometry import transform_edge_points


def fixture(size=600,origin=(60,60),pitch=50,missing=()):
    rgb=np.full((size,size,3),255,np.uint8);x,y=origin
    for i in range(10):
        if ('v',i) not in missing:cv2.line(rgb,(x+i*pitch,y),(x+i*pitch,y+9*pitch),(0,0,0),2)
        if ('h',i) not in missing:cv2.line(rgb,(x,y+i*pitch),(x+9*pitch,y+i*pitch),(0,0,0),2)
    return rgb


class GridTests(unittest.TestCase):
    def test_complete_fixture_detected(self):
        r=detect_grid(fixture());self.assertEqual(r['status'],'detected',r)
        self.assertEqual(r['mode'],'automatic')

    def test_negative_white_rectangle_and_stripes(self):
        blank=np.full((600,600,3),255,np.uint8)
        rectangle=blank.copy();cv2.rectangle(rectangle,(60,60),(510,510),(0,0,0),3)
        stripes=fixture(missing=tuple(('h',i) for i in range(10)))
        for rgb in (blank,rectangle,stripes):self.assertNotEqual(detect_grid(rgb)['status'],'detected')

    def test_incomplete_no_hallucinated_crops(self):
        rgb=fixture(missing=tuple(('h',i) for i in (0,1,2,9)))
        raw=BytesIO();Image.fromarray(rgb).save(raw,format='PNG')
        result,crops,geometry,_=process_image(raw.getvalue())
        self.assertNotEqual(result['status'],'detected');self.assertIsNone(crops);self.assertIsNone(geometry)

    def test_missing_border_frame_touch_and_cut_content_not_success(self):
        for image in (fixture(missing=(('h',0),)), fixture(origin=(0,0)), fixture()[:450,:]):
            self.assertNotEqual(detect_grid(image)['status'],'detected')

    def test_limited_line_lattice_support(self):
        complete=list(np.arange(10)*50+60)
        self.assertIn((60.,510.),_axis_lattices(complete))
        self.assertEqual(_axis_lattices([20,40,60]),[])

    def test_extraction_projective_inverse_cells(self):
        q=np.array([[60,70],[500,90],[520,510],[75,530]],float)
        x,g=extract_cells(fixture(),q)
        h=np.array(g['forward_edge_matrix'])
        for cell in g['cells']:
            l,t,r,b=cell['canonical_crop_bounds_half_open']
            expected=[[l,t],[r,t],[r,b],[l,b]]
            self.assertTrue(np.allclose(transform_edge_points(h,np.array(cell['source_crop_quad'])),expected,atol=1e-4))

    def test_deterministic_and_image_only_api(self):
        import inspect
        self.assertEqual(list(inspect.signature(process_image).parameters),['data'])
        left=detect_grid(fixture());right=detect_grid(fixture())
        left.pop('detection_seconds');right.pop('detection_seconds');self.assertEqual(left,right)

    def test_two_grids_ambiguous(self):
        rgb=fixture(size=1100,origin=(30,100));other=fixture(size=1100,origin=(600,100))
        result=detect_grid(np.minimum(rgb,other))
        self.assertEqual(result['status'],'ambiguous',result)

    def test_mild_rotation_and_perspective(self):
        rgb=fixture()
        rot=cv2.getRotationMatrix2D((300,300),5,1)
        rotated=cv2.warpAffine(rgb,rot,(600,600),borderValue=(255,255,255))
        src=np.array([[60,60],[510,60],[510,510],[60,510]],np.float32)
        dst=np.array([[80,65],[495,80],[520,500],[65,520]],np.float32)
        warped=cv2.warpPerspective(rgb,cv2.getPerspectiveTransform(src,dst),(600,600),borderValue=(255,255,255))
        for image in (rotated,warped):self.assertEqual(detect_grid(image)['status'],'detected')

    def test_extraction_order_half_pixel_and_direct_pixels(self):
        rgb=np.full((512,512,3),255,np.uint8)
        for i in range(81):
            row,col=divmod(i,9);rgb[31+50*row:81+50*row,31+50*col:81+50*col]=i*3
        x,g=extract_cells(rgb,TARGET)
        self.assertEqual(x.shape,(81,42,42));self.assertEqual(g['crop_policy'],'inner-cell-crop-v2')
        for i in range(81):self.assertTrue(np.all(x[i]==i*3))
        self.assertEqual(g['cells'][0]['canonical_crop_bounds_half_open'],[35,35,77,77])
        self.assertEqual(g['cells'][-1]['index'],80)
        h=np.array(g['forward_edge_matrix']);inv=np.array(g['inverse_edge_matrix'])
        self.assertTrue(np.allclose(transform_edge_points(inv,transform_edge_points(h,TARGET)),TARGET,atol=1e-4))
        self.assertFalse(any('label' in c for c in g['cells']))

    def test_exif_2_6_8_exactly_once(self):
        rgb=np.zeros((40,60,3),np.uint8);rgb[:20,:30]=[255,0,0]
        for orientation in (2,6,8):
            stream=BytesIO();im=Image.fromarray(rgb);exif=im.getexif();exif[274]=orientation;im.save(stream,format='PNG',exif=exif)
            actual,meta=decode_image(stream.getvalue())
            operation={2:Image.Transpose.FLIP_LEFT_RIGHT,6:Image.Transpose.ROTATE_270,8:Image.Transpose.ROTATE_90}[orientation]
            expected=np.array(Image.fromarray(rgb).transpose(operation))
            self.assertTrue(np.array_equal(actual,expected));self.assertEqual(meta['exif_orientation'],orientation)
            mapped=transform_edge_points(np.array(meta['raw_edge_to_display_edge_matrix']),np.array([[0,0],[60,40]],float))
            self.assertTrue((mapped>=0).all())
            self.assertTrue((mapped[:,0]<=actual.shape[1]).all());self.assertTrue((mapped[:,1]<=actual.shape[0]).all())

    def test_invalid_decode_alpha_and_bounds(self):
        r,*_=process_image(b'not an image');self.assertEqual(r['status'],'invalid_input')
        stream=BytesIO();Image.new('RGBA',(100,100)).save(stream,format='PNG')
        r,*_=process_image(stream.getvalue());self.assertEqual(r['status'],'invalid_input')
        with self.assertRaises(ValueError):extract_cells(fixture(),TARGET-100)
        with self.assertRaises(ValueError):order_quad(np.zeros((4,2)))


if __name__=='__main__':unittest.main()
