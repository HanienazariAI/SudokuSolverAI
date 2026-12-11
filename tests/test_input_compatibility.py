from io import BytesIO
from unittest import TestCase
from unittest.mock import Mock, patch
import hashlib
import numpy as np
from PIL import Image, ImageOps
from src.input_compatibility import prepare_image, recognize_compatible, ImageInputError
from src.grid_detection import decode_image

def encoded(mode='RGB', value=None, **options):
    im=Image.new(mode,(12,10),value if value is not None else (12,34,56))
    b=BytesIO();im.save(b,format='PNG',**options);return b.getvalue()

class CompatibilityTests(TestCase):
    def test_existing_rgb_and_gray_pass_through_exact_bytes(self):
        for data in (encoded(),encoded('L',91)):
            prepared,meta=prepare_image(data)
            self.assertIs(prepared,data);self.assertEqual(meta['transformation'],'none')
            self.assertEqual(meta['original_sha256'],meta['pipeline_input_sha256'])
    def test_fully_opaque_alpha_preserves_exact_display_pixels(self):
        for mode,value in [('RGBA',(12,34,56,255)),('LA',(80,255))]:
            exif=Image.Exif();exif[274]=6
            data=encoded(mode,value,exif=exif)
            prepared,meta=prepare_image(data);actual,info=decode_image(prepared)
            with Image.open(BytesIO(data)) as im:expected=np.array(ImageOps.exif_transpose(im).convert('RGB'))
            np.testing.assert_array_equal(actual,expected)
            self.assertEqual(info['exif_orientation'],6);self.assertEqual(meta['alpha_extrema'],[255,255])
    def test_palette_transparency_entry_unused_is_accepted(self):
        im=Image.new('P',(10,10),0);im.putpalette([255,255,255,0,0,0]+[0]*762)
        b=BytesIO();im.save(b,format='PNG',transparency=1)
        prepared,_=prepare_image(b.getvalue());self.assertEqual(Image.open(BytesIO(prepared)).mode,'RGB')
        self.assertEqual(decode_image(prepared)[0].shape,(10,10,3))
    def test_actual_transparency_rejected_without_compositing(self):
        for value in (0,254):
            with self.assertRaises(ImageInputError) as ex:prepare_image(encoded('RGBA',(0,0,0,value)))
            self.assertEqual(ex.exception.code,'actual_transparency')
    def test_specific_errors_and_limits(self):
        for data,code in [(b'','empty_image'),(b'invalid','corrupt_image')]:
            with self.assertRaises(ImageInputError) as ex:prepare_image(data)
            self.assertEqual(ex.exception.code,code)
        with patch('src.input_compatibility.MAX_PIXELS',1):
            with self.assertRaises(ImageInputError) as ex:prepare_image(encoded())
            self.assertEqual(ex.exception.code,'decoded_pixel_limit')
        with patch('src.input_compatibility.MAX_BYTES',1):
            with self.assertRaises(ImageInputError) as ex:prepare_image(encoded())
            self.assertEqual(ex.exception.code,'image_too_large')
    def test_animation_rejected(self):
        b=BytesIO();Image.new('RGB',(10,10),'red').save(b,format='PNG',save_all=True,append_images=[Image.new('RGB',(10,10),'blue')])
        with self.assertRaises(ImageInputError) as ex:prepare_image(b.getvalue())
        self.assertEqual(ex.exception.code,'animated_image')
    def test_input_identity_and_no_resize_or_prediction_change(self):
        data=encoded('RGBA',(40,50,60,255));prediction={'image':{},'raw_grid':[[0]*9 for _ in range(9)]}
        p=Mock();p.recognize.return_value=(prediction,{})
        result,_=recognize_compatible(p,data)
        self.assertEqual(result['raw_grid'],[[0]*9 for _ in range(9)])
        self.assertEqual(result['image']['image_sha256'],hashlib.sha256(data).hexdigest())
        self.assertFalse(result['input_compatibility']['resized'])
        self.assertEqual(Image.open(BytesIO(p.recognize.call_args.args[0])).size,(12,10))
    def test_bad_image_message_and_retry_preserve_resident_worker(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from src import stage7_api as api,svm_memory_benchmark as safety
        from src.stage7_service import APIError
        worker=api.PersistentRecognition();worker.process=Mock();worker.process.pid=123;worker.process.is_alive.return_value=True
        process=worker.process;worker.connection=Mock();worker.connection.poll.return_value=True
        worker.connection.recv.side_effect=[('input_error',{'code':'actual_transparency','message':'Image contains transparent pixels.'}),('ok',({'status':'fixture'},{}))]
        with TemporaryDirectory() as d,patch.object(api,'ROOT',Path(d)),patch.object(safety,'system_sample',return_value={'available_bytes':4*1024**3,'commit_ratio':.2}),patch.object(safety,'process_sample',return_value=(100,200,False)):
            with self.assertRaises(APIError) as ex:worker(b'invalid')
            self.assertIn('transparent',str(ex.exception));self.assertIs(worker.process,process)
            self.assertEqual(worker(b'valid')[0]['status'],'fixture');self.assertFalse(worker._inflight.locked())
