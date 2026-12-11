"""Bounded file validation/opaque-alpha compatibility outside frozen recognition.

No resizing, denoising, compositing or model preprocessing is performed.
Already compatible files are passed through byte-for-byte.
"""
from io import BytesIO
import hashlib
import warnings
from PIL import Image, UnidentifiedImageError

VERSION = 'opaque-alpha-input-v1'
MAX_BYTES = 20 * 1024**2
MAX_PIXELS = 25_000_000

class ImageInputError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code

def prepare_image(data):
    if not data:
        raise ImageInputError('empty_image', 'The image file is empty.')
    if len(data) > MAX_BYTES:
        raise ImageInputError('image_too_large', 'Image exceeds the backend 20 MiB file limit.')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as im:
                if im.format not in ('JPEG', 'PNG', 'WEBP'):
                    raise ImageInputError('unsupported_image_format', 'Use a JPEG, PNG or WebP image.')
                if im.width * im.height > MAX_PIXELS:
                    raise ImageInputError('decoded_pixel_limit', 'Image exceeds 25 million decoded pixels; use a smaller export.')
                if getattr(im, 'n_frames', 1) != 1:
                    raise ImageInputError('animated_image', 'Animated images are unsupported; export a single still image.')
                orientation = int(im.getexif().get(274, 1))
                if orientation not in range(1, 9):
                    raise ImageInputError('invalid_orientation', 'Image has invalid EXIF orientation; export it again.')
                metadata = {'version': VERSION, 'original_sha256': hashlib.sha256(data).hexdigest(),
                    'original_format': im.format, 'actual_mime': Image.MIME.get(im.format),
                    'original_mode': im.mode, 'raw_dimensions': list(im.size),
                    'transformation': 'none', 'resized': False}
                im.load()  # Validate actual content before recognition, within pixel limit.
                if 'A' in im.getbands() or 'transparency' in im.info:
                    rgba = im.convert('RGBA')
                    if rgba.getchannel('A').getextrema() != (255, 255):
                        raise ImageInputError('actual_transparency', 'Image contains transparent pixels. Export an opaque RGB image; no background was guessed.')
                    rgb = rgba.convert('RGB')
                    stream = BytesIO()
                    exif = im.getexif().tobytes()
                    rgb.save(stream, format='PNG', exif=exif)
                    data = stream.getvalue()
                    if len(data) > MAX_BYTES:
                        raise ImageInputError('normalized_image_too_large', 'Opaque RGB export exceeds the 20 MiB backend limit.')
                    metadata['transformation'] = 'remove_fully_opaque_alpha_lossless_rgb'
                    metadata['alpha_extrema'] = [255, 255]
                metadata['pipeline_input_sha256'] = hashlib.sha256(data).hexdigest()
                return data, metadata
    except ImageInputError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as ex:
        raise ImageInputError('decoded_pixel_limit', 'Image exceeds safe decoded pixel limits.') from ex
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, EOFError) as ex:
        raise ImageInputError('corrupt_image', 'Image cannot be decoded completely; export a valid JPEG, PNG or WebP file.') from ex

def recognize_compatible(pipeline, data):
    prepared, metadata = prepare_image(data)
    result, assets = pipeline.recognize(prepared)
    result['input_compatibility'] = metadata
    # Keep uploaded-file identity separate from normalized recognition bytes.
    result['image']['image_sha256'] = metadata['original_sha256']
    result['image']['pipeline_input_sha256'] = metadata['pipeline_input_sha256']
    return result, assets
