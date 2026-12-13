"""Lossless canonical orientation in continuous pixel-edge coordinates."""
from hashlib import sha256
from io import BytesIO

import numpy as np
from PIL import Image, ImageOps

from src.input_compatibility import prepare_image

ANGLES = (0, 90, 180, 270)
TRANSPOSE = {90: Image.Transpose.ROTATE_270, 180: Image.Transpose.ROTATE_180,
             270: Image.Transpose.ROTATE_90}


def canonicalize(data, angle, *, preview=False):
    if type(angle) is not int or angle not in ANGLES:
        raise ValueError('Rotation must be 0, 90, 180, or 270 degrees clockwise')
    prepared, metadata = prepare_image(data)
    with Image.open(BytesIO(prepared)) as uploaded:
        width, height = uploaded.size
        exif = int(uploaded.getexif().get(274, 1))
        matrices = {
            1: [[1,0,0],[0,1,0],[0,0,1]], 2: [[-1,0,width],[0,1,0],[0,0,1]],
            3: [[-1,0,width],[0,-1,height],[0,0,1]], 4: [[1,0,0],[0,-1,height],[0,0,1]],
            5: [[0,1,0],[1,0,0],[0,0,1]], 6: [[0,-1,height],[1,0,0],[0,0,1]],
            7: [[0,-1,height],[-1,0,width],[0,0,1]], 8: [[0,1,0],[-1,0,width],[0,0,1]],
        }
        upright = ImageOps.exif_transpose(uploaded)
    width, height = upright.size
    rotation = {
        0: [[1,0,0],[0,1,0],[0,0,1]], 90: [[0,-1,height],[1,0,0],[0,0,1]],
        180: [[-1,0,width],[0,-1,height],[0,0,1]], 270: [[0,1,0],[-1,0,width],[0,0,1]],
    }
    oriented = upright.transpose(TRANSPOSE[angle]) if angle else upright
    if oriented is not upright:
        upright.close()
    if oriented.mode != 'RGB':
        rgb = oriented.convert('RGB')
        oriented.close()
        oriented = rgb
    with oriented:
        width, height = oriented.size
        metadata.update(exif_orientation=exif, manual_rotation_degrees=angle,
                        canonical_dimensions=[width,height],
                        raw_edge_to_canonical_edge_matrix=(np.asarray(rotation[angle]) @ matrices[exif]).tolist())
        if preview:
            oriented.thumbnail((768, 768), Image.Resampling.LANCZOS)
        # Clear inherited EXIF and other ancillary metadata before PNG encoding.
        oriented.info.clear()
        with BytesIO() as stream:
            oriented.save(stream, format='PNG')
            canonical = stream.getvalue()
    if not preview:
        metadata['pipeline_input_sha256'] = sha256(canonical).hexdigest()
    return canonical, metadata
