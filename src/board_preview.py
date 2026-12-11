"""Display-only board preview from recorded geometry; never an OCR input."""
from io import BytesIO
import numpy as np
import cv2
from PIL import Image
from src.geometry import edge_to_opencv_homography

def add_board_preview(result,assets):
    if result.get('status')!='review_required' or not result.get('extraction') or 'display.png' not in assets:return
    h=np.array(result['extraction']['forward_edge_matrix'],dtype=np.float64)
    if h.shape!=(3,3) or not np.isfinite(h).all():raise ValueError('Invalid recorded preview homography')
    # Existing canonical board edge[31,481] maps to display square[0,450].
    to_board=np.array([[1.,0.,-31.],[0.,1.,-31.],[0.,0.,1.]])@h
    with Image.open(BytesIO(assets['display.png'])) as im:rgb=np.array(im.convert('RGB'))
    view=cv2.warpPerspective(rgb,edge_to_opencv_homography(to_board),(450,450),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(255,255,255))
    stream=BytesIO();Image.fromarray(view).save(stream,format='PNG');assets['detected.png']=stream.getvalue()
    result['board_preview']={'asset':'detected.png','size':[450,450],'source':'original_display_pixels','purpose':'display_only_not_recognition','forward_edge_matrix':to_board.tolist()}
