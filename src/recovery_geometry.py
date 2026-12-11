"""Research-only image-based fallback. No labels, OCR or Solver input."""
import copy
import cv2
import numpy as np
from src import grid_detection as g
from src.geometry import transform_edge_points

VERSION='dual-photometry-grid-fallback-v1'
CONFIG={'version':VERSION,'clahe':{'clipLimit':2.,'tileGridSize':[8,8]},
 'background':{'sigma_min':9.,'sigma_fraction_min_side':.02,'denominator_floor':16.,'scale':255.},
 'working_max_side':1536,'consensus_iou_min':.95,'consensus_max_corner_canonical_px':5.,
 'primary_detected':'return untouched','primary_ambiguous':'do not promote',
 'acceptance':'both fallback arms detected + agreement; unchanged GridConfig',
 'crop_source':'original display RGB; never enhanced pixels','orientation':'not estimated'}

def photometry(gray,arm):
    if gray.dtype!=np.uint8 or gray.ndim!=2:raise ValueError('Expected grayscale uint8')
    if arm=='clahe':return cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8)).apply(gray)
    if arm=='background':
        sigma=max(9.,.02*min(gray.shape));x=gray.astype(np.float32)
        bg=cv2.GaussianBlur(x,(0,0),sigmaX=sigma,sigmaY=sigma,borderType=cv2.BORDER_REFLECT_101)
        return np.rint(np.clip(x/np.maximum(bg,16.)*255.,0,255)).astype(np.uint8)
    raise ValueError('Unknown photometry arm')

def fallback(rgb,primary):
    """Caller may reuse a hash-validated baseline result for this exact input only."""
    primary=copy.deepcopy(primary)
    result={'candidate_version':VERSION,'status':primary['status'],'selected':primary,'arms':{},'fallback_used':False}
    if primary['status'] in ('detected','ambiguous','invalid_input','invalid_geometry') or primary.get('reason')=='multiple_supported_grids':return result
    h,w=rgb.shape[:2];scale=min(1.,1536/max(h,w));dh,dw=max(1,round(h*scale)),max(1,round(w*scale))
    from PIL import Image
    gray=np.array(Image.fromarray(rgb).convert('L'))
    small=cv2.resize(gray,(dw,dh),interpolation=cv2.INTER_AREA) if scale<1 else gray
    for arm in ('clahe','background'):
        enhanced=photometry(small,arm);r=g.detect_grid(np.repeat(enhanced[:,:,None],3,axis=2))
        if r['status']=='detected':r['board_corners_edge_xy']=(np.array(r['board_corners_edge_xy'])/[dw/w,dh/h]).tolist()
        # Every public corner remains in original-display pixels, including previews.
        for candidate in r.get('candidates',[]):
            candidate['board_corners_edge_xy']=(np.array(candidate['board_corners_edge_xy'])/[dw/w,dh/h]).tolist()
        r['enhancement_working_dimensions']=[dw,dh]
        r['display_dimensions']=[w,h]
        r['coordinate_convention']='original display-oriented continuous pixel edges'
        r['enhancement_scale_xy']=[dw/w,dh/h]
        result['arms'][arm]=r
    aa,bb=[result['arms'][k] for k in ('clahe','background')]
    result['fallback_used']=True
    if aa['status']=='detected' and bb['status']=='detected':
        qa,qb=np.array(aa['board_corners_edge_xy'],np.float32),np.array(bb['board_corners_edge_xy'],np.float32)
        dst=np.array([[0,0],[450,0],[450,450],[0,450]],np.float32)
        hom=cv2.getPerspectiveTransform(qa,dst);err=float(np.linalg.norm(transform_edge_points(hom,qb)-dst,axis=1).max());overlap=g.iou(qa,qb)
        result['agreement']={'iou':overlap,'max_corner_canonical_px':err}
        if overlap>=.95 and err<=5.:
            result.update(status='detected',selected=aa,selection='fixed CLAHE quad after dual-arm consensus')
            return result
    result.update(status='ambiguous' if any(r['status']=='ambiguous' for r in (aa,bb)) else 'uncertain',
                  selected=None,selection='fallback unresolved; no extraction')
    return result

def detect(rgb):
    return fallback(rgb,g.detect_grid(rgb))
