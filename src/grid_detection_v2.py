"""CPU-only, image-only Sudoku lattice baseline. No reference/OCR/solver input."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from io import BytesIO
import hashlib
import time

import cv2
import numpy as np
from PIL import Image, ImageOps

from src.geometry import edge_to_opencv_homography, transform_edge_points
from src.recognition_crops import rectify_gray42

VERSION = 'opencv-grid-valid-dedup-v2'
TARGET = np.array([[31, 31], [481, 31], [481, 481], [31, 481]], np.float32)


@dataclass(frozen=True)
class GridConfig:
    max_side: int = 1536
    min_area_fraction: float = .03
    max_area_fraction: float = .95
    min_side: float = 90
    max_candidates: int = 32
    line_occupancy: float = .45
    crossing_support: float = .60
    max_line_residual: float = 4.
    ambiguity_gap: float = .08


def decode_image(data: bytes) -> tuple[np.ndarray, dict]:
    with Image.open(BytesIO(data)) as im:
        raw_size = list(im.size)
        orientation = int(im.getexif().get(274, 1))
        if orientation not in range(1, 9):
            raise ValueError('invalid EXIF orientation')
        if 'A' in im.getbands() or 'transparency' in im.info:
            raise ValueError('alpha/compositing policy is not approved')
        rgb = np.array(ImageOps.exif_transpose(im).convert('RGB'))
    width,height=raw_size
    matrices={1:[[1,0,0],[0,1,0],[0,0,1]],2:[[-1,0,width],[0,1,0],[0,0,1]],
              3:[[-1,0,width],[0,-1,height],[0,0,1]],4:[[1,0,0],[0,-1,height],[0,0,1]],
              5:[[0,1,0],[1,0,0],[0,0,1]],6:[[0,-1,height],[1,0,0],[0,0,1]],
              7:[[0,-1,height],[-1,0,width],[0,0,1]],8:[[0,1,0],[-1,0,width],[0,0,1]]}
    return rgb, {'image_sha256': hashlib.sha256(data).hexdigest(),
                 'raw_dimensions': raw_size, 'exif_orientation': orientation,
                 'display_dimensions': [rgb.shape[1], rgb.shape[0]],
                 'raw_edge_to_display_edge_matrix':matrices[orientation],
                 'orientation_policy': 'Pillow EXIF transpose exactly once'}


def order_quad(points: np.ndarray) -> np.ndarray:
    q = np.asarray(points, np.float64).reshape(4, 2)
    if not np.isfinite(q).all():
        raise ValueError('nonfinite corners')
    angle = np.arctan2(q[:, 1] - q[:, 1].mean(), q[:, 0] - q[:, 0].mean())
    q = q[np.argsort(angle, kind='stable')]
    q = np.roll(q, -int(np.argmin(q.sum(1))), axis=0)
    edges = np.roll(q, -1, axis=0) - q
    cross = edges[:, 0] * np.roll(edges, -1, axis=0)[:, 1] - edges[:, 1] * np.roll(edges, -1, axis=0)[:, 0]
    if np.any(cross <= 1e-7):
        raise ValueError('corners must form a convex TL/TR/BR/BL quad')
    return q


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    intersection, _ = cv2.intersectConvexConvex(a, b)
    union = cv2.contourArea(a) + cv2.contourArea(b) - intersection
    return float(intersection / union) if union > 0 else 0.


def grid_evidence(ink: np.ndarray, q: np.ndarray, cfg: GridConfig) -> dict:
    dst = np.array([[0, 0], [450, 0], [450, 450], [0, 450]], np.float32)
    h = cv2.getPerspectiveTransform(q.astype(np.float32), dst)
    preview = cv2.warpPerspective(ink, h, (450, 450), flags=cv2.INTER_NEAREST)
    profiles = [np.mean(preview[23:427] > 0, axis=0), np.mean(preview[:, 23:427] > 0, axis=1)]
    axes = []
    for profile in profiles:
        positions, support, residuals, occupancy = [], [], [], []
        for k in range(10):
            expected = k * 50
            radius = 5 if k in (0, 9) else 7
            lo, hi = max(0, expected-radius), min(450, expected+radius+1)
            pos = lo + int(np.argmax(profile[lo:hi]))
            value = float(profile[pos]); ok = value >= cfg.line_occupancy
            positions.append(pos); support.append(ok); occupancy.append(value)
            if ok:
                residuals.append(abs(pos-expected))
        axes.append({'positions': positions, 'support': support, 'occupancy': occupancy,
                     'median_residual': float(np.median(residuals)) if residuals else 999.})
    crossings = []
    for x in axes[0]['positions'][1:9]:
        for y in axes[1]['positions'][1:9]:
            crossings.append(bool(np.mean(preview[max(0,y-2):y+3,max(0,x-2):x+3] > 0) >= .25))
    border_support = sum(sum(a['support'][j] for j in (0, 9)) for a in axes)
    valid = (all(sum(a['support']) >= 8 and sum(a['support'][1:9]) >= 6 and
                 a['median_residual'] <= cfg.max_line_residual for a in axes)
             and border_support >= 3 and np.mean(crossings) >= cfg.crossing_support)
    return {'valid': bool(valid), 'axes': axes, 'border_support': border_support,
            'crossing_support': float(np.mean(crossings)),
            'score': float(np.mean([np.mean(a['occupancy']) for a in axes]))}


def _axis_lattices(values: list[float]) -> list[tuple[float, float]]:
    clusters: list[list[float]] = []
    for v in sorted(values):
        if clusters and v - np.mean(clusters[-1]) < 5:
            clusters[-1].append(v)
        else:
            clusters.append([v])
    v = np.array([np.mean(c) for c in clusters])
    if len(v) < 8 or len(v) > 24:
        return []
    pitch = float(np.median(np.diff(v)))
    if pitch < 10:
        return []
    result = []
    # Bounded proposals: at most one missing boundary pitch at either start.
    for offset in (0, 1):
        start = v[0] - offset * pitch
        positions = start + np.arange(10) * pitch
        seen = np.min(abs(positions[:, None]-v[None, :]), axis=1) < .12*pitch
        if seen.sum() >= 8 and seen[1:9].sum() >= 6 and (seen[0] or seen[9]):
            result.append((float(start), float(start+9*pitch)))
    return result


def line_candidates(ink: np.ndarray) -> list[np.ndarray]:
    height, width = ink.shape; size = min(height, width)
    lines = cv2.HoughLinesP(ink, 1, np.pi/180, threshold=40,
                            minLineLength=int(.20*size), maxLineGap=int(.04*size))
    if lines is None:
        return []
    xs, ys = [], []
    for x1,y1,x2,y2 in lines.reshape(-1,4):
        dx,dy = int(x2-x1),int(y2-y1)
        if abs(dy) <= abs(dx)*np.tan(np.deg2rad(20)):
            ys.append((int(y1)+int(y2))/2)
        elif abs(dx) <= abs(dy)*np.tan(np.deg2rad(20)):
            xs.append((int(x1)+int(x2))/2)
    return [np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]],float)
            for x0,x1 in _axis_lattices(xs) for y0,y1 in _axis_lattices(ys)]


def detect_grid(rgb: np.ndarray, cfg: GridConfig = GridConfig()) -> dict:
    start = time.perf_counter()
    result = {'schema_name': 'sudoku-grid-detection', 'schema_version': 1,
              'algorithm': VERSION, 'config': asdict(cfg), 'mode': 'automatic',
              'coordinate_convention': 'display-oriented continuous pixel edges',
              'status': 'not_found', 'reason': 'insufficient_grid_evidence',
              'semantic_digit_orientation': 'not_estimated; upright capture required'}
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 40:
        return {**result, 'status': 'invalid_input', 'reason': 'expected RGB uint8 image >=40px'}
    height,width = rgb.shape[:2]
    scale = min(1., cfg.max_side/max(height,width))
    dw,dh = max(1,round(width*scale)),max(1,round(height*scale))
    gray = np.array(Image.fromarray(rgb).convert('L'))
    small = cv2.resize(gray,(dw,dh),interpolation=cv2.INTER_AREA) if scale < 1 else gray
    ink = cv2.adaptiveThreshold(cv2.GaussianBlur(small,(5,5),0),255,
                               cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,31,7)
    contour_ink = cv2.morphologyEx(ink,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    contours,_ = cv2.findContours(contour_ink,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    proposals = []
    for contour in contours:
        approx = cv2.approxPolyDP(contour,.02*cv2.arcLength(contour,True),True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            proposals.append(('contour',order_quad(approx.reshape(4,2))))
    # Stable geometric ordering before fixed candidate cap, independent of references.
    proposals = sorted(proposals,key=lambda v:(-cv2.contourArea(v[1].astype(np.float32)),tuple(v[1].flat)))
    candidates = [];checked = [];accepted = [];overflow = False
    def inspect(proposals):
        nonlocal overflow
        for method,q in proposals:
            area = cv2.contourArea(q.astype(np.float32))/(dw*dh)
            if not cfg.min_area_fraction <= area <= cfg.max_area_fraction:
                continue
            if np.linalg.norm(np.roll(q,-1,axis=0)-q,axis=1).min() < cfg.min_side:
                continue
            if np.any(q < 0) or np.any(q[:,0] > dw-1) or np.any(q[:,1] > dh-1):
                continue
            if any(iou(q,old) > .85 for old in accepted):
                continue
            if len(checked) >= cfg.max_candidates:
                overflow = True;break
            checked.append(q)
            evidence = grid_evidence(ink,q,cfg)
            if evidence['valid']:
                accepted.append(q)
                edges = (q+.5)/np.array([dw/width,dh/height])
                touches_frame = bool(q.min() <= 1 or (q[:,0] >= dw-2).any() or (q[:,1] >= dh-2).any())
                candidates.append({'board_corners_edge_xy': edges.tolist(),'method': method,
                                   'touches_frame': touches_frame,'evidence': evidence})
    inspect(proposals)
    if not candidates:
        inspect([('line_lattice',q) for q in line_candidates(ink)])
    candidates.sort(key=lambda c:(-c['evidence']['score'],tuple(np.array(c['board_corners_edge_xy']).flat)))
    result.update({'display_dimensions':[width,height],'detection_dimensions':[dw,dh],
                   'resize_scale_xy':[dw/width,dh/height],'candidates':candidates,
                   'checked_candidates':len(checked),'candidate_cap_exceeded':overflow})
    if candidates:
        best = candidates[0]
        if len(candidates)>1:
            gap = best['evidence']['score']-candidates[1]['evidence']['score']
            result.update(status='ambiguous' if gap<=cfg.ambiguity_gap else 'uncertain',reason='multiple_supported_grids')
        elif overflow or best['touches_frame'] or best['method']=='line_lattice' or best['evidence']['border_support']<4:
            result.update(status='uncertain',reason='border_inferred_frame_touch_or_candidate_cap')
        else:
            result.update(status='detected',reason='single_supported_bounded_grid',
                          board_corners_edge_xy=best['board_corners_edge_xy'])
    elif overflow:
        result.update(status='uncertain',reason='candidate_cap_exceeded')
    result['detection_seconds'] = time.perf_counter()-start
    return result


def extract_cells(rgb: np.ndarray, corners: np.ndarray) -> tuple[np.ndarray, dict]:
    """Shared geometry only; caller must distinguish automatic from assisted input."""
    q = order_quad(corners)
    height,width = rgb.shape[:2]
    if (q < 0).any() or (q[:,0] > width).any() or (q[:,1] > height).any():
        raise ValueError('board outside source image')
    h = cv2.getPerspectiveTransform(q.astype(np.float32),TARGET)
    inv = np.linalg.inv(h)
    if not np.allclose(transform_edge_points(h,q),TARGET,atol=1e-4,rtol=0):
        raise ValueError('homography corner residual')
    gray = np.array(Image.fromarray(rgb).convert('L'));crops=[];cells=[]
    for i in range(81):
        row,col = divmod(i,9);left,top = 31+50*col,31+50*row
        cell = np.array([[left,top],[left+50,top],[left+50,top+50],[left,top+50]],float)
        inner = np.array([[left+4,top+4],[left+46,top+4],[left+46,top+46],[left+4,top+46]],float)
        quad = transform_edge_points(inv,inner)
        crops.append(rectify_gray42(gray,quad))
        cells.append({'index':i,'row':row+1,'column':col+1,
                      'source_cell_quad':transform_edge_points(inv,cell).tolist(),
                      'source_crop_quad':quad.tolist(),'canonical_crop_bounds_half_open':[left+4,top+4,left+46,top+46]})
    return np.stack(crops), {'schema_name':'sudoku-grid-extraction','schema_version':1,
                            'crop_policy':'inner-cell-crop-v2','inset_px':4,'output_shape':[81,42,42],
                            'polygon_order':['TL','TR','BR','BL'],'forward_edge_matrix':h.tolist(),
                            'inverse_edge_matrix':inv.tolist(),'cells':cells}
