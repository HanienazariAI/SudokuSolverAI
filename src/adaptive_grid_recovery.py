"""Conservative recovery from an enclosed grid with observed internal lines."""
import cv2
import numpy as np

from src.crop_policy import canonical_crop_quad
from src.geometry import edge_to_opencv_homography, transform_edge_points
from src.grid_detection_v2 import GridConfig, extract_cells, iou, order_quad, rectify_gray42

# Thresholds are in the outer-normalized frame, not image pixels.
SIZE = 471
EDGE = np.array([[10, 10], [460, 10], [460, 460], [10, 460]], dtype=np.float64)
CELL = np.array([[0, 0], [50, 0], [50, 50], [0, 50]], dtype=np.float64)
MIN_OCCUPANCY = .62
MIN_CROSSINGS = 90
MAX_GLOBAL_RMS = 2.
MAX_PROPOSALS = 16


def _lines(mask, vertical):
    opening = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                               np.ones((105, 1) if vertical else (1, 105), np.uint8))
    central = opening[25:446] if vertical else opening[:, 25:446]
    support = (central > 0).mean(axis=0 if vertical else 1)
    indices = np.flatnonzero(support >= MIN_OCCUPANCY)
    bands = np.split(indices, np.where(np.diff(indices) != 1)[0] + 1)
    if len(bands) != 10 or any(not 1 <= len(band) <= 14 for band in bands):
        return None
    positions = np.array([np.average(band, weights=support[band]) for band in bands])
    if (abs(positions[0] - 10) > 8 or abs(positions[-1] - 460) > 8
            or not np.all((np.diff(positions) >= 34) & (np.diff(positions) <= 66))):
        return None
    return positions, [float(support[band].max()) for band in bands]


def _crossings(mask, xs, ys):
    # Require ink on both arms of the observed intersection and at its center.
    hits = np.zeros((10, 10), dtype=bool)
    for row, y in enumerate(np.rint(ys).astype(int)):
        for col, x in enumerate(np.rint(xs).astype(int)):
            hits[row, col] = (mask[y-1:y+2, x-1:x+2].any()
                              and np.count_nonzero(mask[y-2:y+3, max(0, x-6):x+7]) >= 10
                              and np.count_nonzero(mask[max(0, y-6):y+7, x-2:x+3]) >= 10)
    return hits


def _observed_grid(ink, quad, scale, dimensions):
    outer = cv2.getPerspectiveTransform(quad.astype('float32'), EDGE.astype('float32'))
    mask = cv2.warpPerspective(ink, outer, (SIZE, SIZE), flags=cv2.INTER_NEAREST)
    columns, rows = _lines(mask, True), _lines(mask, False)
    if columns is None or rows is None:
        return None
    xs, x_strength = columns
    ys, y_strength = rows
    hits = _crossings(mask, xs, ys)
    if (hits.sum() < MIN_CROSSINGS or min(hits.sum(0).min(), hits.sum(1).min()) < 8
            or not hits[np.ix_([0,9],[0,9])].all()
            or min(x_strength[0],x_strength[-1],y_strength[0],y_strength[-1]) < .8):
        return None
    observed = np.stack(np.meshgrid(xs, ys), axis=-1)
    points = (transform_edge_points(np.linalg.inv(outer), observed.reshape(-1, 2)) + .5) / scale
    if not np.isfinite(points).all() or (points <= 1).any() or (points >= dimensions - 1).any():
        return None
    reference = np.stack(np.meshgrid(np.arange(10)*50 + 31, np.arange(10)*50 + 31), axis=-1)
    global_fit, _ = cv2.findHomography(points, reference.reshape(-1, 2), 0)
    if global_fit is None or not np.isfinite(global_fit).all():
        return None
    residual = transform_edge_points(global_fit, points) - reference.reshape(-1, 2)
    rms = float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))
    grid = points.reshape(10, 10, 2)
    quads = np.stack((grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]), axis=2)
    edges = np.roll(quads, -1, axis=2) - quads
    cross = edges[..., 0]*np.roll(edges[..., 1], -1, axis=2) - edges[..., 1]*np.roll(edges[..., 0], -1, axis=2)
    if (cross <= 4).any():
        return None
    corners = grid[[0, 0, 9, 9], [0, 9, 9, 0]]
    route = 'observed_local_grid'
    if rms <= MAX_GLOBAL_RMS:
        corners = transform_edge_points(np.linalg.inv(global_fit),
                                        np.array([[31,31],[481,31],[481,481],[31,481]]))
        if (corners <= 1).any() or (corners >= dimensions - 1).any():
            return None
        route = 'observed_global_grid'
    return {'path': route, 'grid_edge_xy': grid.tolist(), 'corners': corners.tolist(),
            'global_fit_rms_px': rms, 'crossings_supported': int(hits.sum()),
            'crossings': hits.tolist(), 'vertical_support': x_strength,
            'horizontal_support': y_strength}


def recover(rgb, primary):
    if primary['status'] != 'not_found' or primary.get('candidate_cap_exceeded'):
        return primary
    height, width = rgb.shape[:2]
    cfg = GridConfig()
    ratio = min(1., cfg.max_side / max(height, width))
    # Bound the extra full-resolution allocation to a single grayscale array.
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (round(width*ratio), round(height*ratio)),
                       interpolation=cv2.INTER_AREA) if ratio < 1 else gray
    h, w = small.shape
    scale = np.array([w/width, h/height])
    ink = cv2.adaptiveThreshold(cv2.GaussianBlur(small, (5,5), 0), 255,
                               cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 7)
    contours, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    proposals = []
    for contour in contours:
        area = cv2.contourArea(contour) / (w*h)
        if not cfg.min_area_fraction <= area <= cfg.max_area_fraction:
            continue
        approx = cv2.approxPolyDP(contour, .02*cv2.arcLength(contour, True), True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        quad = order_quad(approx)
        if (quad <= 1).any() or (quad >= [w-2,h-2]).any():
            continue
        if np.linalg.norm(np.roll(quad,-1,axis=0)-quad,axis=1).min() >= cfg.min_side:
            proposals.append(quad)
    diagnostics = {'trigger': primary['reason'], 'primary_status': primary['status'],
                   'proposals': len(proposals), 'status': 'rejected'}
    result = dict(primary, geometry_path='standard', recovery=diagnostics)
    if len(proposals) > MAX_PROPOSALS:
        diagnostics['reason'] = 'proposal_cap'
        return result
    accepted = []
    for quad in proposals:
        try:
            candidate = _observed_grid(ink, quad, scale, np.array([width,height]))
        except (ValueError, np.linalg.LinAlgError, cv2.error):
            continue
        if candidate and not any(iou(quad, old) > .85 for old, _ in accepted):
            accepted.append((quad, candidate))
    diagnostics['supported_grids'] = len(accepted)
    if len(accepted) != 1:
        diagnostics['reason'] = 'multiple_observed_grids' if accepted else 'insufficient_observed_lines_or_crossings'
        if accepted:
            result.update(status='ambiguous', reason='multiple_observed_grids')
        return result
    _, candidate = accepted[0]
    diagnostics.update(candidate, status='accepted')
    return dict(result, status='detected', reason='single_observed_grid',
                geometry_path=candidate['path'], board_corners_edge_xy=candidate['corners'])


def extract_observed(rgb, detection):
    if detection['geometry_path'] != 'observed_local_grid':
        return extract_cells(rgb, np.asarray(detection['board_corners_edge_xy']))
    grid = np.asarray(detection['recovery']['grid_edge_xy'])
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    crops, cells = [], []
    for index in range(81):
        row, col = divmod(index, 9)
        quad = grid[[row, row, row+1, row+1], [col, col+1, col+1, col]]
        to_source = cv2.getPerspectiveTransform(CELL.astype('float32'), quad.astype('float32'))
        inner = np.asarray(canonical_crop_quad(row+1, col+1))
        local = inner - [31+50*col,31+50*row]
        crop_quad = transform_edge_points(to_source, local)
        crops.append(rectify_gray42(gray, crop_quad))
        cells.append({'index': index, 'row': row+1, 'column': col+1,
                      'source_cell_quad': quad.tolist(), 'source_crop_quad': crop_quad.tolist(),
                      'canonical_crop_bounds_half_open': inner[[0,2]].ravel().tolist()})
    return np.stack(crops), {'schema_name':'sudoku-grid-extraction','schema_version':1,
                            'crop_policy':'inner-cell-crop-v2','inset_px':4,'output_shape':[81,42,42],
                            'polygon_order':['TL','TR','BR','BL'],'geometry_path':'observed_local_grid',
                            'cells':cells}


def local_preview(rgb, cells):
    if len(cells) != 81:
        raise ValueError('Local preview requires all 81 cells')
    board = np.empty((450,450,3), dtype=np.uint8)
    for index, cell in enumerate(cells):
        if cell['index'] != index:
            raise ValueError('Local preview requires row-major cells')
        row, col = divmod(index,9)
        quad = np.asarray(cell['source_cell_quad'], dtype=np.float32)
        matrix = cv2.getPerspectiveTransform(quad, CELL.astype('float32'))
        board[row*50:(row+1)*50,col*50:(col+1)*50] = cv2.warpPerspective(
            rgb, edge_to_opencv_homography(matrix), (50,50), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=(255,255,255))
    return board
