"""Stage 6.1 image-only CLI and separately joined real-development evaluator."""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, __version__ as PILLOW_VERSION

from src import stage5d_evaluation as io
from src.geometry import edge_to_opencv_homography, transform_edge_points
from src.grid_detection import VERSION, decode_image, detect_grid, extract_cells, TARGET
from src.preprocessing_experiment import digest, pinned_json

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/stage6-1-development-v1'


def process_image(data: bytes) -> tuple[dict, np.ndarray | None, dict | None, np.ndarray | None]:
    """Public automatic entry point: ONLY image bytes, no evaluator references."""
    try:
        rgb,metadata=decode_image(data)
    except (ValueError,OSError,SyntaxError) as exc:
        return {'status':'invalid_input','reason':str(exc),'image_sha256':hashlib.sha256(data).hexdigest()},None,None,None
    detection={**detect_grid(rgb),**metadata};crops=None;geometry=None
    if detection['status']=='detected':
        try:
            crops,geometry=extract_cells(rgb,np.array(detection['board_corners_edge_xy']))
        except (ValueError,np.linalg.LinAlgError,cv2.error) as exc:
            detection.update(status='invalid_geometry',reason=str(exc))
    return detection,crops,geometry,rgb


def save_outputs(folder: Path,data: bytes) -> dict:
    folder.mkdir(parents=True,exist_ok=True)
    detection,crops,geometry,rgb=process_image(data)
    files={}
    if rgb is not None:
        image=Image.fromarray(rgb);image.thumbnail((900,900));draw=ImageDraw.Draw(image)
        sx,sy=image.width/rgb.shape[1],image.height/rgb.shape[0]
        for candidate in detection.get('candidates',[]):
            points=[(x*sx,y*sy) for x,y in candidate['board_corners_edge_xy']]
            draw.line(points+[points[0]],fill=(255,0,0),width=3)
        image.save(folder/'detected-preview.png');files['detected-preview.png']=digest(folder/'detected-preview.png')
    if crops is not None:
        # Only safe detected outputs are extracted. No fabricated crops on failure.
        path=folder/'crops.npy';np.save(path,crops,allow_pickle=False);files[path.name]=digest(path)
        tiles=Image.new('L',(9*46,9*46),255)
        for i,crop in enumerate(crops):tiles.paste(Image.fromarray(crop),(i%9*46,i//9*46))
        tiles.save(folder/'cells.png');files['cells.png']=digest(folder/'cells.png')
        h=np.array(geometry['forward_edge_matrix'])
        preview=cv2.warpPerspective(rgb,edge_to_opencv_homography(h),(512,512),flags=cv2.INTER_LINEAR,borderValue=(255,255,255))
        Image.fromarray(preview).save(folder/'rectified-preview.png');files['rectified-preview.png']=digest(folder/'rectified-preview.png')
    record={'detection':detection,'geometry':geometry,'files_sha256':files,'recognition_executed':False,
            'versions':{'opencv':cv2.__version__,'numpy':np.__version__,'pillow':PILLOW_VERSION},
            'implementation_sha256':{rel:digest(ROOT/rel) for rel in ('src/grid_detection.py',
                 'src/grid_diagnostics.py','src/geometry.py','src/recognition_crops.py')}}
    io.atomic(folder/'result.json',record);return record


def _evaluate_real():
    """Owner-run evaluation; reference join takes place AFTER image-only detection."""
    import psutil
    cv2.setNumThreads(2)
    frozen=io.verify_freeze()
    source_pins={rel:digest(ROOT/rel) for rel in ('src/grid_detection.py','src/grid_diagnostics.py',
                 'src/geometry.py','src/recognition_crops.py','docs/stage-6-1-baseline-spec.md')}
    identity={'algorithm':VERSION,'source_hashes':source_pins,'real_freeze_sha256':io.PINS['freeze'],
              'opencv':cv2.__version__,'numpy':np.__version__,'pillow':PILLOW_VERSION,'threads':2}
    OUT.mkdir(parents=True,exist_ok=True);pinned_json(OUT/'identity.json',identity)
    process=psutil.Process();start=time.perf_counter();peak=process.memory_info().rss;records=[]
    for annotation in sorted(io.REAL.joinpath('annotations').glob('*.json')):
        reference=io.read(annotation);slot=reference['slot'];folder=OUT/slot;summary=folder/'evaluation.json'
        if summary.exists():
            r=io.read(summary)
            if r['identity']!=identity or r['reference_sha256']!=digest(annotation):raise ValueError('resume mismatch')
            for relative,checksum in r['artifact_hashes'].items():io.check(folder/relative,checksum)
            records.append(r);continue
        original=ROOT/reference['original_path'];io.check(original,reference['original_sha256'])
        # No reference/corners passed through automatic processing API.
        t=time.perf_counter();result=save_outputs(folder,original.read_bytes());wall=time.perf_counter()-t
        detection=result['detection'];metrics={}
        if detection['status']=='detected':
            predicted=np.array(detection['board_corners_edge_xy']);truth=np.array(reference['board_corners_display_edge_xy'])
            # Reference target here is 0..450, not the renderer canvas with 31px margin.
            h=np.array(reference['source_display_edge_to_board_edge_matrix'])
            expected=transform_edge_points(h,truth);actual=transform_edge_points(h,predicted)
            residual=np.linalg.norm(actual-expected,axis=1)
            from src.grid_detection import iou
            metrics={'corner_mean_canonical_px':float(residual.mean()),'corner_max_canonical_px':float(residual.max()),
                     'corner_mean_cell_fraction':float(residual.mean()/50),'board_iou':iou(predicted,truth),
                     'max_corner_within_px':{str(t):bool(residual.max()<=t) for t in (1,2,4)},
                     'crop_count':81,'reference_geometry':'manual outer corners; interior nodes are derived, not independent truth'}
        hashes={**result['files_sha256'],'result.json':digest(folder/'result.json')}
        r={'identity':identity,'slot':slot,'puzzle_id':reference['puzzle_id'],
           'reference_sha256':digest(annotation),'status':detection['status'],
           'reason':detection['reason'],'metrics':metrics,'wall_seconds':wall,
           'artifact_hashes':hashes,'recognition_executed':False}
        io.atomic(summary,r);records.append(r);peak=max(peak,process.memory_info().rss)
        print(f'{slot}: {r["status"]}; {len(records)}/18',flush=True)
    if len(records)!=18:raise ValueError('expected 18 development photos')
    from collections import Counter
    io.atomic(OUT/'summary.json',{'status':'DEVELOPMENT_EVALUATION_COMPLETE_NOT_ACCEPTANCE',
              'identity':identity,'images':18,'puzzle_clusters':6,'statuses':dict(Counter(r['status'] for r in records)),
              'wall_seconds_this_session':time.perf_counter()-start,'sampled_after_image_rss_bytes':peak,
              'recognition_executed':False,'records':records})
    print('COMPLETE grid-development 18')


def evaluate_real():
    import psutil
    import threading
    OUT.mkdir(parents=True,exist_ok=True)
    process=psutil.Process();cpu0=process.cpu_times();start=time.perf_counter();samples=[];stop=threading.Event()
    def sample():
        while not stop.is_set():
            samples.append(process.memory_info().rss);stop.wait(.1)
    worker=threading.Thread(target=sample,daemon=True);worker.start();status='FAILED';error=None
    try:
        _evaluate_real();status='COMPLETE'
    except BaseException as exc:
        error=type(exc).__name__+': '+str(exc);raise
    finally:
        stop.set();worker.join();cpu1=process.cpu_times()
        io.atomic(OUT/f'resources-session-{time.time_ns()}.json',
                  {'status':status,'error':error,'wall_seconds':time.perf_counter()-start,
                   'cpu_seconds':cpu1.user+cpu1.system-cpu0.user-cpu0.system,
                   'sampled_peak_process_rss_bytes':max(samples,default=process.memory_info().rss),
                   'sampling_seconds':.1,'scope':'current process; excludes OS and other programs'})


def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='action',required=True)
    d=sub.add_parser('detect');d.add_argument('--image',type=Path,required=True);d.add_argument('--output',type=Path,required=True)
    e=sub.add_parser('evaluate-real');e.add_argument('--authorized-local-run',action='store_true')
    args=p.parse_args()
    if args.action=='evaluate-real':
        if not args.authorized_local_run:p.error('owner local execution flag required')
        evaluate_real()
    else:
        # Generic CLI never overwrites a nonempty destination or accesses protected Test/iCoSys trees.
        source=args.image.resolve();parts={part.lower() for part in source.parts}
        if 'test' in parts or any('icosys' in part for part in parts):p.error('protected input path')
        destination=args.output.resolve();artifact_root=(ROOT/'artifacts').resolve()
        relative_parts=destination.relative_to(artifact_root).parts if destination.is_relative_to(artifact_root) else ()
        if not relative_parts or not relative_parts[0].startswith('stage6-'):
            p.error('output must be an isolated artifacts/stage6-* directory')
        if args.output.exists() and any(args.output.iterdir()):p.error('output must be new/empty')
        cv2.setNumThreads(2);result=save_outputs(args.output,source.read_bytes());print(result['detection']['status'])


if __name__=='__main__':main()
