"""Derived manual real-photo reference preparation; no recognition models."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import cv2
import numpy as np
from PIL import Image, ImageOps, ImageDraw
from src.geometry import edge_to_opencv_homography, transform_edge_points
from src.recognition_crops import rectify_gray42

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/stage5d-real-reference-v1'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save_json(p,data): p.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def run():
    if (ROOT/'metadata/manifests/stage5d-real-freeze-v1.json').exists():
        raise RuntimeError('Accepted real reference v1 is frozen; create a separately approved version')
    cv2.setNumThreads(1)
    intake=json.loads((ROOT/'artifacts/stage5d-real-intake-v1/intake-manifest.json').read_text())['photos']
    lookup={Path(p['planned_filename']).stem:p for p in intake}
    observations=OUT/'manual-observations.json'
    records=json.loads(observations.read_text())['records']
    assert len(records)==18 and len({r['slot'] for r in records})==18
    for name in ('annotations','rectified','crops','qa'): (OUT/name).mkdir(exist_ok=True)
    counts=Counter();unique={};results=[];errors=[];max_roundtrip=0
    for rec in records:
        slot=rec['slot']; p=lookup[slot]; src=ROOT/p['relative_original_path']
        if sha(src)!=p['image_sha256']: raise ValueError('Original hash mismatch: '+slot)
        rgb=ImageOps.exif_transpose(Image.open(src)).convert('RGB'); gray=np.asarray(rgb.convert('L'))
        q=np.array(rec['corners_edge_xy'],np.float64)
        if q.shape!=(4,2) or not np.isfinite(q).all(): raise ValueError('Invalid corners')
        edges=np.roll(q,-1,axis=0)-q
        cross=edges[:,0]*np.roll(edges,-1,axis=0)[:,1]-edges[:,1]*np.roll(edges,-1,axis=0)[:,0]
        if np.any(cross<=0) or np.any(q<0) or np.any(q[:,0]>rgb.width) or np.any(q[:,1]>rgb.height): raise ValueError('Invalid winding/bounds: '+slot)
        target=np.array([[0,0],[450,0],[450,450],[0,450]],np.float32)
        H=cv2.getPerspectiveTransform(q.astype(np.float32),target); inv=np.linalg.inv(H)
        roundtrip=float(np.max(np.abs(transform_edge_points(inv,transform_edge_points(H,q))-q)))
        max_roundtrip=max(max_roundtrip,roundtrip)
        puzzle=''.join(rec['transcribed_rows'])
        assert len(puzzle)==81 and set(puzzle)<=set('0123456789')
        mismatches=[{'row':i//9+1,'column':i%9+1,'transcribed':a,'reference':b} for i,(a,b) in enumerate(zip(puzzle,p['puzzle_expected_from_manifest'])) if a!=b]
        errors.extend({'slot':slot,**m} for m in mismatches)
        cells=[];tiles=Image.new('L',(450,450),255)
        for i,char in enumerate(puzzle):
            row,col=divmod(i,9);x=50*col;y=50*row
            cell=np.array([[x,y],[x+50,y],[x+50,y+50],[x,y+50]],float)
            crop=np.array([[x+4,y+4],[x+46,y+4],[x+46,y+46],[x+4,y+46]],float)
            mapped=transform_edge_points(inv,crop)
            pixels=rectify_gray42(gray,mapped)
            path=OUT/'crops'/f'{slot}-r{row+1}c{col+1}.png'; Image.fromarray(pixels).save(path)
            tiles.paste(Image.fromarray(pixels),(col*50+4,row*50+4))
            cells.append({'row':row+1,'column':col+1,'label':int(char),'is_blank':char=='0','cell_quad_display_edge_xy':transform_edge_points(inv,cell).tolist(),'crop_quad_display_edge_xy':mapped.tolist(),'crop_rectified_bounds_half_open':[x+4,y+4,x+46,y+46],'crop_path':path.relative_to(ROOT).as_posix(),'crop_sha256':sha(path)})
        warped=cv2.warpPerspective(np.asarray(rgb),edge_to_opencv_homography(H),(450,450),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(255,255,255))
        rect=OUT/'rectified'/f'{slot}.png';Image.fromarray(warped).save(rect)
        ann={'schema_name':'stage5d-real-manual-reference','schema_version':1,'slot':slot,'role':'development','puzzle_id':p['puzzle_id'],'fixed_panel_case_id':p['fixed_panel_case_id'],'original_path':p['relative_original_path'],'original_sha256':sha(src),'display_dimensions':list(rgb.size),'orientation_policy':'ImageOps.exif_transpose exactly once before coordinates/warp','board_corners_display_edge_xy':q.tolist(),'corner_order':['TL','TR','BR','BL'],'corner_definition':'intersections of the visually traced outer edges of the four outermost printed border strokes; manual estimate, no subpixel accuracy claim','coordinate_convention':'origin upper-left image edge; pixel(i,j) center=(i+0.5,j+0.5)','source_display_edge_to_board_edge_matrix':H.tolist(),'board_dimensions':[450,450],'grid_intersections_display_edge_xy':transform_edge_points(inv,np.array([[x*50,y*50] for y in range(10) for x in range(10)],float)).reshape(10,10,2).tolist(),'crop_policy':{'version':'inner-cell-crop-v2','inset_px':4,'canonical_cell_pitch':50,'output_size':[42,42],'sampling':'direct source-photo grayscale to each quad, one INTER_LINEAR warp; no rectified-board intermediate'},'transcribed_rows':rec['transcribed_rows'],'puzzle_transcribed':puzzle,'reference_comparison':{'mismatches':mismatches,'pass':not mismatches},'labels_status':rec['labels_status'],'corner_status':rec['corner_status'],'transcription_method':rec['transcription_method'],'recognition_models_executed':False,'rectified_path':rect.relative_to(ROOT).as_posix(),'rectified_sha256':sha(rect),'cells':cells}
        save_json(OUT/'annotations'/f'{slot}.json',ann)
        # Display enhancement is QA-only. Saved crops and rectified PNG retain original photometry.
        preview=ImageOps.autocontrast(rgb.copy());preview.thumbnail((450,450));draw=ImageDraw.Draw(preview);sx=preview.width/rgb.width;sy=preview.height/rgb.height
        xy=[(float(x*sx),float(y*sy)) for x,y in q];draw.line(xy+[xy[0]],fill='red',width=2)
        for label,point in zip(('TL','TR','BR','BL'),xy):draw.ellipse((point[0]-3,point[1]-3,point[0]+3,point[1]+3),fill='red');draw.text(point,label,fill='red')
        sheet=Image.new('RGB',(1380,530),'white');d=ImageDraw.Draw(sheet)
        d.text((10,8),slot+' | Manual geometry/labels pending owner approval | QA previews autocontrasted only',fill='black')
        sheet.paste(preview,(10,50));sheet.paste(ImageOps.autocontrast(Image.fromarray(warped)),(470,50));sheet.paste(ImageOps.autocontrast(tiles).convert('RGB'),(930,50))
        d.text((10,30),'Full frame + outer-border corners',fill='black');d.text((470,30),'Rectified board (display only)',fill='black');d.text((930,30),'81 direct 42x42 crops, row-major',fill='black')
        d.text((10,510),'Source pixels unchanged; no OCR. Crops use original photometry. No exact digit-mask clipping claim for real photos.',fill='black')
        sheet.save(OUT/'qa'/f'{slot}.png')
        counts.update(puzzle);unique[p['puzzle_id']]=puzzle
        results.append({'slot':slot,'original_sha256':sha(src),'annotation_sha256':sha(OUT/'annotations'/f'{slot}.json'),'rectified_sha256':sha(rect),'reference_mismatches':len(mismatches),'geometry_pass':True,'crop_count':81,'clues':sum(c!='0' for c in puzzle)})
    summary={'status':'DERIVED_QA_PASS_OWNER_ANNOTATION_REVIEW_PENDING' if not errors else 'LABEL_DISCREPANCIES_REQUIRE_ADJUDICATION','images':18,'unique_puzzles':len(unique),'cells':18*81,'unique_puzzle_cells':len(unique)*81,'class_counts':{str(k):counts[str(k)] for k in range(10)},'class_percentages':{str(k):100*counts[str(k)]/(18*81) for k in range(10)},'reference_discrepancies':errors,'geometry_errors':0,'max_corner_roundtrip_error_px':max_roundtrip,'originals_preserved':True,'models_run':False,'records':results,'manual_observations_sha256':sha(observations)}
    save_json(OUT/'qa-summary.json',summary)
    make_review_pack()
    hashes={f.relative_to(OUT).as_posix():sha(f) for f in sorted(OUT.rglob('*')) if f.is_file() and f.name!='integrity.json'}
    save_json(OUT/'integrity.json',{'sha256':hashes,'self_hash_policy':'external checksum required; not self-hashed'})
    print(json.dumps({k:v for k,v in summary.items() if k!='records'},indent=2))
def make_review_pack():
    if (ROOT/'metadata/manifests/stage5d-real-freeze-v1.json').exists():
        raise RuntimeError('Accepted real reference v1 is frozen')
    import csv
    pages=[]; labels=[]
    for ap in sorted((OUT/'annotations').glob('*.json')):
        a=json.loads(ap.read_text());slot=a['slot']
        image=ImageOps.autocontrast(ImageOps.exif_transpose(Image.open(ROOT/a['original_path'])).convert('RGB'))
        panel=Image.new('RGB',(800,240),'white');d=ImageDraw.Draw(panel)
        for i,((x,y),name) in enumerate(zip(a['board_corners_display_edge_xy'],('TL','TR','BR','BL'))):
            x0=int(x)-48;y0=int(y)-48
            patch=image.crop((x0,y0,x0+96,y0+96)).resize((192,192),Image.Resampling.NEAREST)
            pd=ImageDraw.Draw(patch);px=(x-x0)*2;py=(y-y0)*2
            pd.line((px-9,py,px+9,py),fill='red',width=1);pd.line((px,py-9,px,py+9),fill='red',width=1)
            panel.paste(patch,(i*200,35));d.text((i*200,2),f'{name}: {x:.2f}, {y:.2f}',fill='black')
        panel.save(OUT/'qa'/f'{slot}-corner-zooms.png')
        rows='\n'.join(' '.join(row) for row in a['transcribed_rows'])
        pages.append(f'<h2>{slot}</h2><p>Owner label/corner approval pending. Red crosses are manual outer-border estimates.</p><img width="1380" src="qa/{slot}.png"><br><img src="qa/{slot}-corner-zooms.png"><pre>{rows}</pre>')
        for cell in a['cells']:
            labels.append({'slot':slot,'puzzle_id':a['puzzle_id'],'row':cell['row'],'column':cell['column'],'label':cell['label'],'is_blank':cell['is_blank'],'crop_sha256':cell['crop_sha256']})
    with (OUT/'cell-labels.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(labels[0]));writer.writeheader();writer.writerows(labels)
    (OUT/'review-all.html').write_text('<!doctype html><meta charset="utf-8"><title>Real-photo reference review</title><h1>18 real photographs: reference approval pack</h1><p>Development data only. Display contrast enhancement is QA-only. Original-photometry crops are saved separately. No OCR run.</p>'+''.join(pages),encoding='utf-8')

if __name__=='__main__':run()
