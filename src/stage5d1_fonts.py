"""Pinned official font acquisition and file/glyph audit; no system installation."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import os
import urllib.parse
import urllib.request

from fontTools.ttLib import TTFont
from PIL import ImageFont

ROOT=Path(__file__).resolve().parents[1]
COMMIT='83c62e30d87daa70216dab6b984d00d20d96d585'
# Private stable assets: relocation must not depend on cleanup-prone OS TEMP.
FONT_ROOT=Path(os.environ.get('SUDOKU_STAGE5D_FONT_ROOT', str(ROOT/'.venv/font-audit-resources/stage5d1')))
REGISTER=ROOT/'metadata/manifests/stage5d-fonts.json'
CANDIDATES={
 'oswald':('oswald','Oswald[wght].ttf',{'wght':400}),
 'source_serif_4':('sourceserif4','SourceSerif4[opsz,wght].ttf',{'opsz':20,'wght':400}),
 'atkinson_hyperlegible':('atkinsonhyperlegible','AtkinsonHyperlegible-Regular.ttf',{}),
}

def sha(data):return hashlib.sha256(data).hexdigest()

def write_verified(path,payload):
    if path.exists() and path.read_bytes()!=payload:
        raise ValueError(f'Refusing to replace different existing file: {path.name}')
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():path.write_bytes(payload)

def acquire():
    records=[]
    for fid,(folder,name,settings) in CANDIDATES.items():
        files={}
        for filename in (name,'OFL.txt'):
            url=f'https://raw.githubusercontent.com/google/fonts/{COMMIT}/ofl/{folder}/'+urllib.parse.quote(filename)
            request=urllib.request.Request(url,headers={'User-Agent':'SudokuVision-Stage5D1-Audit'})
            with urllib.request.urlopen(request,timeout=45) as response:payload=response.read()
            write_verified(FONT_ROOT/fid/filename,payload)
            files[filename]={'url':url,'sha256':sha(payload),'bytes':len(payload)}
        path=FONT_ROOT/fid/name
        with TTFont(path) as font:
            cmap=font.getBestCmap()
            glyphs={str(d):cmap.get(48+d) for d in range(1,10)}
            if any(v is None or v=='.notdef' for v in glyphs.values()) or len(set(glyphs.values()))!=9:
                raise ValueError(f'{fid}: missing/aliased digit cmap entries')
            axes=[{'tag':a.axisTag,'name':font['name'].getDebugName(a.axisNameID),'min':a.minValue,'default':a.defaultValue,'max':a.maxValue} for a in font['fvar'].axes] if 'fvar' in font else []
            if set(settings)!={a['tag'] for a in axes}:raise ValueError('Axis setting mismatch')
            metadata={str(i):font['name'].getDebugName(i) for i in (0,1,2,5,13,14,16,17)}
        notice=(FONT_ROOT/fid/'OFL.txt').read_text(encoding='utf-8')
        if 'SIL OPEN FONT LICENSE Version 1.1' not in notice:raise ValueError('Unexpected license')
        boxes={};raster_digests={}
        for size in (24,28,32):
            pil=ImageFont.truetype(str(path),size)
            if axes:pil.set_variation_by_axes([settings[a['tag']] for a in axes])
            boxes[str(size)]={};raster_digests[str(size)]={}
            for d in '123456789':
                bbox=pil.getbbox(d);mask=pil.getmask(d)
                if mask.getbbox() is None:raise ValueError('Empty digit raster')
                boxes[str(size)][d]={'bbox':list(bbox),'width':bbox[2]-bbox[0],'height':bbox[3]-bbox[1],'advance':float(pil.getlength(d))}
                raster_digests[str(size)][d]=sha(bytes(mask))
            if len(set(raster_digests[str(size)].values()))!=9:raise ValueError('Indistinguishable raster digits')
        records.append({'font_id':fid,'filename':name,'family':metadata['1'],'subfamily':metadata['2'],'version':metadata['5'],'name_table':metadata,'type':'variable' if axes else 'static','axes':axes,'settings':settings,'glyphs':glyphs,'pillow_boxes':boxes,'raster_sha256':raster_digests,'official_repository':'https://github.com/google/fonts','commit':COMMIT,'files':files,'license':'SIL OFL 1.1','license_file':'OFL.txt','redistribution':'Retain copyright and OFL; do not sell font alone; honor reserved names for derivatives; keep font software under OFL. Rendered documents/images need not adopt OFL. No binary redistribution in this project.','status':'TECHNICAL_PASS_VISUAL_REVIEW_PENDING'})
    output={'schema_name':'stage5d-font-register','schema_version':1,'font_root_convention':'%TEMP%/sudoku-font-audit/stage5d1/<font_id>/','source_commit':COMMIT,'fonts':records}
    payload=(json.dumps(output,indent=2,sort_keys=True)+'\n').encode()
    write_verified(REGISTER,payload)
    print(json.dumps([{'font_id':r['font_id'],'version':r['version'],**r['files'][r['filename']]} for r in records],indent=2))
    return output

def compare_glyphs():
    import numpy as np
    from PIL import Image,ImageDraw
    from src.stage5d1_pilot import specifications,EVIDENCE,encode_json
    from src import render_clean as base
    specs,dirs=specifications();masks={}
    for fid,spec in specs.items():
        font,_=base._font_for_render(spec,dirs[fid]);glyphs=[]
        for ch in '123456789':
            image=Image.new('L',(100,100));draw=ImageDraw.Draw(image);box=draw.textbbox((0,0),ch,font=font)
            draw.text((50-(box[0]+box[2])/2,50-(box[1]+box[3])/2),ch,font=font,fill=255)
            glyphs.append(np.asarray(image.resize((50,50),Image.Resampling.LANCZOS))>=128)
        masks[fid]=np.stack(glyphs)
    pairs={}
    for fid in CANDIDATES:
        pairs[fid]={}
        for other in ('roboto','liberation_serif','dejavu_sans_mono'):
            values=[float((a&b).sum()/(a|b).sum()) for a,b in zip(masks[fid],masks[other])]
            pairs[fid][other]={'mean_digit_ink_iou':float(np.mean(values)),'per_digit_iou':dict(zip('123456789',values))}
    result={'method':'Centered 28px nominal glyphs, 2x supersampling, single LANCZOS, 50x50 canvas, ink>=128. No width normalization. Descriptive shape overlap, not recognition accuracy.','pairs':pairs}
    write_verified(EVIDENCE/'font-distinctiveness.json',encode_json(result))
    print('Glyph comparison reproduced; no classifier evaluated.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--compare',action='store_true');args=parser.parse_args()
    compare_glyphs() if args.compare else acquire()
