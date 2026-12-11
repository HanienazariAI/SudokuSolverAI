"""Read-only real-photo file intake; no detection, OCR or classification model."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image,ImageOps

ROOT=Path(__file__).resolve().parents[1]
ORIGINALS=ROOT/'data/processed/stage5d-real-v1/originals'
OUT=ROOT/'artifacts/stage5d-real-intake-v1'

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def logical_slot(name):
    # Logical aliases only. Never rename or overwrite the original photograph.
    cleaned=name.replace('.jpg.jpg','.jpg');path=Path(cleaned);slot=path.stem.strip()
    if not re.fullmatch(r'R0[1-6]_(diffuse|oblique|challenging)',slot):raise ValueError(f'Unmapped file: {name}')
    return slot,slot+path.suffix.lower()

def verify_originals():
    old=json.loads((OUT/'file-audit.json').read_text(encoding='utf-8'))
    for r in old['records']:
        if sha(ORIGINALS/r['filename'])!=r['sha256']:raise ValueError(f'Original changed: {r["filename"]}')
    print(f'PASS: {len(old["records"])} original photo hashes unchanged.')

def audit():
    records=[]
    for path in sorted(ORIGINALS.iterdir()):
        if not path.is_file():continue
        slot,suggested=logical_slot(path.name)
        with Image.open(path) as image:image.verify()
        with Image.open(path) as image:
            image.load();exif=image.getexif();raw_size=list(image.size);fmt=image.format;mode=image.mode
            display=ImageOps.exif_transpose(image).convert('RGB')
            gray=np.asarray(display.convert('L'));width=min(800,display.width)
            proxy=np.asarray(display.resize((width,round(display.height*width/display.width))).convert('L'))
            records.append({'filename':path.name,'logical_slot':slot,'suggested_filename':suggested,'naming_issue':path.name!=suggested,'capture_id':slot[:3],'condition':slot[4:],'bytes':path.stat().st_size,'sha256':sha(path),'format':fmt,'raw_mode':mode,'raw_size':raw_size,'exif_orientation':exif.get(274,1),'exif_orientation_raw':exif.get(274),'exif_orientation_tag_present':274 in exif,'display_size':list(display.size),'display_rgb_sha256':hashlib.sha256(np.asarray(display).tobytes()).hexdigest(),'gray_percentiles':np.percentile(gray,[1,10,50,90,99]).tolist(),'near_white_fraction':float((gray>=250).mean()),'near_black_fraction':float((gray<=5).mean()),'laplacian_variance_800px_proxy':float(cv2.Laplacian(proxy,cv2.CV_64F).var()),'camera_make':exif.get(271),'camera_model':exif.get(272)})
    expected={f'R{i:02d}_{c}' for i in range(1,7) for c in ('diffuse','oblique','challenging')}
    slots=[r['logical_slot'] for r in records]
    if set(slots)!=expected or len(slots)!=18:raise ValueError('Missing/duplicate logical slots')
    if len({r['sha256'] for r in records})!=18 or len({r['display_rgb_sha256'] for r in records})!=18:raise ValueError('Repeated photograph bytes/pixels')
    result={'records':records,'originals_modified':False,'recognition_models_executed':False}
    path=OUT/'file-audit.json'
    if path.exists():
        old=json.loads(path.read_text(encoding='utf-8'))
        if {r['filename']:r['sha256'] for r in old['records']}!={r['filename']:r['sha256'] for r in records}:raise ValueError('Intake originals changed; create a reviewed version, do not overwrite old evidence')
    OUT.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps({'files':len(records),'bytes':sum(r['bytes'] for r in records),'naming_warnings':[r['filename'] for r in records if r['naming_issue']],'formats':dict(Counter(r['format'] for r in records)),'models_executed':False},indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--verify-originals',action='store_true');args=parser.parse_args()
    verify_originals() if args.verify_originals else audit()
