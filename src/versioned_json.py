"""Deterministic JSON records, with narrowly scoped legacy timing verification."""
import hashlib
import json
import math
import os
from pathlib import Path

FORMAT='json-string-keys-v2'

def normalize(value):
    if isinstance(value,dict):
        result={}
        for key,item in value.items():
            if type(key) not in (str,int):raise ValueError('JSON keys must be strings or integers')
            key=str(key)
            if key in result:raise ValueError('Key collision after normalization')
            result[key]=normalize(item)
        return result
    if isinstance(value,(list,tuple)):return [normalize(x) for x in value]
    if value is None or type(value) in (str,int,bool):return value
    if type(value) is float and math.isfinite(value):return value
    raise ValueError('Unsupported/nonfinite JSON value')

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def seal(value):
    if 'payload_sha256' in value or 'hash_format' in value:raise ValueError('Reserved envelope field')
    body=normalize(dict(value,hash_format=FORMAT))
    return dict(body,payload_sha256=digest(body))

def verify(record):
    body={k:v for k,v in record.items() if k!='payload_sha256'}
    if record.get('hash_format')==FORMAT:
        if digest(normalize(body))!=record.get('payload_sha256'):raise ValueError('v2 hash mismatch')
        return 'v2'
    if 'hash_format' in record:raise ValueError('Unknown hash version')
    if digest(body)==record.get('payload_sha256'):return 'legacy-v1'
    # Only the known original timing layout admits integer keys. Never re-seal data.
    required={'candidate_sha256','repeat','key','times_seconds','svm_scores','ocr_cells','policy','routes','raw_sha256'}
    if required<=body.keys() and isinstance(body['ocr_cells'],dict):
        keys=list(body['ocr_cells'])
        if all(type(k) is str and k.isascii() and k.isdecimal() and str(int(k))==k and 0<=int(k)<81 for k in keys):
            restored=dict(body,ocr_cells={int(k):v for k,v in body['ocr_cells'].items()})
            if digest(restored)==record.get('payload_sha256'):return 'legacy-timing-integer-keys-v1'
    raise ValueError('Legacy hash mismatch')

def _pairs(pairs):
    d={}
    for k,v in pairs:
        if k in d:raise ValueError('Duplicate JSON key')
        d[k]=v
    return d

def read(path):
    record=json.loads(Path(path).read_text(encoding='utf-8-sig'),object_pairs_hook=_pairs)
    verify(record);return record

def write(path,value):
    path=Path(path);record=seal(value)
    if path.exists():
        existing=read(path)
        if existing!=record:raise ValueError('Refuse overwrite of completed record')
        return existing
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.partial')
    tmp.write_text(json.dumps(record,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(tmp,path);return record
