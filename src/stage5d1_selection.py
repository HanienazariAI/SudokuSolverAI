"""Streaming independent Stage 5D selection. Benchmark before a full scan."""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import hashlib
import heapq
import io
import json
from pathlib import Path
import time

from src.profile_sudoku import count_solutions,clues_match,puzzle_constraints_valid,sudoku_solution_valid,sha256_file

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'data/raw/sudoku.csv'
SOURCE_SHA='5a77d5392c19c783db68961e000c17fda246f1e362655dc9675f3e7cd4f57bd6'
PRIOR=ROOT/'metadata/manifests/sudoku-2000-selection.csv'
PRIOR_SHA='60eaf2fcda40fe123f425288bd26fca841f5023136178dda340f00c4a2e19056'
SEED=20261125
FONT_ORDER=('roboto','liberation_serif','dejavu_sans_mono','oswald','source_serif_4','atkinson_hyperlegible')
OUT=ROOT/'artifacts/stage5d1'
MANIFEST=ROOT/'metadata/manifests/stage5d-puzzles.csv'
PANEL=ROOT/'metadata/manifests/stage5d-easyocr-panel.csv'
BITMAP=str.maketrans('0123456789','0111111111')
PERMS=[]
for reflected in (False,True):
    for rotation in range(4):
        indices=[]
        for row in range(9):
            for col in range(9):
                rr,cc=row,(8-col if reflected else col)
                for _ in range(rotation):rr,cc=cc,8-rr
                indices.append(rr*9+cc)
        PERMS.append(tuple(indices))

def sha(text):return hashlib.sha256(text.encode('ascii')).hexdigest()
def canonical(record):return json.dumps(record,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
def rank(pid,namespace):
    return hashlib.sha256(canonical({'schema_name':'stage5d-puzzle-ranking','schema_version':1,'namespace':namespace,'seed':SEED,'puzzle_id':pid,'source_sha256':SOURCE_SHA})).hexdigest()

def normalized(text):
    mapping={'0':'0'};next_digit=1;result=[]
    for ch in text:
        if ch not in mapping:mapping[ch]=str(next_digit);next_digit+=1
        result.append(mapping[ch])
    return ''.join(result)

def structural_key(puzzle):return min(normalized(''.join(puzzle[i] for i in perm)) for perm in PERMS)
def mask_key(puzzle):return int(puzzle.translate(BITMAP),2)

def quotas(counts,n):
    total=sum(counts.values());out={k:n*v//total for k,v in counts.items()}
    for k in sorted(counts,key=lambda k:(-(n*counts[k]%total),k))[:n-sum(out.values())]:out[k]+=1
    return out

def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))

def protected():
    if sha256_file(PRIOR)!=PRIOR_SHA:raise ValueError('Prior manifest pin mismatch')
    rows=read_csv(PRIOR)
    blocked={r['puzzle_id'] for r in rows}
    blocked.update(r['puzzle_id'] for r in read_csv(ROOT/'metadata/manifests/icosys-v2-manifest.csv'))
    keys={structural_key(r['puzzle']) for r in rows}
    masks={mask_key(''.join(r['puzzle'][i] for i in perm)) for r in rows for perm in PERMS}
    return blocked,{sha(r['solution']) for r in rows},keys,masks

def scan(limit=None,capacity=256):
    blocked,solutions,structures,masks=protected()
    counts=Counter();excluded=Counter();heaps={};seen=set();start=time.perf_counter();records=0
    with SOURCE.open(encoding='utf-8-sig',newline='') as stream:
        reader=csv.reader(stream)
        if next(reader)!=['quizzes','solutions']:raise ValueError('Unexpected header')
        for line in reader:
            records+=1
            if len(line)!=2:raise ValueError('Malformed row')
            puzzle,solution=line
            if len(puzzle)!=81 or len(solution)!=81 or set(puzzle)-set('0123456789') or set(solution)-set('123456789'):raise ValueError('Malformed strings')
            pid=sha(puzzle)
            if pid in seen:excluded['duplicate_source_puzzle']+=1;continue
            seen.add(pid)
            reason=None
            if pid in blocked:reason='existing_2000_or_icosys_exact'
            elif sha(solution) in solutions:reason='existing_2000_solution'
            elif mask_key(puzzle) in masks and structural_key(puzzle) in structures:reason='existing_dihedral_digit_renaming'
            if reason:excluded[reason]+=1
            else:
                clues=81-puzzle.count('0');counts[clues]+=1
                for namespace in ('stage5d-selection-v1','stage5d-real-pilot-v1'):
                    digest=rank(pid,namespace)
                    # Reverse integer digest and puzzle ID retain deterministic smallest ranks.
                    entry=(-int(digest,16),-int(pid,16),pid,puzzle,solution,digest)
                    heap=heaps.setdefault((namespace,clues),[])
                    if len(heap)<capacity:heapq.heappush(heap,entry)
                    elif entry>heap[0]:heapq.heapreplace(heap,entry)
            if limit is not None and records>=limit:break
    return {'records':records,'counts':dict(counts),'excluded':dict(excluded),'scan_seconds':time.perf_counter()-start,'heaps':heaps}

def csv_bytes(rows,fields):
    s=io.StringIO(newline='');w=csv.DictWriter(s,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows);return s.getvalue().encode()

def stable_write(path,payload):
    if path.exists() and path.read_bytes()!=payload:raise ValueError(f'Existing output differs: {path.name}')
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():path.write_bytes(payload)

def select(result):
    chosen=[];used_keys=set();used_solutions=set();validation=[]
    q=quotas(result['counts'],60)
    for role,n,namespace,target in [('synthetic-development',60,'stage5d-selection-v1',q),('real-development-pilot',6,'stage5d-real-pilot-v1',quotas(result['counts'],6))]:
        for clues,want in sorted(target.items()):
            taken=0
            if not want:continue
            for _,__,pid,puzzle,solution,digest in sorted(result['heaps'][(namespace,clues)],key=lambda e:(e[5],e[2])):
                key=structural_key(puzzle);sol=sha(solution)
                if key in used_keys or sol in used_solutions:continue
                if not puzzle_constraints_valid(puzzle) or not sudoku_solution_valid(solution) or not clues_match(puzzle,solution):raise ValueError('Selected source validation failure')
                count,answer,nodes=count_solutions(puzzle)
                if count!=1 or answer!=solution:raise ValueError('Selected source not uniquely solved as supplied')
                row={'puzzle_id':pid,'puzzle':puzzle,'solution':solution,'clue_count':clues,'role':role,'selection_sha256':digest,'seed':SEED,'structural_sha256':sha(key),'clue_tercile':'','font_pilot':0,'stress_panel':0,'ocr_clean_panel':0,'real_capture_id':''}
                chosen.append(row);used_keys.add(key);used_solutions.add(sol);validation.append({'puzzle_id':pid,'solutions':count,'nodes':nodes})
                taken+=1
                if taken==want:break
            if taken!=want:raise ValueError('Candidate heap insufficient after duplicate-group exclusions; do not change ranks or quotas silently')
    synthetic=sorted([r for r in chosen if r['role']=='synthetic-development'],key=lambda r:(r['clue_count'],r['selection_sha256'],r['puzzle_id']))
    for bucket in range(3):
        group=sorted(synthetic[bucket*20:(bucket+1)*20],key=lambda r:(rank(r['puzzle_id'],'stage5d-nested-panel-v1'),r['puzzle_id']))
        for i,r in enumerate(group):
            r.update(clue_tercile=bucket,font_pilot=int(i<2),stress_panel=int(i<3),ocr_clean_panel=int(i<4))
    real=sorted([r for r in chosen if r['role']=='real-development-pilot'],key=lambda r:(r['selection_sha256'],r['puzzle_id']))
    for i,r in enumerate(real):r['real_capture_id']=f'R{i+1:02d}'
    chosen=sorted(chosen,key=lambda r:(r['role'],r['puzzle_id']))
    return chosen,validation,q

def panel(rows):
    cases=[]
    for r in rows:
        conditions=[]
        if r['role']=='synthetic-development':
            if str(r['ocr_clean_panel'])=='1':conditions += [(f,'clean') for f in FONT_ORDER]
            if str(r['stress_panel'])=='1':
                conditions += [(f,c) for f in FONT_ORDER[:3] for c in ('crop-translation-medium','board-corner-medium','blur-medium','shadow-medium','contrast-medium','jpeg-medium')]
        else:
            f=FONT_ORDER[int(r['real_capture_id'][1:])-1]
            conditions += [(f,f"{r['real_capture_id']}-{condition}") for condition in ('diffuse','oblique','challenging')]
        for font,condition in conditions:
            record={'schema_name':'stage5d-coverage-case','schema_version':1,'namespace':'stage5d-case-v1','seed':SEED,'puzzle_id':r['puzzle_id'],'font_id':font,'condition_id':condition}
            cases.append({'case_id':hashlib.sha256(canonical(record)).hexdigest(),'puzzle_id':r['puzzle_id'],'font_id':font,'condition_id':condition,'role':r['role'],'seed':SEED})
    cases.sort(key=lambda c:c['case_id'])
    if len(cases)!=252 or len({c['case_id'] for c in cases})!=252:raise ValueError('Panel count/uniqueness')
    return cases

def run(benchmark=False):
    if sha256_file(SOURCE)!=SOURCE_SHA:raise ValueError('Source CSV pin mismatch')
    result=scan(limit=10000 if benchmark else None)
    if benchmark:
        print(json.dumps({k:v for k,v in result.items() if k!='heaps'},indent=2));return
    if result['records']!=1000000:raise ValueError('Source count mismatch')
    rows,checks,q=select(result);cases=panel(rows)
    stable_write(MANIFEST,csv_bytes(rows,list(rows[0])))
    stable_write(PANEL,csv_bytes(cases,list(cases[0])))
    report={k:v for k,v in result.items() if k!='heaps'}
    report.update(source_sha256=SOURCE_SHA,prior_selection_sha256=PRIOR_SHA,seed=SEED,quotas=q,rows=len(rows),synthetic_puzzles=60,real_pilot_puzzles=6,font_pilot_puzzles=6,stress_puzzles=9,ocr_clean_puzzles=12,ocr_panel_cases=len(cases),selection_sha256=sha256_file(MANIFEST),ocr_panel_sha256=sha256_file(PANEL),validation=checks,overlap_selected_puzzle_solution_structural=0,source_independence='Content-disjoint from existing groups; same Sudoku 1M content source, not independent source distribution.')
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'selection-report.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='validation'},indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--benchmark',action='store_true');args=parser.parse_args();run(args.benchmark)
