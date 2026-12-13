"""Review, bounded existing MRV, immutable snapshots and semantic result rendering."""
from io import BytesIO
import json
import multiprocessing as mp
from pathlib import Path
import re
import time
import uuid
from PIL import Image,ImageDraw,ImageFont
from src import versioned_json as j
from src.profile_sudoku import count_solutions

class APIError(Exception):
    def __init__(self,code,message,status=422):
        super().__init__(message);self.code=code;self.status=status

def board(value):
    if not isinstance(value,list) or len(value)!=9 or any(not isinstance(r,list) or len(r)!=9 for r in value):
        raise APIError('invalid_grid','Expected a9x9 integer matrix')
    flat=[v for r in value for v in r]
    if any(type(v) is not int or not 0<=v<=9 for v in flat):raise APIError('invalid_grid','Every value must be an integer0..9; unknown is not blank')
    return flat

def conflicts(flat):
    found=[]
    groups=[('row',k,[k*9+c for c in range(9)]) for k in range(9)]+[('column',k,[r*9+k for r in range(9)]) for k in range(9)]
    groups += [('box',k,[(k//3*3+r)*9+k%3*3+c for r in range(3) for c in range(3)]) for k in range(9)]
    for kind,k,indices in groups:
        for d in range(1,10):
            dup=[i for i in indices if flat[i]==d]
            if len(dup)>1:found.append({'kind':kind,'group':k+1,'digit':d,'indices':dup})
    return found

def valid_solution(solution,givens):
    if type(solution) is not str or len(solution)!=81 or any(ch not in '123456789' for ch in solution):return False
    values=list(map(int,solution))
    if any(v and values[i]!=v for i,v in enumerate(givens)):return False
    # Independent direct-set verifier, separate from bitmask MRV implementation.
    groups=[values[r*9:r*9+9] for r in range(9)]+[[values[r*9+c] for r in range(9)] for c in range(9)]
    groups += [[values[(br*3+r)*9+bc*3+c] for r in range(3) for c in range(3)] for br in range(3) for bc in range(3)]
    return all(set(g)==set(range(1,10)) for g in groups)

def _mrv_worker(value,send):
    try:send.send(('ok',count_solutions(value)))
    except Exception:send.send(('error',None))
    finally:send.close()

def bounded_mrv(flat,timeout=2.):
    import subprocess,sys,threading,queue
    started=time.perf_counter();messages=queue.Queue()
    child=subprocess.Popen([sys.executable,'-B','-u','-m','src.mrv_worker'],cwd=Path(__file__).resolve().parents[1],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    def read_lines():
        for line in child.stdout:messages.put(line)
        messages.put(None)
    reader=threading.Thread(target=read_lines,daemon=True);reader.start()
    try:
        try:ready=messages.get(timeout=10.)
        except queue.Empty:raise APIError('solver_startup_timeout','Solver initialization failed; search did not start',503)
        if ready is None or ready.strip()!='READY':raise APIError('solver_error','Solver initialization failed',500)
        startup=time.perf_counter()-started
        child.stdin.write(json.dumps(''.join(map(str,flat)))+'\n');child.stdin.flush()
        try:line=messages.get(timeout=timeout)
        except queue.Empty:return {'status':'timeout','solution_count_capped':None,'solution':None,'startup_seconds':startup,'elapsed_seconds':time.perf_counter()-started}
        if line is None:raise APIError('solver_error','Solver exited during search',500)
        record=json.loads(line);count,solution,nodes=record['result']
        if count not in (0,1,2) or (count and not valid_solution(solution,flat)):raise APIError('solver_verification_failed','Invalid solver result',500)
        return {'status':('no_solution','unique_solution','multiple_solutions')[count],'solution_count_capped':count,
                'solution':np_board(solution) if count==1 else None,'nodes':nodes,'startup_seconds':startup,
                'search_seconds':record['search_seconds'],'elapsed_seconds':time.perf_counter()-started}
    finally:
        if child.poll() is None:child.terminate()
        child.wait(timeout=5);reader.join(timeout=1)
        for stream in (child.stdin,child.stdout,child.stderr):stream.close()

def np_board(value):
    flat=list(map(int,value)) if isinstance(value,str) else value
    return [flat[i:i+9] for i in range(0,81,9)]

def render_solution(givens,solution):
    image=Image.new('RGB',(512,512),'white');draw=ImageDraw.Draw(image)
    # This is presentation only; no renderer/training/crop configuration is changed.
    font=ImageFont.load_default(size=27)
    for k in range(10):
        xy=31+k*50;width=3 if k%3==0 else 1
        draw.line((31,xy,481,xy),fill='black',width=width);draw.line((xy,31,xy,481),fill='black',width=width)
    for i,d in enumerate(solution):
        draw.text((56+50*(i%9),56+50*(i//9)),str(d),font=font,anchor='mm',fill=(0,0,0) if givens[i] else (0,128,0))
    stream=BytesIO();image.save(stream,format='PNG');return stream.getvalue()

class Service:
    def __init__(self,root,recognizer,solver=bounded_mrv):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True);self.recognizer=recognizer;self.solver=solver
    def _folder(self,token):
        if type(token) is not str or not re.fullmatch('[a-f0-9]{32}',token):raise APIError('not_found','Unknown recognition',404)
        return self.root/token
    def manual(self,request):
        """Explicit manual-entry session; never presented as an OCR observation."""
        if request.get('user_confirmed') is not True:raise APIError('confirmation_required','Confirm all81 manually entered cells first')
        values=board(request.get('confirmed_grid'));token=uuid.uuid4().hex
        response={'status':'review_required','recognition_id':token,'raw_grid':np_board(values),
                  'entry_kind':'manual_entry','machine_grid':None,'cells':[],
                  'provenance':{'entry_kind':'manual_entry','model_inference':False},
                  'review':{'required':True,'scope':'all81'}}
        j.write(self._folder(token)/'snapshot.json',{'response':response,'assets':{}})
        return {'recognition_id':token,'entry_kind':'manual_entry','model_inference':False}
    def orientation_preview(self, data, angle):
        _, assets = self.recognizer(data, angle, preview=True)
        return assets['orientation.png']

    def recognize(self,data,request_id=None,angle=None):
        if len(data)>20*1024**2:raise APIError('image_too_large','Image exceeds20MiB',413)
        result,assets=self.recognizer(data) if angle is None else self.recognizer(data,angle)
        token=uuid.uuid4().hex;folder=self._folder(token)
        if 'detected.png' not in assets:
            from src.board_preview import add_board_preview
            add_board_preview(result,assets)
        result.update(recognition_id=token,request_id=request_id)
        asset_hashes={}
        for name,content in assets.items():
            if not re.fullmatch('(display|detected|cell-[0-8][0-9])\\.png',name):raise APIError('asset_error','Unexpected asset name',500)
            target=folder/'assets'/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(content)
            import hashlib
            asset_hashes[name]=hashlib.sha256(content).hexdigest()
        for cell in result['cells']:
            cell['crop_url']=f'/api/v1/sudoku/recognitions/{token}/assets/'+cell['crop_asset']
            cell['crop_sha256'] = asset_hashes[cell['crop_asset']]
        result['display_url']=f'/api/v1/sudoku/recognitions/{token}/assets/display.png'
        if 'detected.png' in assets:result['detected_board_url']=f'/api/v1/sudoku/recognitions/{token}/assets/detected.png'
        j.write(folder/'snapshot.json',{'response':result,'assets':asset_hashes})
        return result
    def solve(self,request):
        if not isinstance(request,dict):raise APIError('invalid_input','Expected JSON object')
        if request.get('variant','standard')!='standard':raise APIError('unsupported_variant','Only standard Sudoku is supported')
        token=request.get('recognition_id');folder=self._folder(token)
        try:snapshot=j.read(folder/'snapshot.json')['response']
        except FileNotFoundError:raise APIError('not_found','Recognition not found; upload again',404)
        if snapshot['status']!='review_required' or snapshot['raw_grid'] is None:
            raise APIError('geometry_not_accepted','A safely detected grid is required; take another photo',409)
        if request.get('user_confirmed') is not True:return {'status':'review_required','recognition_id':token,'solution':None}
        values=board(request.get('confirmed_grid'));old=board(snapshot['raw_grid']);dup=conflicts(values)
        base={'schema_name':'sudoku-solve-response','schema_version':1,'recognition_id':token,
              'request_id':request.get('request_id'),'confirmed_grid':np_board(values),
              'confirmed_grid_sha256':__import__('hashlib').sha256(''.join(map(str,values)).encode()).hexdigest(),
              'edits':[{'index':i,'old':a,'new':b} for i,(a,b) in enumerate(zip(old,values)) if a!=b],
              'user_confirmed':True,'validation':{'conflicts':dup},'solution':None,
              'given_mask':np_board([v!=0 for v in values]),'filled_mask':None,
              'recognition_provenance':snapshot['provenance']}
        if dup:result=dict(base,status='conflicts',solution_count_capped=None)
        else:
            solved=self.solver(values);result=dict(base,**solved)
            if solved['status']=='unique_solution':
                if not valid_solution(''.join(map(str,board(solved['solution']))),values):raise APIError('solver_verification_failed','Invalid result',500)
                result.update(filled_mask=np_board([v==0 for v in values]),rendering={'given_color':'#000000','filled_color':'#008000'})
                from src.solution_explanation import explain
                try:result['steps']=explain(values,board(solved['solution']));result['explanation_status']='complete'
                except TimeoutError:result['steps']=[];result['explanation_status']='timeout'
        attempt=uuid.uuid4().hex;result['solve_id']=attempt
        if result['status']=='unique_solution':
            target=folder/'assets'/(attempt+'.png');target.parent.mkdir(parents=True,exist_ok=True)
            content=render_solution(values,board(result['solution']));target.write_bytes(content)
            result['rendering'].update(url=f'/api/v1/sudoku/recognitions/{token}/assets/{attempt}.png',sha256=__import__('hashlib').sha256(content).hexdigest())
        j.write(folder/'solves'/(attempt+'.json'),result);return result
    def asset(self,token,name):
        folder=self._folder(token)
        if not re.fullmatch('(display|detected|cell-[0-8][0-9]|[a-f0-9]{32})\\.png',name):raise APIError('not_found','Unknown asset',404)
        try:snapshot=j.read(folder/'snapshot.json')
        except FileNotFoundError:raise APIError('not_found','Recognition not found',404)
        if name in snapshot['assets']:expected=snapshot['assets'][name]
        elif re.fullmatch('[a-f0-9]{32}\\.png',name):
            try:expected=j.read(folder/'solves'/(name[:-4]+'.json'))['rendering']['sha256']
            except (FileNotFoundError,KeyError):raise APIError('not_found','Unknown asset',404)
        else:raise APIError('not_found','Unknown asset',404)
        try:content=(folder/'assets'/name).read_bytes()
        except FileNotFoundError:raise APIError('not_found','Asset missing',404)
        if __import__('hashlib').sha256(content).hexdigest()!=expected:raise APIError('asset_integrity','Stored asset hash mismatch',500)
        return content
