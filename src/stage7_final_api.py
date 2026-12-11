"""Loopback Stage7 API, stdlib HTTP; no new dependencies or automatic experiments."""
import argparse
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import threading
import time
from urllib.parse import urlsplit
from src.stage7_service import Service,APIError

ROOT=Path(__file__).resolve().parents[1]
PREFIX='/api/v1/sudoku'
MAX_BODY=20*1024**2+65536

def _recognition_worker(connection):
    from src.final_recognition_selection import pipeline as selected_pipeline
    from src.input_compatibility import recognize_compatible,ImageInputError
    pipeline=selected_pipeline()
    while True:
        try:data=connection.recv_bytes()
        except EOFError:break
        try:connection.send(('ok',recognize_compatible(pipeline,data)))
        except ImageInputError as ex:connection.send(('input_error',{'code':ex.code,'message':str(ex)}))
        except (ValueError,OSError,SyntaxError):connection.send(('input_error',{'code':'image_processing_error','message':'The image was decoded but could not be processed safely. Try a clear, complete grid photo.'}))
        except Exception:
            import traceback
            traceback.print_exc();connection.send(('internal_error',None))
        finally:
            # Keep pipeline/models, not the previous uploaded byte buffer.
            del data
            import gc
            gc.collect()

class PersistentRecognition:
    """One worker retains models. Timeout/memory failure kills only its own worker."""
    def __init__(self):self.process=None;self.connection=None;self._inflight=threading.Lock();self.worker_starts=0
    def close(self):
        if self.connection:self.connection.close();self.connection=None
        if self.process:
            if self.process.is_alive():self.process.terminate();self.process.join(1)
            if self.process.is_alive():self.process.kill();self.process.join()
            self.process.close();self.process=None
    def __call__(self,data):
        if not self._inflight.acquire(blocking=False):raise APIError('busy','One recognition request is already running; retry when it finishes',503)
        try:return self._call(data)
        finally:self._inflight.release()
    def _call(self,data):
        from src import svm_memory_benchmark as safety
        GiB=1024**3;sample=safety.system_sample()
        if sample['available_bytes']<3*GiB or (sample['commit_ratio'] or 0)>=.85:
            from src import versioned_json as records
            records.write(ROOT/'artifacts/stage7-runtime-v1/resources'/('preflight-'+str(time.time_ns())+'.json'),
               {'event':'preflight_rejected','available_bytes':sample['available_bytes'],'commit_ratio':sample['commit_ratio'],
                'required_available_bytes':3*GiB,'reserve_bytes':2*GiB,'worker_cap_bytes':2*GiB,
                'commit_limit':.85,'resident_worker':bool(self.process and self.process.is_alive())})
            raise APIError('resource_busy',f"Not enough safe memory for recognition ({sample['available_bytes']/GiB:.2f} GiB free; 3.00 GiB required; Commit {sample['commit_ratio'] if sample['commit_ratio'] is not None else 'unavailable'}). Close unused applications or duplicate servers, wait, then retry. Your saved results are preserved.",503)
        if self.process is None or not self.process.is_alive():
            self.close();ctx=mp.get_context('spawn');self.connection,child=ctx.Pipe()
            self.process=ctx.Process(target=_recognition_worker,args=(child,),daemon=True);self.process.start();child.close()
            self.worker_starts+=1
        start=time.perf_counter();gate=safety.Safety(min(2*GiB,sample['available_bytes']-2*GiB),2*GiB,60)
        peak_rss=peak_private=0;min_free=sample['available_bytes'];max_commit=sample['commit_ratio'] or 0.
        try:
            self.connection.send_bytes(data)
            while not self.connection.poll(.05):
                if not self.process.is_alive():raise APIError('recognition_failed','Recognition worker stopped',500)
                rss,private,missing=safety.process_sample(self.process.pid);sample=safety.system_sample()
                peak_rss=max(peak_rss,rss);peak_private=max(peak_private,private)
                min_free=min(min_free,sample['available_bytes']);max_commit=max(max_commit,sample['commit_ratio'] or 0.)
                reason='memory_sampling_incomplete' if missing else gate.reason(time.perf_counter()-start,rss,private,sample)
                if reason:raise APIError('recognition_timeout' if reason=='wall_time_limit' else 'resource_limit','Recognition stopped at safe runtime/resource limit',504 if reason=='wall_time_limit' else 503)
            kind,result=self.connection.recv()
            if kind=='input_error':
                error=result if isinstance(result,dict) else {}
                raise APIError('invalid_image',error.get('message','Image could not be decoded; export a valid JPEG, PNG or WebP file.'),422)
            if kind!='ok':raise APIError('recognition_failed','Recognition failed; no clues were fabricated',500)
            rss,private,_=safety.process_sample(self.process.pid)
            result[0]['execution']={'request_worker_wall_seconds':time.perf_counter()-start,
               'worker_pid':self.process.pid,'worker_starts_in_server':self.worker_starts,
               'sampled_worker_peak_RSS_bytes':max(peak_rss,rss),'sampled_worker_peak_private_bytes':max(peak_private,private),
               'min_system_free_bytes':min_free,'max_system_commit_ratio':max_commit,'sample_interval_seconds':.05,
               'scope':'recognition worker tree only; excludes frontend/browser/HTTP parent; sampled, not exact allocation peak'}
            return result
        except (EOFError,BrokenPipeError,OSError):
            self.close();raise APIError('recognition_failed','Worker connection closed; retry the upload',500)
        except APIError as ex:
            if ex.code!='invalid_image':self.close()
            raise

def request_id(value):
    if value is not None and (type(value) is not str or len(value)>128 or any(ord(c)<32 for c in value)):
        raise APIError('invalid_request_id','request_id must be at most128 printable characters')
    return value

def dispatch(service,path,content_type,body):
    if path==PREFIX+'/recognize':
        if not content_type.lower().startswith('multipart/form-data;'):raise APIError('unsupported_media','Expected multipart image upload',415)
        if '\r' in content_type or '\n' in content_type:raise APIError('invalid_multipart','Invalid content type',400)
        msg=BytesParser(policy=policy.default).parsebytes(('Content-Type: '+content_type+'\r\nMIME-Version: 1.0\r\n\r\n').encode()+body)
        if not msg.is_multipart():raise APIError('invalid_multipart','Missing multipart boundary',400)
        fields={}
        for part in msg.iter_parts():
            name=part.get_param('name',header='content-disposition')
            if name not in ('image','request_id') or name in fields or part.is_multipart():raise APIError('invalid_multipart','Unknown or duplicate field',400)
            fields[name]=part.get_payload(decode=True)
        if not fields.get('image'):raise APIError('missing_image','Exactly one image is required')
        try:rid=request_id(fields['request_id'].decode('utf-8')) if 'request_id' in fields else None
        except UnicodeDecodeError:raise APIError('invalid_request_id','Invalid UTF8 request ID')
        return service.recognize(fields['image'],rid)
    if path in (PREFIX+'/solve',PREFIX+'/manual'):
        if content_type.split(';')[0].strip().lower()!='application/json':raise APIError('unsupported_media','Expected application/json',415)
        if len(body)>65536:raise APIError('json_too_large','JSON exceeds64KiB',413)
        def pairs(items):
            d={}
            for k,v in items:
                if k in d:raise ValueError('Duplicate key')
                d[k]=v
            return d
        try:value=json.loads(body.decode('utf-8'),object_pairs_hook=pairs,parse_constant=lambda x:(_ for _ in ()).throw(ValueError(x)))
        except (ValueError,UnicodeDecodeError):raise APIError('invalid_json','Invalid/duplicate/nonfinite JSON',400)
        if not isinstance(value,dict):raise APIError('invalid_input','Expected a JSON object')
        allowed=({'schema_version','confirmed_grid','user_confirmed','request_id'} if path.endswith('/manual') else {'schema_version','recognition_id','confirmed_grid','user_confirmed','request_id','variant'})
        if set(value)-allowed:raise APIError('unknown_field','Unsupported solve field')
        if 'schema_version' in value and (type(value['schema_version']) is not int or value['schema_version']!=1):raise APIError('schema_version','Expected schema_version1')
        request_id(value.get('request_id'));return service.manual(value) if path.endswith('/manual') else service.solve(value)
    raise APIError('not_found','Unknown endpoint',404)

def handler(service,origin=None):
    busy=threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        server_version='SudokuVision/1'
        def setup(self):super().setup();self.connection.settimeout(15)
        def _headers(self,status,content_type,length):
            self.send_response(status);self.send_header('Content-Type',content_type);self.send_header('Content-Length',str(length))
            self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff')
            if origin and self.headers.get('Origin')==origin:
                self.send_header('Access-Control-Allow-Origin',origin);self.send_header('Vary','Origin')
            self.end_headers()
        def _json(self,status,value):
            data=json.dumps(value,allow_nan=False,separators=(',',':')).encode();self._headers(status,'application/json; charset=utf-8',len(data));self.wfile.write(data)
        def do_OPTIONS(self):
            if not origin or self.headers.get('Origin')!=origin:return self._json(403,{'error':{'code':'origin_denied','message':'Origin not configured'}})
            self.send_response(204);self.send_header('Access-Control-Allow-Origin',origin);self.send_header('Access-Control-Allow-Methods','GET,POST,OPTIONS');self.send_header('Access-Control-Allow-Headers','Content-Type');self.send_header('Content-Length','0');self.end_headers()
        def do_GET(self):
            path=urlsplit(self.path).path
            if path==PREFIX+'/health':return self._json(200,{'status':'ready','recognizer':'lazy_persistent_worker','hash_format':'json-string-keys-v2','user_confirmation_required':True})
            match=re.fullmatch(PREFIX+'/recognitions/([a-f0-9]{32})/assets/([^/]+)',path)
            try:
                if not match:raise APIError('not_found','Unknown route',404)
                data=service.asset(*match.groups());self._headers(200,'image/png',len(data));self.wfile.write(data)
            except APIError as ex:self._json(ex.status,{'error':{'code':ex.code,'message':str(ex)}})
            except FileNotFoundError:self._json(404,{'error':{'code':'not_found','message':'Unknown asset'}})
            except Exception:self._json(500,{'error':{'code':'asset_error','message':'Asset integrity/read failure'}})
        def do_POST(self):
            if not busy.acquire(blocking=False):return self._json(503,{'error':{'code':'busy','message':'One computation is already running'}})
            try:
                if self.headers.get('Transfer-Encoding'):raise APIError('transfer_encoding','Content-Length is required',400)
                lengths=self.headers.get_all('Content-Length',[])
                if len(lengths)!=1 or not lengths[0].isdigit():raise APIError('content_length','Exactly one valid Content-Length required',411)
                length=int(lengths[0])
                if length>MAX_BODY:raise APIError('upload_limit','Request exceeds20MiB plus multipart overhead',413)
                body=self.rfile.read(length)
                if len(body)!=length:raise APIError('incomplete_request','Incomplete body',400)
                result=dispatch(service,urlsplit(self.path).path,self.headers.get('Content-Type',''),body);self._json(200,result)
            except APIError as ex:self._json(ex.status,{'error':{'code':ex.code,'message':str(ex)}})
            except (TimeoutError,ConnectionError):self.close_connection=True
            except Exception:
                import traceback
                traceback.print_exc();self._json(500,{'error':{'code':'internal_error','message':'Request failed; no result was guessed'}})
            finally:busy.release()
        def log_message(self,format,*args):
            # Request paths may contain private recognition IDs; keep local console minimal.
            print('HTTP',self.command,self.path.split('?')[0],args[1] if len(args)>1 else '',flush=True)
    return Handler

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--port',type=int,default=8765);p.add_argument('--allow-origin');a=p.parse_args()
    if not 1024<=a.port<=65535:p.error('Use an unprivileged port1024..65535')
    if a.allow_origin and not re.fullmatch(r'https?://(localhost|127\.0\.0\.1)(:\d+)?',a.allow_origin):p.error('Only an explicit loopback frontend origin is supported')
    import subprocess
    branch = subprocess.check_output(['git', 'branch', '--show-current'], cwd=ROOT, text=True).strip()
    if branch not in ('main', 'experiment/ocr-improvement'):
        raise ValueError('Run the product from main or experiment/ocr-improvement')
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='2'
    from src.final_recognition_selection import runtime_module
    runtime=runtime_module();runtime.verify_freeze();recognizer=PersistentRecognition();service=Service(ROOT/'artifacts/stage7-runtime-v1',recognizer)
    server=ThreadingHTTPServer(('127.0.0.1',a.port),handler(service,a.allow_origin));server.daemon_threads=True
    print(f'STAGE7 READY http://127.0.0.1:{a.port}{PREFIX} (local API; no evaluation starts)',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close();recognizer.close()

if __name__=='__main__':main()
