"""Loopback Stage7 API, stdlib HTTP; no new dependencies or automatic experiments."""
import argparse
import gc
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import sys
import threading
import time
from urllib.parse import urlsplit
from src.stage7_service import Service,APIError

ROOT=Path(__file__).resolve().parents[1]
PREFIX='/api/v1/sudoku'
MAX_BODY=20*1024**2+65536
MiB = 1024**2
GiB = 1024**3
MACOS_RECOGNITION_MINIMUM = 1536 * MiB
MACOS_RECOGNITION_RESERVE = 768 * MiB

if sys.platform == 'darwin':
    import ctypes

    _libsystem = ctypes.CDLL(None)
    _sysctlbyname = _libsystem.sysctlbyname
    _sysctlbyname.argtypes = (
        ctypes.c_char_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p, ctypes.c_size_t,
    )
    _sysctlbyname.restype = ctypes.c_int
    _malloc_pressure_relief = _libsystem.malloc_zone_pressure_relief
    _malloc_pressure_relief.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
    _malloc_pressure_relief.restype = ctypes.c_size_t


def macos_memory_pressure():
    # Read the kernel pressure level without starting a subprocess.
    if sys.platform != 'darwin':
        return None
    level = ctypes.c_int()
    size = ctypes.c_size_t(ctypes.sizeof(level))
    if _sysctlbyname(b'kern.memorystatus_vm_pressure_level', ctypes.byref(level),
                     ctypes.byref(size), None, 0) != 0 or size.value != ctypes.sizeof(level):
        return None
    return {1: 'normal', 2: 'warning', 4: 'critical'}.get(level.value)

def release_unused_allocations():
    if sys.platform == 'darwin':
        # Reclaim free blocks in this process only. Live model allocations stay resident.
        _malloc_pressure_relief(None, 0)


def _recognition_worker(connection):
    from src.final_recognition_selection import pipeline as selected_pipeline
    from src.input_compatibility import recognize_compatible,ImageInputError
    from src.image_orientation import canonicalize
    pipeline = None
    while True:
        try:
            angle, preview = connection.recv()
            data = connection.recv_bytes()
        except EOFError:break
        try:
            if preview:
                canonical, _ = canonicalize(data, angle, preview=True)
                reply = ('ok', ({}, {'orientation.png': canonical}))
                del canonical
            else:
                if pipeline is None:
                    pipeline = selected_pipeline()
                if angle is None:
                    result, assets = recognize_compatible(pipeline, data)
                else:
                    canonical, metadata = canonicalize(data, angle)
                    result, assets = pipeline.recognize(canonical)
                    del canonical
                    result['image']['image_sha256'] = metadata['original_sha256']
                    result['image']['pipeline_input_sha256'] = metadata['pipeline_input_sha256']
                    result['input_compatibility'] = metadata
                    del metadata
                # A full-resolution preview decode belongs inside the memory-gated worker.
                from src.board_preview import add_board_preview
                add_board_preview(result, assets)
                reply = ('ok', (result, assets))
                del result, assets
        except ImageInputError as ex:
            reply = ('input_error', {'code': ex.code, 'message': str(ex)})
        except (ValueError, OSError, SyntaxError):
            reply = ('input_error', {'code': 'image_processing_error',
                                    'message': 'The image was decoded but could not be processed safely. Try a clear, complete grid photo.'})
        except Exception:
            import traceback
            traceback.print_exc()
            reply = ('internal_error', None)
        finally:
            del data
            gc.collect()
            release_unused_allocations()
        connection.send(reply)
        del reply


class PersistentRecognition:
    """One worker retains models. Timeout/memory failure kills only its own worker."""
    def __init__(self):self.process=None;self.connection=None;self._inflight=threading.Lock();self.worker_starts=0
    def close(self):
        if self.connection:self.connection.close();self.connection=None
        if self.process:
            if self.process.is_alive():self.process.terminate();self.process.join(1)
            if self.process.is_alive():self.process.kill();self.process.join()
            self.process.close();self.process=None
    def __call__(self,data,angle=None,*,preview=False):
        if not self._inflight.acquire(blocking=False):raise APIError('busy','One recognition request is already running; retry when it finishes',503)
        try:return self._call(data,angle,preview)
        finally:self._inflight.release()
    def _call(self,data,angle,preview):
        from src import svm_memory_benchmark as safety
        sample = safety.system_sample()
        pressure = macos_memory_pressure()
        use_macos_limits = pressure is not None
        minimum, reserve = ((MACOS_RECOGNITION_MINIMUM, MACOS_RECOGNITION_RESERVE)
                            if use_macos_limits else (3 * GiB, 2 * GiB))
        initial_available = sample['available_bytes']
        resident = self.process is not None and self.process.is_alive()
        if (initial_available < minimum or pressure in ('warning', 'critical')
                or (sample['commit_ratio'] or 0) >= .85):
            from src import versioned_json as records
            records.write(ROOT/'artifacts/stage7-runtime-v1/resources'/('preflight-'+str(time.time_ns())+'.json'),
               {'event':'preflight_rejected','available_bytes':initial_available,'commit_ratio':sample['commit_ratio'],
                'required_available_bytes':minimum,'reserve_bytes':reserve,'worker_cap_bytes':2*GiB,
                'commit_limit':.85,'resident_worker':resident,'macos_pressure':pressure})
            message = (f'Not enough safe memory for recognition ({initial_available/GiB:.2f} GiB available; '
                       f'{minimum/GiB:.2f} GiB required')
            if pressure is not None:
                message += f'; macOS memory pressure: {pressure}'
            if sample['commit_ratio'] is not None:
                message += f"; Commit: {sample['commit_ratio']:.0%}"
            raise APIError('resource_busy', message + '). Wait for memory to recover and retry. '
                           'Your saved results are preserved.', 503)
        if not resident:
            self.close();ctx=mp.get_context('spawn');self.connection,child=ctx.Pipe()
            self.process=ctx.Process(target=_recognition_worker,args=(child,),daemon=True);self.process.start();child.close()
            self.worker_starts+=1
        start = time.perf_counter()
        peak_rss = peak_private = 0
        min_free = initial_available
        max_commit = sample['commit_ratio'] or 0.
        peak_pressure = pressure
        warning_since = None
        try:
            if resident and use_macos_limits:
                peak_rss, peak_private, missing = safety.process_sample(self.process.pid)
                if missing:
                    raise APIError('resource_limit', 'Worker memory could not be sampled. Retry the upload.', 503)
            # Available memory already excludes the warm worker's resident models.
            cap = min(2 * GiB, max(peak_rss, peak_private) + initial_available - reserve)
            gate = safety.Safety(cap, reserve, 60)
            self.connection.send((angle,preview))
            self.connection.send_bytes(data)
            while not self.connection.poll(.05):
                if not self.process.is_alive():raise APIError('recognition_failed','Recognition worker stopped',500)
                rss,private,missing=safety.process_sample(self.process.pid);sample=safety.system_sample()
                peak_rss=max(peak_rss,rss);peak_private=max(peak_private,private)
                min_free=min(min_free,sample['available_bytes']);max_commit=max(max_commit,sample['commit_ratio'] or 0.)
                elapsed = time.perf_counter() - start
                reason = 'memory_sampling_incomplete' if missing else gate.reason(elapsed, rss, private, sample)
                if use_macos_limits:
                    pressure = macos_memory_pressure()
                    if pressure == 'critical' or pressure is None:
                        reason = reason or 'macos_memory_pressure'
                    elif pressure == 'warning':
                        peak_pressure = 'warning'
                        if warning_since is None:
                            warning_since = elapsed
                        if elapsed - warning_since >= 2:
                            reason = reason or 'macos_memory_pressure'
                    else:
                        warning_since = None
                if reason:
                    print('Recognition stopped:', reason, flush=True)
                    timed_out = reason == 'wall_time_limit'
                    raise APIError('recognition_timeout' if timed_out else 'resource_limit',
                                   'Recognition stopped at its time limit. Retry the upload.' if timed_out else
                                   'Recognition stopped to protect available memory. Wait for memory to recover and retry.',
                                   504 if timed_out else 503)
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
               'initial_system_available_bytes':initial_available,'required_available_bytes':minimum,
               'system_reserve_bytes':reserve,'worker_cap_bytes':cap,'peak_macos_pressure':peak_pressure,
               'scope':'recognition worker tree only; excludes frontend/browser/HTTP parent; sampled, not exact allocation peak'}
            return result
        except (EOFError, OSError, safety.psutil.NoSuchProcess):
            self.close();raise APIError('recognition_failed','Worker connection closed; retry the upload',500)
        except APIError as ex:
            if ex.code!='invalid_image':self.close()
            raise

def request_id(value):
    if value is not None and (type(value) is not str or len(value)>128 or any(ord(c)<32 for c in value)):
        raise APIError('invalid_request_id','request_id must be at most128 printable characters')
    return value

def dispatch(service,path,content_type,body):
    if path in (PREFIX+'/recognize', PREFIX+'/orientation'):
        if not content_type.lower().startswith('multipart/form-data;'):raise APIError('unsupported_media','Expected multipart image upload',415)
        if '\r' in content_type or '\n' in content_type:raise APIError('invalid_multipart','Invalid content type',400)
        msg=BytesParser(policy=policy.default).parsebytes(('Content-Type: '+content_type+'\r\nMIME-Version: 1.0\r\n\r\n').encode()+body)
        if not msg.is_multipart():raise APIError('invalid_multipart','Missing multipart boundary',400)
        fields={}
        for part in msg.iter_parts():
            name=part.get_param('name',header='content-disposition')
            if name not in ('image','request_id','rotation') or name in fields or part.is_multipart():raise APIError('invalid_multipart','Unknown or duplicate field',400)
            fields[name]=part.get_payload(decode=True)
        if not fields.get('image'):raise APIError('missing_image','Exactly one image is required')
        try:rid=request_id(fields['request_id'].decode('utf-8')) if 'request_id' in fields else None
        except UnicodeDecodeError:raise APIError('invalid_request_id','Invalid UTF8 request ID')
        raw_angle = fields.get('rotation')
        if raw_angle is not None and raw_angle not in (b'0', b'90', b'180', b'270'):
            raise APIError('invalid_rotation', 'Rotation must be 0, 90, 180, or 270 degrees clockwise')
        angle = int(raw_angle) if raw_angle is not None else None
        if path == PREFIX + '/orientation':
            return service.orientation_preview(fields['image'], 0 if angle is None else angle)
        if angle is None:
            return service.recognize(fields['image'],rid)
        return service.recognize(fields['image'],rid,angle)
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
                path = urlsplit(self.path).path
                try:
                    result = dispatch(service, path, self.headers.get('Content-Type', ''), body)
                finally:
                    del body
                    if path in (PREFIX + '/recognize', PREFIX + '/orientation'):
                        release_unused_allocations()
                if isinstance(result, bytes):
                    self._headers(200, 'image/png', len(result))
                    self.wfile.write(result)
                else:
                    self._json(200, result)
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
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='2'
    from src.final_recognition_selection import runtime_module
    runtime = runtime_module()
    if runtime.VERSION == 'recognition-group-ink-ocr-gridfix-v2':
        from src.product_recognition import verify_freeze
        verify_freeze()
    else:
        runtime.verify_freeze()
    recognizer=PersistentRecognition();service=Service(ROOT/'artifacts/stage7-runtime-v1',recognizer)
    server=ThreadingHTTPServer(('127.0.0.1',a.port),handler(service,a.allow_origin));server.daemon_threads=True
    print(f'STAGE7 READY http://127.0.0.1:{a.port}{PREFIX} (local API; no evaluation starts)',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close();recognizer.close()

if __name__=='__main__':main()
