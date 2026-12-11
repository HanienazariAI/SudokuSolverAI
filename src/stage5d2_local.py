"""Owner-run supervisor for Stage 5D.2; reuses environments without installing packages."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import psutil

ROOT=Path(__file__).resolve().parents[1]
WORKER=ROOT/'.venv/Scripts/python.exe'

def stop(child):
    try:
        for p in psutil.Process(child.pid).children(recursive=True):
            try:p.kill()
            except psutil.NoSuchProcess:pass
    except psutil.NoSuchProcess:pass
    if child.poll() is None:child.kill()
    child.wait()

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=('check','benchmark','generate','validate'));parser.add_argument('--authorized-local-run',action='store_true');args=parser.parse_args()
    if args.action!='check' and not args.authorized_local_run:parser.error('Owner execution requires --authorized-local-run')
    env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
    if args.action=='check':
        code="import PIL,cv2,fontTools;from src.stage5d2_diagnostics import build_plan;from src.stage5d1_pilot import specifications;assert len(build_plan())==684;specifications();print('PASS: primary environment, six verified fonts, 684 cases, pinned selection/panel. No generation.')"
        raise SystemExit(subprocess.run([str(WORKER),'-c',code],cwd=ROOT,env=env).returncode)
    child=subprocess.Popen([str(WORKER),'-u','-m','src.stage5d2_diagnostics',args.action],cwd=ROOT,env=env)
    started=time.perf_counter();peak=0;last=-30;failure=None
    try:
        while child.poll() is None:
            elapsed=time.perf_counter()-started
            try:
                root=psutil.Process(child.pid);rss=sum(p.memory_info().rss for p in [root]+root.children(recursive=True) if p.is_running());peak=max(peak,rss)
            except psutil.NoSuchProcess:rss=0
            if elapsed>7200 or rss>4*1024**3:
                failure='two-hour or 4-GiB process-tree cap';stop(child);break
            if elapsed-last>=30:
                print(f'local {args.action}: elapsed={elapsed:.0f}s sampled_tree_RSS={rss/1048576:.1f}MiB',flush=True);last=elapsed
            time.sleep(.1)
    except KeyboardInterrupt:
        failure='owner interruption';stop(child)
    report={'action':args.action,'return_code':child.returncode,'failure':failure,'wall_seconds':time.perf_counter()-started,'sampled_peak_tree_rss_bytes':peak,'sampling_seconds':.1,'worker_environment':'.venv','supervisor_environment':'.venv/stage5','resume':'Reissue identical command; identity/hash mismatch or final-file corruption stops instead of overwriting.'}
    output=ROOT/'artifacts'/f'stage5d2-local-{args.action}.json';output.write_text(json.dumps(report,sort_keys=True,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)
    raise SystemExit(child.returncode if child.returncode else (1 if failure else 0))

if __name__=='__main__':main()
