"""Owner-local application RAM monitor; observes only, never runs/stops a model."""
import argparse
from datetime import datetime,timezone
from pathlib import Path
import time
import psutil
from src import versioned_json as j
ROOT=Path(__file__).resolve().parents[1]

def is_application(name,cwd,command):
    if Path(cwd).resolve() not in (ROOT,ROOT/'frontend'):return False
    command=' '.join(command).lower().replace('\\','/')
    if name.lower() in ('python.exe','python') and 'src.stage7_api' in command:return True
    return name.lower() in ('node.exe','node') and ('next/dist/bin/next' in command or 'next-server' in command)

def sample():
    ids=set()
    for process in psutil.process_iter(['pid','name','cwd','cmdline']):
        try:
            v=process.info
            if v['cwd'] and is_application(v['name'] or '',v['cwd'],v['cmdline'] or []):
                ids.add(v['pid']);ids.update(c.pid for c in process.children(recursive=True))
        except (psutil.NoSuchProcess,psutil.AccessDenied,OSError):continue
    rss=private=0;found=[]
    for pid in sorted(ids):
        try:
            info=psutil.Process(pid).memory_info();rss+=info.rss;private+=getattr(info,'private',info.rss);found.append(pid)
        except (psutil.NoSuchProcess,psutil.AccessDenied):continue
    return {'pids':found,'RSS_bytes':rss,'private_bytes':private,'system_free_bytes':psutil.virtual_memory().available}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seconds',type=int,default=300);a=p.parse_args()
    if not 1<=a.seconds<=600:p.error('Use1..600 seconds')
    rows=[];start=time.monotonic()
    try:
        while time.monotonic()-start<a.seconds:
            rows.append(dict(sample(),elapsed_seconds=time.monotonic()-start))
            if len(rows)%25==0:print('APP_RAM',round(rows[-1]['private_bytes']/1024**2,1),'MiB private',flush=True)
            time.sleep(.2)
    except KeyboardInterrupt:pass
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out=ROOT/'artifacts/frontend-integration-v1'/('resource-session-'+stamp+'.json')
    j.write(out,{'scope':'backend+Next worker trees, no browser, sampled aggregate, not exact allocation peak',
        'sample_interval_seconds':.2,'wall_seconds':time.monotonic()-start,'samples':rows,
        'peak_RSS_bytes':max((r['RSS_bytes'] for r in rows),default=0),
        'peak_private_bytes':max((r['private_bytes'] for r in rows),default=0),'no_model_execution_by_monitor':True})
    print('RESOURCE_REPORT',str(out),flush=True)

if __name__=='__main__':main()
