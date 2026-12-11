"""Lightweight standalone MRV worker: ready handshake before timed search."""
import json,sys,time
from src.profile_sudoku import count_solutions
if __name__=='__main__':
    print('READY',flush=True)
    value=json.loads(sys.stdin.readline());t=time.perf_counter()
    result=count_solutions(value)
    print(json.dumps({'result':result,'search_seconds':time.perf_counter()-t}),flush=True)
