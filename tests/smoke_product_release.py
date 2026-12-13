"""Loopback acceptance run using the real product and a labeled bundled train board."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image
import psutil

from src.stage7_final_api import macos_memory_pressure
from src.stage7_service import valid_solution
from src.versioned_json import read
from tests.test_product_geometry_orientation import ROOT, SAMPLE, form, png, tilted_image

PREFIX = '/api/v1/sudoku'
MIB = 1024**2


def request(base, route, body=None, content_type='application/json'):
    r = Request(base + route, data=body, headers={'Content-Type':content_type})
    try:
        with urlopen(r,timeout=70) as response:
            return response.status, response.read()
    except HTTPError as error:
        return error.code, error.read()


def upload(base, endpoint, data, angle=0):
    return request(base, endpoint, form(data, str(angle).encode()), 'multipart/form-data; boundary=sample')


def evaluate(backend, frontend, ids):
    reference = list(map(int,json.loads(SAMPLE.with_suffix('.json').read_text())['puzzle']))
    with Image.open(SAMPLE) as image:
        rgb = np.asarray(image.convert('RGB'))
    normal = SAMPLE.read_bytes()
    tilted = png(tilted_image(rgb))
    rotated = png(np.rot90(rgb))
    missing = png(np.pad(rgb[:370],((25,90),(10,10),(0,0)),constant_values=255))
    multiple = png(np.pad(np.concatenate((rgb,rgb),axis=1), ((20,20),(10,10),(0,0)),constant_values=255))
    x,y = np.meshgrid(np.arange(512), np.arange(512))
    unrelated = np.full_like(rgb,255)
    unrelated[np.abs((x-260)**2+(y-290)**2-150**2)<650] = 0

    assert request(backend,'/health')[0] == 200 and request(frontend,'/')[0] == 200
    finished = threading.Event()
    measurements = []
    processes = [psutil.Process(pid) for pid in ids]
    def rss(group):
        total = 0
        for process in group:
            try: total += process.memory_info().rss
            except psutil.NoSuchProcess: pass
        return total
    def monitor():
        while not finished.is_set():
            running = [rss([p,*p.children(recursive=True)]) for p in processes]
            measurements.append((macos_memory_pressure(), psutil.swap_memory().used, *running))
            finished.wait(.03)

    swap_before = psutil.swap_memory().used
    thread = threading.Thread(target=monitor)
    thread.start()
    results = []
    try:
        status, preview = upload(frontend, '/api/orientation', rotated, 90)
        assert status == 200, preview
        with Image.open(BytesIO(preview)) as img:
            np.testing.assert_array_equal(np.asarray(img), rgb)
        assert upload(backend, '/recognize', normal, 45)[0] == 422
        for label, image, angle, route in [
            ('bundled_train_png',normal,0,'standard'),
            ('synthetic_tilted',tilted,0,'observed_local_grid'),
            ('synthetic_rotated',rotated,90,'standard'),
            ('synthetic_blank',png(np.full_like(rgb,255)),0,None),
            ('synthetic_unrelated',png(unrelated),0,None),
            ('synthetic_incomplete',missing,0,None),
            ('synthetic_multiple',multiple,0,None),
        ]:
            start = time.perf_counter()
            status, body = upload(backend, '/recognize', image, angle)
            duration = time.perf_counter() - start
            output = json.loads(body)
            assert status == 200, (label, status, output)
            assert output['input_compatibility']['original_sha256'] == sha256(image).hexdigest()
            if route is None:
                assert output['raw_grid'] is None and not output['cells']
                results.append({'case':label,'outcome':output['status'],'reason':output['detection']['reason'],
                                'recognition_seconds':round(duration,3)})
                continue
            assert output['status'] == 'review_required' and output['detection']['geometry_path'] == route
            machine = [v for row in output['raw_grid'] for v in row]
            wrong = {i for i,(truth,predicted) in enumerate(zip(reference,machine)) if truth != predicted}
            reviewed = set(output['review']['flagged_indices'])
            assert len(machine) == 81 and len(output['cells']) == 81
            token = output['recognition_id']
            snapshot = read(ROOT/'artifacts/stage7-runtime-v1'/token/'snapshot.json')
            assert snapshot['response'] == output
            asset = '/api/backend-assets/recognitions/' + token + '/assets/detected.png'
            status, preview = request(frontend,asset)
            assert status == 200 and sha256(preview).hexdigest() == snapshot['assets']['detected.png']
            with Image.open(BytesIO(preview)) as img: assert img.size == (450,450)
            cell = output['cells'][0]
            assert cell['crop_sha256'] == snapshot['assets']['cell-00.png']
            solve = {'board':reference,'recognition_id':token,'user_confirmed':True}
            assert request(frontend,'/api/solve',json.dumps(dict(solve,user_confirmed=False)).encode())[0] == 422
            status, body = request(frontend,'/api/solve',json.dumps(solve).encode())
            assert status == 200, body
            answer = json.loads(body)
            assert valid_solution(''.join(map(str,answer['board'])), reference)
            assert answer['explanationStatus'] == 'complete'
            execution = output['execution']
            results.append({'case':label,'geometry':route,'correct_cells':81-len(wrong),'exact_board':not wrong,
                            'review_flags':len(reviewed),'unflagged_errors':len(wrong-reviewed),
                            'easyocr_calls':sum(c['ocr'] is not None for c in output['cells']),
                            'recognition_seconds':round(duration,3),'solution_verified':True,
                            'available_before_mib':round(execution['initial_system_available_bytes']/MIB,1),
                            'worker_peak_mib':round(execution['sampled_worker_peak_RSS_bytes']/MIB,1),
                            'worker_starts':execution['worker_starts_in_server'],
                            'crossings':output['detection'].get('recovery',{}).get('crossings_supported')})
    finally:
        finished.set()
        thread.join()
    print(json.dumps({'cases':results,'memory':{'pressure':sorted({v[0] for v in measurements if v[0]}),
                     'swap_before_mib':swap_before/MIB,'swap_after_mib':psutil.swap_memory().used/MIB,
                     'backend_tree_peak_mib':round(max(v[2] for v in measurements)/MIB,1),
                     'frontend_tree_peak_mib':round(max(v[3] for v in measurements)/MIB,1),
                     'combined_peak_mib':round(max(sum(v[2:]) for v in measurements)/MIB,1)}},indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend-pid',required=True,type=int)
    parser.add_argument('--frontend-pid',required=True,type=int)
    args = parser.parse_args()
    evaluate('http://127.0.0.1:8765'+PREFIX,'http://127.0.0.1:3000',[args.backend_pid,args.frontend_pid])
