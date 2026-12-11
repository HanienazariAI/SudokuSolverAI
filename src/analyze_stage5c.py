"""Read-only Stage 5C artifact analysis and bounded, warm CPU latency panel.

Writes only new comparison outputs. Does not train, call plan(), or open Test data.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'artifacts/stage5c'
OUT = ROOT / 'artifacts/stage5c-comparison'
MODELS = ('svm-C0.1', 'svm-C1.0', 'svm-C10.0', 'cnn-lr0.001', 'cnn-lr0.002', 'easyocr')
SEED = 20261124

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def save(name, value):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(value, indent=2, sort_keys=True) + '\n', encoding='utf-8')

def panel():
    boards = read(SOURCE / 'validation-boards.json')
    assert len(boards) == 1200 and {r['split'] for r in boards} == {'validation'}
    key = lambda i: hashlib.sha256(f'stage5c-latency-v1:{SEED}:{boards[i]["puzzle_id"]}:{boards[i]["variant_id"]}'.encode()).hexdigest()
    selected = []
    for font in sorted({r['font_id'] for r in boards}):
        for variant in sorted({r['variant_id'] for r in boards}):
            selected.append(min((i for i,r in enumerate(boards) if (r['font_id'],r['variant_id']) == (font,variant)),key=key))
    return sorted(selected,key=key), boards

def summarize(values):
    return {'median_ms':float(np.median(values)*1000),'p95_ms':float(np.percentile(values,95,method='linear')*1000),'samples':len(values)}

def worker(name):
    import psutil
    from threadpoolctl import threadpool_limits
    from src.benchmark_recognition import make_cnn, hog_features
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    thread_limit = threadpool_limits(limits=2)
    indices, _ = panel()
    cache = np.load(SOURCE/'validation-x.npy',mmap_mode='r')
    inputs = [np.array(cache[i],copy=True) for i in indices]
    baseline = psutil.Process().memory_info().rss
    started = time.perf_counter()
    if name.startswith('svm'):
        import joblib
        model = joblib.load(SOURCE/f'{name}.joblib')
        preprocess = hog_features
        predict = model.predict
    elif name.startswith('cnn'):
        state = torch.load(SOURCE/f'{name}.best.pt',weights_only=True)
        model = make_cnn(); model.load_state_dict(state['model']); model.eval()
        preprocess = lambda a: torch.from_numpy(a.astype(np.float32)[:,None])/255
        predict = lambda a: model(a).argmax(1).numpy()
    else:
        import easyocr
        model = easyocr.Reader(['en'],gpu=False,detector=False,model_storage_directory=str(ROOT/'artifacts/stage5b/easyocr-weights'),download_enabled=False,verbose=False)
        preprocess = lambda a: a
        def predict(a):
            result=[]
            for cell in a:
                raw=model.recognize(np.array(cell),horizontal_list=[[0,42,0,42]],free_list=[],allowlist='123456789',decoder='greedy',batch_size=1,workers=0,detail=1,paragraph=False)
                strings=[str(r[1]).strip() for r in raw if str(r[1]).strip()]
                result.append(0 if not strings else int(strings[0]) if len(strings)==1 and len(strings[0])==1 and strings[0] in '123456789' else -1)
            return np.asarray(result)
    load_seconds=time.perf_counter()-started
    resident=psutil.Process().memory_info().rss
    prediction_path=SOURCE/f'{name}.predictions.npy'
    if name.startswith('cnn'):
        prediction_path=SOURCE/f'{name}-epoch{state["epoch"]}.predictions.npy'
    expected=np.load(prediction_path).reshape(-1,81)
    preparation=[];inference=[];total=[]
    with torch.inference_mode():
        for a in inputs[:2]: predict(preprocess(a))
        for idx,a in zip(indices,inputs):
            t=time.perf_counter(); features=preprocess(a); u=time.perf_counter(); pred=predict(features);v=time.perf_counter()
            np.testing.assert_array_equal(pred,expected[idx])
            preparation.append(u-t);inference.append(v-u);total.append(v-t)
    save(f'latency-{name}.json',{'model':name,'board_indices':indices,'warmups':2,'threads':2,'batch_cells':81,'preprocessing':summarize(preparation),'inference':summarize(inference),'total':summarize(total),'seconds':total,'baseline_rss_bytes':baseline,'loaded_rss_bytes':resident,'load_seconds':load_seconds,'prediction_replay_pass':True})
    del thread_limit

def latency():
    import psutil
    import cv2
    from PIL import Image
    from src.recognition_crops import DATASET, annotation_crops
    cv2.setNumThreads(1)
    indices,boards=panel(); common=[]
    cache=np.load(SOURCE/'validation-x.npy',mmap_mode='r')
    for i in indices:
        r=boards[i];t=time.perf_counter()
        ann=read(DATASET/r['annotation_path'])
        with Image.open(DATASET/r['image_path']) as image:
            crops,_=annotation_crops(np.asarray(image.convert('L')),ann)
        common.append(time.perf_counter()-t)
        np.testing.assert_array_equal(crops,cache[i])
    save('latency-panel.json',{'namespace':'stage5c-latency-v1','seed':SEED,'boards':[{'index':i,'puzzle_id':boards[i]['puzzle_id'],'font_id':boards[i]['font_id'],'variant_id':boards[i]['variant_id']} for i in indices],'common_png_json_gray_rectification':summarize(common),'common_seconds':common,'scope':'Oracle annotation-based crops, no grid detection; two warmup boards/model, 18 timed boards/model, same ordered inputs. P95 is descriptive, not a stable deployment tail estimate.'})
    for name in MODELS:
        print('Latency panel:',name,flush=True)
        env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
        child=subprocess.Popen([sys.executable,'-m','src.analyze_stage5c','--worker',name],cwd=ROOT,env=env)
        start=time.monotonic();peak=0
        while child.poll() is None:
            if time.monotonic()-start>180:
                try:
                    for proc in psutil.Process(child.pid).children(recursive=True):
                        proc.kill()
                except psutil.NoSuchProcess:
                    pass
                child.kill();child.wait();raise RuntimeError('Bounded benchmark exceeded 180 seconds; request owner execution before expansion')
            try:
                root=psutil.Process(child.pid)
                peak=max(peak,sum(proc.memory_info().rss for proc in [root]+root.children(recursive=True) if proc.is_running()))
            except psutil.NoSuchProcess: pass
            time.sleep(.1)
        if child.returncode: raise RuntimeError(f'{name}: exit {child.returncode}')
        result=read(OUT/f'latency-{name}.json');result['sampled_tree_peak_rss_bytes']=peak;result['rss_sampling_seconds']=.1
        save(f'latency-{name}.json',result)
        print(name,result['total'],flush=True)

def analyze():
    from scipy.stats import binomtest
    from src.recognition_crops import DATASET
    config=read(SOURCE/'plan.json')
    assert digest(ROOT/'metadata/manifests/sudoku-2000-selection.csv')==config['source_manifest_sha256']
    assert digest(ROOT/'metadata/manifests/stage5c-comparison-puzzles.csv')==config['subset_sha256']
    assert digest(DATASET/'dataset-manifest.jsonl')==config['dataset_manifest_sha256']
    boards=read(SOURCE/'validation-boards.json');y=np.load(SOURCE/'validation-y.npy').reshape(-1)
    assert len(boards)==1200 and {r['split'] for r in boards}=={'validation'}
    ids=sorted({r['puzzle_id'] for r in boards});assert len(ids)==200
    groups=[[i for i,r in enumerate(boards) if r['puzzle_id']==pid] for pid in ids];assert all(len(g)==6 for g in groups)
    rng=np.random.default_rng(SEED);resample=rng.integers(0,200,(2000,200))
    output={'seed':SEED,'bootstrap_replicates':2000,'validation_puzzles':200,'validation_images':1200,'validation_cells':len(y),'verified_configuration':config,'models':{},'paired':{}}
    means={};all_six={}
    for name in MODELS:
        epoch=None
        if name.startswith('cnn'):
            import torch
            state=torch.load(SOURCE/f'{name}.best.pt',weights_only=True);epoch=state['epoch'];report=SOURCE/f'{name}-epoch{epoch}.json'
        else:report=SOURCE/f'{name}.json'
        r=read(report);pred=np.load(report.with_suffix('.predictions.npy'))
        assert hashlib.sha256(pred.astype('int8').tobytes()).hexdigest()==r['prediction_sha256']
        correct=pred==y;bc=correct.reshape(-1,81).all(1)
        assert float(correct.mean())==r['cell_accuracy'] and float(bc.mean())==r['board_exact']
        rec=[];f1=[]
        for d in range(10):
            tp=int(((y==d)&(pred==d)).sum());fp=int(((y!=d)&(pred==d)).sum());fn=int(((y==d)&(pred!=d)).sum())
            rec.append(tp/(tp+fn));f1.append(2*tp/(2*tp+fp+fn))
        assert abs(np.mean(rec)-r['balanced_accuracy'])<1e-12 and abs(np.mean(f1)-r['macro_f1'])<1e-12
        means[name]=np.array([bc[g].mean() for g in groups]);all_six[name]=np.array([bc[g].all() for g in groups])
        err=np.flatnonzero(~correct)
        failed=[]
        for i in np.flatnonzero(~bc):
            b=boards[i];failed.append({'puzzle_id':b['puzzle_id'],'variant':b['variant_id'],'font':b['font_id'],'parameters':b['selected_parameters'],'errors':int((~correct.reshape(-1,81)[i]).sum())})
        model={'metrics':r,'selected_epoch':epoch,'confusions':dict(Counter(f'{int(y[i])}->{int(pred[i])}' for i in err)),'failed_boards':failed,'all_six_correct_puzzles':int(all_six[name].sum()),'cluster_bootstrap_board_accuracy_ci':np.percentile(means[name][resample].mean(1),[2.5,97.5]).tolist(),'report_sha256':digest(report),'prediction_file_sha256':digest(report.with_suffix('.predictions.npy'))}
        if epoch is not None:
            model['epochs']=[read(f) for f in sorted(SOURCE.glob(f'{name}-epoch*.json'))]
            probpath=report.with_suffix('.probabilities.npy');prob=np.load(probpath);assert digest(probpath)==r['probabilities_sha256']
            assert np.array_equal(prob.argmax(1),pred)
            conf=prob.max(1);ece=0
            for a,b in zip(np.linspace(0,1,11)[:-1],np.linspace(0,1,11)[1:]):
                mask=(conf>=a)&((conf<b) if b<1 else (conf<=b))
                if mask.any(): ece+=mask.mean()*abs(correct[mask].mean()-conf[mask].mean())
            model['raw_confidence']={'ece_10_equal_width_bins':float(ece),'nll':float(-np.log(np.maximum(prob[np.arange(len(y)),y],1e-38)).mean()),'brier':float(((prob-np.eye(10)[y])**2).sum(1).mean()),'minimum_max_probability':float(conf.min()),'mean_max_probability':float(conf.mean()),'fitted_calibration':False}
            model['checkpoint_bytes']=(SOURCE/f'{name}.best.pt').stat().st_size
        elif name.startswith('svm'):
            model['model_bytes']=(SOURCE/f'{name}.joblib').stat().st_size
        else:model['model_bytes']=(ROOT/'artifacts/stage5b/easyocr-weights/english_g2.pth').stat().st_size
        output['models'][name]=model
    for i,a in enumerate(MODELS):
        for b in MODELS[i+1:]:
            diff=means[a]-means[b];wins=int((all_six[a]&~all_six[b]).sum());losses=int((all_six[b]&~all_six[a]).sum())
            output['paired'][f'{a} minus {b}']={'mean_board_accuracy_difference':float(diff.mean()),'cluster_bootstrap_ci':np.percentile(diff[resample].mean(1),[2.5,97.5]).tolist(),'all_six_success_discordant_puzzles':[wins,losses],'exploratory_exact_mcnemar_p':float(binomtest(wins,wins+losses,.5).pvalue) if wins+losses else 1.0}
    output['zero_failure_200_puzzle_exact_two_sided_lower_bound']=float(.025**(1/200))
    output['environment']={k:importlib.metadata.version(k) for k in ('numpy','scipy','scikit-learn','scikit-image','torch','easyocr','Pillow','opencv-python-headless','psutil')}
    output['source_sha256']=digest(Path(__file__))
    save('analysis.json',output)
    print('Analysis verified:',[(k,v['all_six_correct_puzzles']) for k,v in output['models'].items()])

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--worker',choices=MODELS);parser.add_argument('--latency',action='store_true');args=parser.parse_args()
    if args.worker:worker(args.worker)
    elif args.latency:latency()
    else:analyze()
