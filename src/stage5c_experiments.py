"""Local Stage 5C training infrastructure. Heavy jobs require owner authorization."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import time
import numpy as np
from src.recognition_crops import ROOT, DATASET, DATASET_HASH, SOURCE_HASH, FONT_MANIFEST_HASH, VARIANTS, SEED, VERSION, file_hash, read_csv, select_subset, annotation_crops, atomic_json
from src.benchmark_recognition import make_cnn, metrics, hog_features
OUT = ROOT / 'artifacts/stage5c'
MANIFEST = ROOT / 'metadata/manifests/stage5c-comparison-puzzles.csv'

def plan():
    import csv
    import io
    source_path = ROOT / 'metadata/manifests/sudoku-2000-selection.csv'
    font_path = ROOT / 'metadata/manifests/sudoku-2000-font-assignments.csv'
    if file_hash(source_path) != SOURCE_HASH or file_hash(font_path) != FONT_MANIFEST_HASH:
        raise ValueError('source pin mismatch')
    source = read_csv(source_path)
    fonts = {r['puzzle_id']: r['font_id'] for r in read_csv(font_path)}
    rows = select_subset(source, fonts, (('train', (86, 85, 85)), ('validation', (67, 67, 66))))
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    payload = stream.getvalue().encode()
    if MANIFEST.exists() and MANIFEST.read_bytes() != payload:
        raise ValueError('existing comparison manifest differs')
    MANIFEST.write_bytes(payload)
    OUT.mkdir(parents=True, exist_ok=True)
    config = {'schema_version': 1, 'seed': SEED, 'crop_version': VERSION, 'source_manifest_sha256': SOURCE_HASH, 'dataset_manifest_sha256': DATASET_HASH, 'subset_sha256': file_hash(MANIFEST), 'train_puzzles': 256, 'validation_puzzles': 200, 'cnn_learning_rates': [0.001, 0.002], 'epochs': 4, 'patience': 2, 'batch': 128, 'svm_C': [0.1, 1.0, 10.0], 'cpu_threads': 2}
    p = OUT / 'plan.json'
    if p.exists() and json.loads(p.read_text(encoding='utf-8')) != config:
        raise ValueError('plan change requires a separate run directory/version')
    atomic_json(p, config)
    return config

def records():
    config = plan()
    if file_hash(DATASET / 'dataset-manifest.jsonl') != config['dataset_manifest_sha256']:
        raise ValueError('frozen dataset hash mismatch')
    selected = {r['puzzle_id'] for r in read_csv(MANIFEST)}
    with (DATASET / 'dataset-manifest.jsonl').open(encoding='utf-8') as stream:
        rows = [r for r in map(json.loads, stream) if r['puzzle_id'] in selected]
    rows.sort(key=lambda r: (r['split'], r['puzzle_id'], VARIANTS.index(r['variant_id'])))
    if len(rows) != 456 * 6 or any((r['split'] not in ('train', 'validation') for r in rows)):
        raise ValueError('comparison membership mismatch')
    return rows

def cache():
    from PIL import Image
    rows = records()
    for split, size in (('train', 1536), ('validation', 1200)):
        group = [r for r in rows if r['split'] == split]
        if len(group) != size:
            raise ValueError('split size mismatch')
        paths = [OUT / f'{split}-{k}.npy' for k in ('x', 'y')]
        status = OUT / f'cache-{split}.json'
        old = json.loads(status.read_text(encoding='utf-8')) if status.exists() else {'next': 0}
        if old.get('complete'):
            if any((file_hash(p) != old['hashes'][p.name] for p in paths)):
                raise ValueError('cache hash mismatch')
            continue
        resume = old['next'] > 0
        x = np.lib.format.open_memmap(paths[0], mode='r+' if resume else 'w+', dtype=np.uint8, shape=(size, 81, 42, 42))
        y = np.lib.format.open_memmap(paths[1], mode='r+' if resume else 'w+', dtype=np.uint8, shape=(size, 81))
        for i in range(old['next'], size):
            r = group[i]
            ip, ap = (DATASET / r['image_path'], DATASET / r['annotation_path'])
            if file_hash(ip) != r['image_sha256'] or file_hash(ap) != r['annotation_sha256']:
                raise ValueError('source pair integrity')
            a = json.loads(ap.read_text(encoding='utf-8'))
            if (a['puzzle_id'], a['split'], a['variant_id']) != (r['puzzle_id'], split, r['variant_id']):
                raise ValueError('annotation identity')
            with Image.open(ip) as image:
                x[i], y[i] = annotation_crops(np.asarray(image.convert('L')), a)
            if (i + 1) % 24 == 0 or i + 1 == size:
                x.flush()
                y.flush()
                atomic_json(status, {'next': i + 1, 'complete': False})
                print(f'crop {split} {i + 1}/{size}', flush=True)
        del x, y
        (OUT / f'{split}-boards.json').write_text(json.dumps(group))
        atomic_json(status, {'next': size, 'complete': True, 'hashes': {p.name: file_hash(p) for p in paths}})

def arrays(split):
    marker = OUT / f'cache-{split}.json'
    state = json.loads(marker.read_text(encoding='utf-8'))
    if not state['complete']:
        raise ValueError('cache is incomplete')
    for name, digest in state['hashes'].items():
        if file_hash(OUT / name) != digest:
            raise ValueError('cache integrity')
    x = np.load(OUT / f'{split}-x.npy', mmap_mode='r').reshape(-1, 42, 42)
    y = np.load(OUT / f'{split}-y.npy', mmap_mode='r').reshape(-1)
    return (x, y)

def features():
    for split in ('train', 'validation'):
        x, _ = arrays(split)
        path = OUT / f'{split}-hog.npy'
        marker = OUT / f'hog-{split}.json'
        state = json.loads(marker.read_text(encoding='utf-8')) if marker.exists() else {'next': 0}
        if state.get('complete'):
            if file_hash(path) != state['sha256']:
                raise ValueError('HOG integrity')
            continue
        h = np.lib.format.open_memmap(path, mode='r+' if state['next'] else 'w+', dtype=np.float32, shape=(len(x), 900))
        for i in range(state['next'], len(x), 1944):
            stop = min(i + 1944, len(x))
            h[i:stop] = hog_features(x[i:stop])
            h.flush()
            atomic_json(marker, {'next': stop, 'complete': False})
            print(f'hog {split} {stop}/{len(x)}', flush=True)
        del h
        atomic_json(marker, {'next': len(x), 'complete': True, 'sha256': file_hash(path)})

def evaluate(y, pred, path):
    from sklearn.metrics import confusion_matrix
    result = metrics(y, pred)
    result['confusion_labels'] = [-1] + list(range(10))
    result['confusion_matrix'] = confusion_matrix(y, pred, labels=result['confusion_labels']).tolist()
    result['abstentions'] = int((np.asarray(pred) == -1).sum())
    boards_path = OUT / 'validation-boards.json'
    if boards_path.exists():
        boards = json.loads(boards_path.read_text(encoding='utf-8'))
        correct = np.asarray(y).reshape(-1, 81) == np.asarray(pred).reshape(-1, 81)
        result['by_group'] = {}
        for field in ('font_id', 'variant_id'):
            for value in sorted({r[field] for r in boards}):
                indices = [i for i, r in enumerate(boards) if r[field] == value]
                result['by_group'][f'{field}/{value}'] = {'images': len(indices), 'cell_accuracy': float(correct[indices].mean()), 'board_exact': float(correct[indices].all(1).mean())}
    np.save(path.with_suffix('.predictions.npy'), np.asarray(pred, dtype=np.int8))
    atomic_json(path, result)
    return result

def svm():
    import joblib
    from sklearn.svm import LinearSVC
    from threadpoolctl import threadpool_limits
    _, y = arrays('train')
    _, vy = arrays('validation')
    matrices = []
    for split in ('train', 'validation'):
        state = json.loads((OUT / f'hog-{split}.json').read_text(encoding='utf-8'))
        p = OUT / f'{split}-hog.npy'
        if not state['complete'] or file_hash(p) != state['sha256']:
            raise ValueError('HOG not verified')
        matrices.append(np.load(p, mmap_mode='r'))
    for c in (0.1, 1.0, 10.0):
        path = OUT / f'svm-C{c}.json'
        if path.exists() and path.with_suffix('.joblib').exists():
            saved = json.loads(path.read_text(encoding='utf-8'))
            if saved.get('complete') and file_hash(path.with_suffix('.joblib')) == saved.get('model_sha256'):
                continue
        started = time.perf_counter()
        model = LinearSVC(C=c, dual=False, max_iter=2000, random_state=SEED, class_weight='balanced')
        with threadpool_limits(limits=2):
            model.fit(matrices[0], y)
            prediction = model.predict(matrices[1])
        result = evaluate(vy, prediction, path)
        joblib.dump(model, path.with_suffix('.joblib'))
        result.update({'seconds': time.perf_counter() - started, 'C': c, 'iterations': int(model.n_iter_), 'converged': int(model.n_iter_) < 2000, 'complete': True, 'model_sha256': file_hash(path.with_suffix('.joblib'))})
        atomic_json(path, result)
        print(f"SVM C={c} board={result['board_exact']:.6f}", flush=True)

def save_checkpoint(path, state):
    import torch
    tmp = path.with_suffix('.tmp')
    torch.save(state, tmp)
    os.replace(tmp, path)

def cnn(lr):
    import torch
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    x, y = arrays('train')
    vx, vy = arrays('validation')
    model = make_cnn()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0001)
    prefix = OUT / f'cnn-lr{lr}'
    latest = prefix.with_suffix(prefix.suffix + '.latest.pt')
    best_path = prefix.with_suffix(prefix.suffix + '.best.pt')
    identity = {'plan': plan(), 'lr': lr, 'source_sha256': file_hash(Path(__file__)), 'model_source_sha256': file_hash(ROOT / 'src/benchmark_recognition.py')}
    epoch, stale, best = (0, 0, (-1.0, -1.0))
    generator = torch.Generator().manual_seed(SEED)
    if latest.exists():
        state = torch.load(latest, weights_only=True)
        if state['identity'] != identity:
            raise ValueError('checkpoint identity differs')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng'])
        generator.set_state(state['shuffle_rng'])
        epoch, stale, best = (state['epoch'], state['stale'], tuple(state['best']))
        if state.get('is_best'):
            save_checkpoint(best_path, state)
    for e in range(epoch, identity['plan']['epochs']):
        if stale >= 2:
            break
        model.train()
        order = torch.randperm(len(x), generator=generator)
        start = time.perf_counter()
        train_loss_sum = 0.0
        for i in range(0, len(x), 128):
            ix = order[i:i + 128].numpy()
            batch = torch.from_numpy(x[ix].astype(np.float32)[:, None]) / 255
            target = torch.from_numpy(y[ix].astype(np.int64))
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(batch), target)
            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss.detach()) * len(ix)
            if i % 12800 == 0:
                print(f'cnn lr={lr} epoch={e + 1} cells={i}/{len(x)} loss={float(loss.detach()):.5f}', flush=True)
        model.eval()
        pred = []
        probability_batches = []
        validation_loss_sum = 0.0
        with torch.inference_mode():
            for i in range(0, len(vx), 256):
                batch = torch.from_numpy(np.array(vx[i:i + 256], dtype=np.float32)[:, None]) / 255
                logits = model(batch)
                target = torch.from_numpy(np.asarray(vy[i:i + 256], dtype=np.int64).copy())
                validation_loss_sum += float(torch.nn.functional.cross_entropy(logits, target, reduction='sum'))
                probability_batches.append(logits.softmax(1).numpy())
                pred.extend(logits.argmax(1).tolist())
        report_path = OUT / f'cnn-lr{lr}-epoch{e + 1}.json'
        result = evaluate(vy, pred, report_path)
        result['training_loss'] = train_loss_sum / len(x)
        result['validation_loss'] = validation_loss_sum / len(vx)
        result['epoch_seconds'] = time.perf_counter() - start
        probability_path = OUT / f'cnn-lr{lr}-epoch{e + 1}.probabilities.npy'
        np.save(probability_path, np.concatenate(probability_batches).astype(np.float32))
        result['probabilities_sha256'] = file_hash(probability_path)
        atomic_json(report_path, result)
        score = (result['board_exact'], result['macro_f1'])
        improved = score > best
        if improved:
            best, stale = (score, 0)
        else:
            stale += 1
        state = {'identity': identity, 'epoch': e + 1, 'stale': stale, 'best': best, 'is_best': improved, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'rng': torch.get_rng_state(), 'shuffle_rng': generator.get_state()}
        save_checkpoint(latest, state)
        if improved:
            save_checkpoint(best_path, state)
        print(f'epoch {e + 1} seconds={time.perf_counter() - start:.1f} board={score[0]:.6f}', flush=True)

def ocr():
    import easyocr
    reader = easyocr.Reader(['en'], gpu=False, detector=False, model_storage_directory=str(ROOT / 'artifacts/stage5b/easyocr-weights'), download_enabled=False, verbose=False)
    x, y = arrays('validation')
    path = OUT / 'ocr-progress.json'
    state = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'predictions': [], 'seconds': 0.0}
    p = state['predictions']
    start = time.perf_counter()
    for i in range(len(p), len(x)):
        out = reader.recognize(np.array(x[i]), horizontal_list=[[0, 42, 0, 42]], free_list=[], allowlist='123456789', decoder='greedy', batch_size=1, workers=0, detail=1, paragraph=False)
        strings = [str(r[1]).strip() for r in out if str(r[1]).strip()]
        p.append(0 if not strings else int(strings[0]) if len(strings) == 1 and len(strings[0]) == 1 and (strings[0] in '123456789') else -1)
        if (i + 1) % 81 == 0:
            atomic_json(path, {'predictions': p, 'seconds': state['seconds'] + time.perf_counter() - start})
            print(f'OCR cells {i + 1}/{len(x)}', flush=True)
    result = evaluate(y, p, OUT / 'easyocr.json')
    result['seconds'] = state['seconds'] + time.perf_counter() - start
    atomic_json(OUT / 'easyocr.json', result)

def smoke():
    import tempfile
    import torch
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    model = make_cnn()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    x = torch.rand(8, 1, 42, 42)
    y = torch.arange(8)
    loss = torch.nn.functional.cross_entropy(model(x), y)
    loss.backward()
    optimizer.step()
    with tempfile.TemporaryDirectory(dir=OUT) as directory:
        p = Path(directory) / 'checkpoint.pt'
        save_checkpoint(p, {'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'rng': torch.get_rng_state()})
        restored = make_cnn()
        restored.load_state_dict(torch.load(p, weights_only=True)['model'])
        model.eval()
        restored.eval()
        if not torch.equal(model(x), restored(x)):
            raise ValueError('checkpoint replay')
    print('SMOKE PASS: eight generated tensors, one optimizer step, exact checkpoint restore')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'cache', 'features', 'svm', 'cnn', 'ocr', 'smoke'))
    parser.add_argument('--lr', type=float, choices=(0.001, 0.002), default=0.001)
    parser.add_argument('--authorized-local-run', action='store_true')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.action not in ('plan', 'smoke') and (not args.authorized_local_run):
        parser.error('Heavy local jobs require explicit owner approval and --authorized-local-run')
    if args.action not in ('plan', 'smoke') and (not args.worker):
        import subprocess
        import sys
        import psutil
        env = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
        child = subprocess.Popen([sys.executable, '-m', 'src.stage5c_experiments', args.action, '--lr', str(args.lr), '--authorized-local-run', '--worker'], env=env)
        started = time.monotonic()
        peak_rss = 0
        try:
            while child.poll() is None:
                process = psutil.Process(child.pid)
                children = process.children(recursive=True)
                memory = process.memory_info().rss + sum((p.memory_info().rss for p in children if p.is_running()))
                peak_rss = max(peak_rss, memory)
                if time.monotonic() - started > 7200 or memory > 4 * 1024 ** 3:
                    for p in children:
                        p.kill()
                    child.kill()
                    child.wait()
                    raise SystemExit('Stopped at two-hour/4-GiB cap. Resume from durable progress.')
                time.sleep(0.5)
        except KeyboardInterrupt:
            for p in psutil.Process(child.pid).children(recursive=True):
                p.kill()
            child.kill()
            child.wait()
            raise
        resource_name = f'resources-{args.action}' + (f'-lr{args.lr}' if args.action == 'cnn' else '')
        atomic_json(OUT / f'{resource_name}.json', {
            'wall_seconds': time.monotonic() - started,
            'sampled_peak_tree_rss_bytes': peak_rss,
            'sampling_seconds': 0.5, 'return_code': child.returncode,
        })
        raise SystemExit(child.returncode)
    plan()
    if args.action == 'plan':
        print(json.dumps(plan(), indent=2))
    elif args.action == 'cnn':
        cnn(args.lr)
    else:
        globals()[args.action]()
if __name__ == '__main__':
    main()
