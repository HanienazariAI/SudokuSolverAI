"""Bounded CPU feasibility jobs. Training is limited to the Stage 5B subset and one CNN epoch."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import warnings

from src.recognition_crops import OUTPUT, SEED, VERSION, VARIANTS, atomic_json, file_hash

TASKS = ("cache", "svm", "cnn", "easyocr", "mobile", "inference")


def load_arrays(split):
    import numpy as np
    return (np.load(OUTPUT / f"{split}-x.npy", mmap_mode="r").reshape(-1, 42, 42),
            np.load(OUTPUT / f"{split}-y.npy", mmap_mode="r").reshape(-1))


def metrics(labels, predictions):
    import numpy as np
    from sklearn.metrics import classification_report, balanced_accuracy_score
    a, b = np.asarray(labels), np.asarray(predictions)
    report = classification_report(a, b, labels=list(range(10)), output_dict=True, zero_division=0)
    return {"cell_accuracy": float((a == b).mean()),
            "board_exact": float((a.reshape(-1, 81) == b.reshape(-1, 81)).all(axis=1).mean()),
            "macro_f1": report["macro avg"]["f1-score"],
            "balanced_accuracy": balanced_accuracy_score(a, b),
            "blank_to_digit": int(((a == 0) & (b != 0)).sum()),
            "digit_to_blank": int(((a != 0) & (b == 0)).sum()),
            "per_class": report, "prediction_sha256": hashlib.sha256(b.astype("int8").tobytes()).hexdigest()}


def latency(call, warmups=3, repeats=10):
    import numpy as np
    for _ in range(warmups):
        call()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        call()
        samples.append(time.perf_counter() - start)
    return {"median_ms": float(np.median(samples) * 1000),
            "p95_ms": float(np.percentile(samples, 95) * 1000), "samples": repeats}


def cache_job():
    import numpy as np
    from PIL import Image
    from src.recognition_crops import DATASET, annotation_crops
    result = {}
    for split in ("train", "validation"):
        start = time.perf_counter()
        x, y = load_arrays(split)
        result[split] = {"scan_seconds": time.perf_counter() - start,
                         "crops": len(x), "bytes": x.nbytes + y.nbytes}
        start = time.perf_counter()
        result[split]["pixel_sum"] = int(x.sum(dtype=np.uint64))
        result[split]["scan_seconds"] = time.perf_counter() - start
    boards = json.loads((OUTPUT / "train-boards.json").read_text())
    train_x, train_y = load_arrays("train")
    seen = set()
    crops = []
    start = time.perf_counter()
    for i, record in enumerate(boards):
        key = record["font_id"], record["variant_id"]
        if key in seen:
            continue
        seen.add(key)
        ann = json.loads((DATASET / record["annotation_path"]).read_text())
        with Image.open(DATASET / record["image_path"]) as image:
            extracted, labels = annotation_crops(np.asarray(image.convert("L")), ann)
        if not np.array_equal(extracted, train_x[i * 81:(i + 1) * 81]) or not np.array_equal(labels, train_y[i * 81:(i + 1) * 81]):
            raise ValueError("Fresh crop extraction differs from cache")
        crops.append(extracted)
    result["reextract_18_boards_seconds"] = time.perf_counter() - start
    path = OUTPUT / "cache-io-probe.npy"
    start = time.perf_counter()
    np.save(path, np.stack(crops))
    result["probe_write_seconds"] = time.perf_counter() - start
    start = time.perf_counter()
    loaded = np.load(path)
    result["probe_read_seconds"] = time.perf_counter() - start
    result["probe_bytes"] = path.stat().st_size
    result["reextraction_exact"] = bool(np.array_equal(loaded, np.stack(crops)))
    return result


def hog_features(images):
    import numpy as np
    from skimage.feature import hog
    return np.asarray([hog(im, orientations=9, pixels_per_cell=(7, 7), cells_per_block=(2, 2),
                           block_norm="L2-Hys", feature_vector=True) for im in images], dtype=np.float32)


def svm_job():
    import joblib
    import numpy as np
    from sklearn.svm import LinearSVC
    from sklearn.exceptions import ConvergenceWarning
    result, arrays = {}, {}
    for split in ("train", "validation"):
        x, y = load_arrays(split)
        start = time.perf_counter()
        h = hog_features(x)
        result[f"{split}_hog_seconds"] = time.perf_counter() - start
        arrays[split] = h, y
    x, y = arrays["train"]
    model = LinearSVC(C=1.0, dual=False, max_iter=2000, random_state=SEED, class_weight="balanced")
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(x, y)
    result["fit_seconds"] = time.perf_counter() - start
    result["warnings"] = [str(w.message) for w in caught]
    result["iterations"] = int(model.n_iter_)
    start = time.perf_counter()
    pred = model.predict(arrays["validation"][0])
    result["validation_seconds"] = time.perf_counter() - start
    result["metrics"] = metrics(arrays["validation"][1], pred)
    board = load_arrays("validation")[0][:81]
    result["board_end_to_end_latency"] = latency(lambda: model.predict(hog_features(board)))
    path = OUTPUT / "bench-svm.joblib"
    start = time.perf_counter()
    joblib.dump(model, path)
    restored = joblib.load(path)
    result["checkpoint_seconds"] = time.perf_counter() - start
    if not np.array_equal(pred, restored.predict(arrays["validation"][0])):
        raise ValueError("SVM restore changed predictions")
    result["checkpoint_bytes"] = path.stat().st_size
    result["hog_shape"] = list(x.shape)
    result["configuration"] = {"C": 1.0, "class_weight": "balanced_train_only", "max_iter": 2000,
                               "hog_orientations": 9, "hog_cell_px": 7, "hog_blocks": [2, 2], "features": 900}
    return result


def make_cnn():
    import torch.nn as nn
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(), nn.Dropout(.15),
        nn.Linear(64 * 3 * 3, 10),
    )


def cnn_job():
    import numpy as np
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    x, y = load_arrays("train")
    vx, vy = load_arrays("validation")
    model = make_cnn()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.0001)
    order_rng = torch.Generator().manual_seed(SEED)
    order = torch.randperm(len(x), generator=order_rng)
    start = time.perf_counter()
    losses = []
    for step, offset in enumerate(range(0, len(x), 128)):
        idx = order[offset:offset + 128].numpy()
        xb = torch.from_numpy(x[idx].astype(np.float32)[:, None]) / 255
        yb = torch.from_numpy(y[idx].astype(np.int64))
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(xb), yb)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
        if step == 3:
            estimated = (time.perf_counter() - start) / 4 * ((len(x) + 127) // 128)
            print(json.dumps({"cnn_epoch_estimate_seconds_after_4_batches": estimated}), flush=True)
            if estimated > 150:
                raise RuntimeError(f"Predicted epoch {estimated:.1f}s exceeds 150s feasibility budget")
    train_seconds = time.perf_counter() - start
    model.eval()
    start = time.perf_counter()
    predictions = []
    with torch.inference_mode():
        for offset in range(0, len(vx), 256):
            batch = torch.from_numpy(np.array(vx[offset:offset + 256], dtype=np.float32)[:, None]) / 255
            predictions.extend(model(batch).argmax(1).tolist())
    validation_seconds = time.perf_counter() - start
    path = OUTPUT / "bench-cnn.pt"
    start = time.perf_counter()
    torch.save({"epoch": 1, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "torch_rng": torch.get_rng_state(), "order_rng": order_rng.get_state(),
                "subset_sha256": file_hash(ROOT_SUBSET), "seed": SEED,
                "crop_version": VERSION}, path)
    restored = make_cnn()
    state = torch.load(path, weights_only=True)
    restored.load_state_dict(state["model"])
    restored.eval()
    board = torch.from_numpy(np.array(vx[:81], dtype=np.float32)[:, None]) / 255
    with torch.inference_mode():
        if not torch.equal(model(board), restored(board)):
            raise ValueError("CNN restored checkpoint logits differ")
    checkpoint_seconds = time.perf_counter() - start
    with torch.inference_mode():
        board_latency = latency(lambda: model(board))
    return {"training_seconds": train_seconds, "validation_seconds": validation_seconds,
            "checkpoint_and_restore_seconds": checkpoint_seconds, "mean_train_loss": float(np.mean(losses)),
            "parameters": sum(p.numel() for p in model.parameters()), "checkpoint_bytes": path.stat().st_size,
            "metrics": metrics(vy, predictions), "board_model_latency": board_latency,
            "configuration": {"epochs": 1, "batch": 128, "learning_rate": .002, "weight_decay": .0001,
                               "dropout": .15, "class_weights": None, "threads": 2, "seed": SEED}}


def ocr_job():
    import easyocr
    import numpy as np
    weights_dir = OUTPUT / "easyocr-weights"
    weights_dir.mkdir(exist_ok=True)
    start = time.perf_counter()
    reader = easyocr.Reader(["en"], gpu=False, detector=False, recognizer=True,
                            model_storage_directory=str(weights_dir),
                            user_network_directory=str(weights_dir / "user"), verbose=False)
    load_seconds = time.perf_counter() - start
    x, y = load_arrays("validation")
    boards = json.loads((OUTPUT / "validation-boards.json").read_text())
    cases = []
    for font in ("roboto", "liberation_serif", "dejavu_sans_mono"):
        for digit in range(10):
            variant = VARIANTS[digit % 6]
            idx = next(i * 81 + j for i, b in enumerate(boards) if b["font_id"] == font and b["variant_id"] == variant
                       for j in range(81) if int(y[i * 81 + j]) == digit)
            cases.append(idx)
    cases.extend(range(81))
    predictions, times, raw = [], [], []
    start = time.perf_counter()
    for idx in cases:
        t = time.perf_counter()
        # Known cell boundary, recognition-only OCR, no detector or ground-truth digit position.
        output = reader.recognize(np.array(x[idx]), horizontal_list=[[0, 42, 0, 42]],
                                  free_list=[], decoder="greedy", allowlist="123456789",
                                  detail=1, paragraph=False, batch_size=1, workers=0)
        times.append(time.perf_counter() - t)
        strings = [str(r[1]).strip() for r in output if str(r[1]).strip()]
        pred = 0 if not strings else int(strings[0]) if len(strings) == 1 and strings[0] in "123456789" and len(strings[0]) == 1 else -1
        predictions.append(pred)
        raw.append({"index": int(idx), "truth": int(y[idx]), "strings": strings, "prediction": pred,
                    "confidence": [float(r[2]) for r in output]})
    return {"model_load_download_seconds": load_seconds, "inference_seconds": time.perf_counter() - start,
            "cells": len(cases), "unique_cells": len(set(cases)), "cell_accuracy": float(np.mean(y[cases] == predictions)),
            "single_board_exact": bool(np.array_equal(y[:81], predictions[30:])),
            "one_board_sequential_seconds": sum(times[30:]), "abstentions": predictions.count(-1),
            "per_cell_median_ms": float(np.median(times) * 1000), "raw_cases": raw,
            "weights": {p.name: {"sha256": file_hash(p), "bytes": p.stat().st_size} for p in weights_dir.glob("*.pth")},
            "configuration": {"gpu": False, "detector": False, "recognizer": "english_g2",
                               "decoder": "greedy", "allowlist": "123456789", "workers": 0,
                               "empty": 0, "ambiguous": -1, "selection": "10_classes_x3fonts_plus_first_validation_board"}}


def mobile_job():
    import torch
    from torchvision.models import mobilenet_v3_small
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    model = mobilenet_v3_small(weights=None).eval()
    result = {"weights": None, "meaning": "architecture-only CPU cost, no accuracy or transfer learning measured",
              "parameters": sum(p.numel() for p in model.parameters()), "sizes": {}}
    with torch.inference_mode():
        raw = torch.ones((81, 1, 42, 42))
        for size in (42, 96, 224):
            def prepare_batch():
                resized = torch.nn.functional.interpolate(raw, size=(size, size),
                                                         mode="bilinear", align_corners=False)
                rgb = resized.repeat(1, 3, 1, 1)
                mean = torch.tensor([.485, .456, .406]).reshape(1, 3, 1, 1)
                std = torch.tensor([.229, .224, .225]).reshape(1, 3, 1, 1)
                return (rgb - mean) / std
            batch = prepare_batch()
            result["sizes"][str(size)] = {
                "forward": latency(lambda: model(batch), warmups=1, repeats=3),
                "resize_rgb_normalize": latency(prepare_batch, warmups=1, repeats=3),
                "complete": latency(lambda: model(prepare_batch()), warmups=1, repeats=3),
            }
    return result


def inference_job():
    import io
    import joblib
    import numpy as np
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    svm = joblib.load(OUTPUT / "bench-svm.joblib")
    cnn = make_cnn()
    cnn.load_state_dict(torch.load(OUTPUT / "bench-cnn.pt", weights_only=True)["model"])
    cnn.eval()
    board = np.array(load_arrays("validation")[0][:81], copy=True)
    def cnn_from_pixels():
        return cnn(torch.from_numpy(board.astype(np.float32)[:, None]) / 255).argmax(1).numpy()
    with torch.inference_mode():
        result = {
            "input": "same first Validation board, 81 uint8 grayscale crops",
            "svm_hog_plus_predict": latency(lambda: svm.predict(hog_features(board))),
            "cnn_normalize_plus_predict": latency(cnn_from_pixels),
        }
    payload = io.BytesIO()
    torch.save(cnn.state_dict(), payload)
    result["cnn_inference_state_bytes"] = len(payload.getvalue())
    return result


ROOT_SUBSET = Path(__file__).resolve().parents[1] / "metadata/manifests/stage5b-benchmark-puzzles.csv"


def worker(task):
    import psutil
    import cv2
    cv2.setNumThreads(1)
    process = psutil.Process()
    peak = [process.memory_info().rss]
    stop = threading.Event()
    def sample():
        while not stop.wait(.02):
            peak[0] = max(peak[0], process.memory_info().rss)
    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    cpu_start, started = process.cpu_times(), time.perf_counter()
    versions = {}
    try:
        for package in ("numpy", "Pillow", "opencv-python-headless", "torch", "torchvision",
                        "easyocr", "scikit-learn", "scikit-image", "psutil"):
            versions[package] = importlib.metadata.version(package)
        cache_report = json.loads((OUTPUT / "cache-complete.json").read_text())
        if file_hash(ROOT_SUBSET) != cache_report["config"]["subset_manifest_sha256"]:
            raise ValueError("subset hash differs from cache")
        for name, digest in cache_report["files"].items():
            if file_hash(OUTPUT / name) != digest:
                raise ValueError("cache hash mismatch")
        result = {"cache": cache_job, "svm": svm_job, "cnn": cnn_job,
                  "easyocr": ocr_job, "mobile": mobile_job, "inference": inference_job}[task]()
        status = "complete"
    except Exception as exc:
        result, status = {"error": f"{type(exc).__name__}: {exc}"}, "failed"
    finally:
        stop.set()
        sampler.join()
    cpu_end = process.cpu_times()
    report = {"task": task, "status": status, "result": result,
              "wall_seconds": time.perf_counter() - started,
              "cpu_seconds": cpu_end.user + cpu_end.system - cpu_start.user - cpu_start.system,
              "peak_rss_bytes": peak[0], "versions": versions, "python": sys.version,
              "subset_sha256": file_hash(ROOT_SUBSET), "seed": SEED, "threads": 2}
    atomic_json(OUTPUT / f"benchmark-{task}.json", report)
    print(json.dumps(report, indent=2), flush=True)
    return 0 if status == "complete" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--timeout", type=int, default=180, help="Per-process wall-clock cap, maximum 240 seconds")
    args = parser.parse_args()
    if not 1 <= args.timeout <= 240:
        parser.error("timeout must be in 1..240 seconds")
    if args.worker:
        raise SystemExit(worker(args.task))
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
               EASYOCR_MODULE_PATH=str(OUTPUT / "easyocr-runtime"))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    log = OUTPUT / f"benchmark-{args.task}.log"
    try:
        import psutil
        with log.open("w", encoding="utf-8") as stream:
            result = subprocess.Popen([sys.executable, "-m", "src.benchmark_recognition",
                                       "--task", args.task, "--worker"], env=env, stdout=stream,
                                      stderr=subprocess.STDOUT)
            started = time.monotonic()
            while result.poll() is None:
                try:
                    parent = psutil.Process(result.pid)
                    memory = parent.memory_info().rss + sum(
                        child.memory_info().rss for child in parent.children(recursive=True))
                except psutil.NoSuchProcess:
                    memory = 0
                if time.monotonic() - started > args.timeout or memory > 4 * 1024**3:
                    for child in psutil.Process(result.pid).children(recursive=True):
                        child.kill()
                    result.kill()
                    result.wait()
                    atomic_json(OUTPUT / f"benchmark-{args.task}.json",
                                {"task": args.task, "status": "resource_limit", "wall_limit_seconds": args.timeout,
                                 "memory_limit_bytes": 4 * 1024**3, "observed_rss_bytes": memory, "log": str(log)})
                    print(f"Stopped {args.task} at its resource cap. See {log}.")
                    raise SystemExit(2)
                time.sleep(.1)
        print(log.read_text(encoding="utf-8"))
        raise SystemExit(result.returncode)
    except KeyboardInterrupt:
        if "result" in locals() and result.poll() is None:
            for child in psutil.Process(result.pid).children(recursive=True):
                child.kill()
            result.kill()
            result.wait()
        raise


if __name__ == "__main__":
    main()
