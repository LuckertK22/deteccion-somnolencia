"""
Mide el tiempo de cómputo de cada etapa del sistema (en CPU).

Uso:
    python src/benchmark.py --video data/videos/sesion.mp4
    python src/benchmark.py                 # usa la webcam

Etapas medidas por frame: (1) MediaPipe Face Landmarker + EAR/MAR + recorte
de ojos, (2) CNN sobre el par de ojos, (3) lógica temporal. Se descartan los
primeros 30 frames (calentamiento) y se reporta la media y el percentil 95.
Salidas: results/benchmark.json y paper/generated/macros_bench.tex.
"""
import argparse
import json
import platform
import time

import cv2
import numpy as np
import torch

import config as C
from detector import DrowsinessDetector
from eye_cnn import EyeStateClassifier
from evaluate_videos import save_tex
from landmarks import FaceAnalyzer
from process_video import resize_for_processing

WARMUP = 30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=None)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--frames", type=int, default=400)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video if args.video else args.camera)
    if not cap.isOpened():
        raise SystemExit("No se pudo abrir la fuente de video.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    analyzer, classifier, det = FaceAnalyzer(), EyeStateClassifier(), DrowsinessDetector("fusion")

    t_lm, t_cnn, t_det = [], [], []
    i = 0
    while len(t_lm) < args.frames + WARMUP:
        ok, frame = cap.read()
        if not ok:
            if not args.video:
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)      # repetir el video si es corto
            continue
        frame = resize_for_processing(frame)
        t = i / fps
        i += 1
        a = time.perf_counter()
        obs = analyzer.analyze(frame, int(t * 1000))
        b = time.perf_counter()
        if obs is None:
            continue
        eyes = [e for e in (obs.eye_left, obs.eye_right) if e is not None]
        p = classifier.predict(eyes)
        c = time.perf_counter()
        det.update(t, obs.ear, obs.mar, float(p.mean()) if len(p) else None)
        d = time.perf_counter()
        t_lm.append(b - a); t_cnn.append(c - b); t_det.append(d - c)
    cap.release()
    analyzer.close()
    if len(t_lm) <= WARMUP:
        raise SystemExit("No se detectó un rostro en suficientes frames.")

    ms = lambda v: np.array(v[WARMUP:]) * 1000
    lm, cn, dt = ms(t_lm), ms(t_cnn), ms(t_det)
    total = lm + cn + dt
    res = {
        "frames": int(len(lm)),
        "resolution": f"{frame.shape[1]}x{frame.shape[0]}",
        "cpu": platform.processor() or platform.machine(),
        "torch_threads": torch.get_num_threads(),
        "ms_landmarks": float(lm.mean()), "ms_landmarks_p95": float(np.percentile(lm, 95)),
        "ms_cnn": float(cn.mean()), "ms_cnn_p95": float(np.percentile(cn, 95)),
        "ms_detector": float(dt.mean()),
        "ms_total": float(total.mean()), "ms_total_p95": float(np.percentile(total, 95)),
        "fps": float(1000 / total.mean()),
    }
    (C.RESULTS_DIR / "benchmark.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    macros = {
        "MsLandmarks": f"{res['ms_landmarks']:.1f}", "MsCnn": f"{res['ms_cnn']:.1f}",
        "MsDetector": f"{res['ms_detector']:.2f}", "MsTotal": f"{res['ms_total']:.1f}",
        "MsTotalPn": f"{res['ms_total_p95']:.1f}", "FpsSistema": f"{res['fps']:.0f}",
        "BenchRes": res["resolution"].replace("x", r"$\times$"),
    }
    save_tex(C.PAPER_GEN_DIR / "macros_bench.tex",
             "\n".join(rf"\newcommand{{\{k}}}{{{v}}}" for k, v in macros.items()) + "\n")

    print(f"{res['frames']} frames a {res['resolution']}")
    print(f"MediaPipe + EAR/MAR: {res['ms_landmarks']:.1f} ms (p95 {res['ms_landmarks_p95']:.1f})")
    print(f"CNN (par de ojos):   {res['ms_cnn']:.1f} ms (p95 {res['ms_cnn_p95']:.1f})")
    print(f"Lógica temporal:     {res['ms_detector']:.2f} ms")
    print(f"Total: {res['ms_total']:.1f} ms  ->  {res['fps']:.0f} FPS")


if __name__ == "__main__":
    main()
