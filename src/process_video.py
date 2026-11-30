"""
Extrae las señales por frame de uno o varios videos y las guarda en CSV.

Uso:
    python src/process_video.py                    # todos los videos de data/videos
    python src/process_video.py data/videos/x.mp4  # un video concreto

Para cada frame se guarda: t (s), si hay rostro, EAR (izq., der., medio),
MAR, p(cerrado) de la CNN y el tiempo de cómputo de cada etapa (ms).
El resultado se reutiliza en evaluate_videos.py sin volver a procesar.
"""
import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np

import config as C
from eye_cnn import EyeStateClassifier
from landmarks import FaceAnalyzer

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
FIELDS = ["frame", "t", "face", "ear", "ear_left", "ear_right", "mar",
          "p_cnn", "ms_landmarks", "ms_cnn"]


def frame_times(video: Path, n_frames: int, fps: float) -> np.ndarray:
    """Marcas de tiempo: del archivo <video>_timestamps.csv si existe (grabaciones
    propias con FPS variable) o, si no, frame / FPS."""
    ts_file = video.with_name(video.stem + "_timestamps.csv")
    if ts_file.exists():
        ts = np.loadtxt(ts_file, delimiter=",", skiprows=1, usecols=1, ndmin=1)
        if len(ts) >= n_frames:
            return ts[:n_frames]
    return np.arange(n_frames) / fps


def resize_for_processing(frame: np.ndarray, max_width: int = 960) -> np.ndarray:
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    s = max_width / w
    return cv2.resize(frame, (max_width, int(h * s)), interpolation=cv2.INTER_AREA)


def cache_path(video: Path) -> Path:
    return C.FRAMES_CACHE_DIR / f"{video.stem}.csv"


def process(video: Path, classifier=None, force=False) -> Path:
    out = cache_path(video)
    if out.exists() and not force and out.stat().st_mtime > video.stat().st_mtime \
            and out.stat().st_mtime > C.CNN_WEIGHTS.stat().st_mtime:
        print(f"[caché] {video.name}")
        return out

    # Un analizador nuevo por video: el seguimiento de MediaPipe en modo VIDEO
    # requiere marcas de tiempo crecientes desde el inicio de cada secuencia.
    analyzer = FaceAnalyzer()
    classifier = classifier or EyeStateClassifier()

    # Primera pasada: contar frames (CAP_PROP_FRAME_COUNT no es fiable en .webm)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    times = frame_times(video, n, fps)

    cap = cv2.VideoCapture(str(video))
    rows = []
    for i in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        frame = resize_for_processing(frame)
        t0 = time.perf_counter()
        obs = analyzer.analyze(frame, int(times[i] * 1000))
        t1 = time.perf_counter()
        row = {"frame": i, "t": f"{times[i]:.4f}", "face": int(obs is not None),
               "ms_landmarks": f"{(t1 - t0) * 1000:.2f}"}
        if obs is not None:
            eyes = [e for e in (obs.eye_left, obs.eye_right) if e is not None]
            p = classifier.predict(eyes)
            t2 = time.perf_counter()
            row.update(ear=f"{obs.ear:.4f}", ear_left=f"{obs.ear_left:.4f}",
                       ear_right=f"{obs.ear_right:.4f}", mar=f"{obs.mar:.4f}",
                       p_cnn=f"{p.mean():.4f}" if len(p) else "nan",
                       ms_cnn=f"{(t2 - t1) * 1000:.2f}")
        else:
            row.update(ear="nan", ear_left="nan", ear_right="nan", mar="nan",
                       p_cnn="nan", ms_cnn="nan")
        rows.append(row)
    cap.release()
    analyzer.close()

    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    face_rate = np.mean([r["face"] for r in rows]) if rows else 0
    print(f"[ok] {video.name}: {len(rows)} frames, rostro detectado en {face_rate:.1%}")
    return out


def load_signals(csv_path: Path) -> dict[str, np.ndarray]:
    data = np.genfromtxt(csv_path, delimiter=",", names=True, dtype=float)
    data = np.atleast_1d(data)
    return {k: data[k] for k in data.dtype.names}


def list_videos(folder: Path = C.VIDEOS_DIR) -> list[Path]:
    """Videos de la carpeta y sus subcarpetas (p. ej., data/videos/eyeblink8/)."""
    return sorted((p for p in folder.rglob("*") if p.suffix.lower() in VIDEO_EXTS),
                  key=lambda p: (str(p.parent), len(p.stem), p.stem))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="*", type=Path)
    ap.add_argument("--force", action="store_true", help="reprocesar aunque exista caché")
    args = ap.parse_args()
    videos = args.videos or list_videos()
    if not videos:
        raise SystemExit(f"No hay videos en {C.VIDEOS_DIR}")
    classifier = EyeStateClassifier()
    for v in videos:
        process(v, classifier, force=args.force)


if __name__ == "__main__":
    main()
