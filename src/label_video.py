"""
Herramienta de etiquetado manual para videos externos (internet, YawDD, etc.).

Uso:
    python src/label_video.py data/videos/clip1.mp4

Funciona como un "pincel" temporal: al activar una etiqueta, todos los frames
que se reproduzcan quedan marcados con ella hasta desactivarla.

Controles:
    c        activar/desactivar pincel "closed" (ojos cerrados)
    y        activar/desactivar pincel "yawn"   (bostezo)
    i        activar/desactivar pincel "ignore" (tramo ambiguo)
    z        activar/desactivar borrador (quita todas las etiquetas)
    ESPACIO  pausa / reanudar
    a / d    retroceder / avanzar 1 frame (en pausa) o 2 s (reproduciendo)
    - / +    velocidad de reproducción (0.25x ... 2x)
    s        guardar     q  guardar y salir     ESC  salir sin guardar

Se recomienda etiquetar a 0.5x. Si ya existe <video>_labels.csv se carga
para poder corregirlo.
"""
import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np

LABELS = {"c": "closed", "y": "yawn", "i": "ignore"}
COLORS = {"closed": (0, 0, 255), "yawn": (0, 165, 255), "ignore": (255, 200, 0)}
SPEEDS = [0.25, 0.5, 1.0, 2.0]


def labels_to_segments(masks, fps):
    segs = []
    for label, m in masks.items():
        idx = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0]))
        for a, b in zip(idx[::2], idx[1::2]):
            segs.append((a / fps, b / fps, label))
    return sorted(segs)


def load_segments(path, masks, fps):
    if not path.exists():
        return
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            a, b = int(round(float(r["start"]) * fps)), int(round(float(r["end"]) * fps))
            if r["label"] in masks:
                masks[r["label"]][a:b] = True


def save(path, masks, fps):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["start", "end", "label"])
        for a, b, lab in labels_to_segments(masks, fps):
            w.writerow([f"{a:.3f}", f"{b:.3f}", lab])
    print(f"Etiquetas guardadas en {path}")


def timeline(width, masks, pos, n):
    bar = np.full((24, width, 3), 40, np.uint8)
    for lab, m in masks.items():
        cols = np.flatnonzero(m) * width // max(n, 1)
        bar[4:20, cols] = COLORS[lab]
    x = pos * width // max(n, 1)
    bar[:, max(0, x - 1):x + 1] = 255
    return bar


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    args = ap.parse_args()

    cap = cv2.VideoCapture(str(args.video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:                               # se carga en memoria (clips cortos)
        ok, f = cap.read()
        if not ok:
            break
        h, w = f.shape[:2]
        if w > 960:
            f = cv2.resize(f, (960, int(h * 960 / w)))
        frames.append(f)
    cap.release()
    n = len(frames)
    if n == 0:
        raise SystemExit("No se pudo leer el video.")

    out_path = args.video.with_name(args.video.stem + "_labels.csv")
    masks = {lab: np.zeros(n, bool) for lab in LABELS.values()}
    load_segments(out_path, masks, fps)

    pos, paused, speed_i, brush = 0, True, 1, None
    last = time.perf_counter()
    while True:
        if brush == "erase":
            for m in masks.values():
                m[pos] = False
        elif brush:
            masks[brush][pos] = True

        view = frames[pos].copy()
        active = [lab for lab, m in masks.items() if m[pos]]
        cv2.putText(view, f"{pos / fps:7.2f}s  frame {pos}/{n - 1}  {SPEEDS[speed_i]}x"
                    f"{'  PAUSA' if paused else ''}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(view, f"Pincel: {brush or '-'}   Frame: {', '.join(active) or 'normal'}",
                    (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS.get(brush, (0, 255, 0)), 2)
        view = np.vstack([view, timeline(view.shape[1], masks, pos, n)])
        cv2.imshow("Etiquetado", view)

        delay = max(1, int(1000 / (fps * SPEEDS[speed_i]) - (time.perf_counter() - last) * 1000))
        key = cv2.waitKey(0 if paused else delay) & 0xFF
        last = time.perf_counter()

        if key == 27:
            break
        if key == ord("q"):
            save(out_path, masks, fps)
            break
        if key == ord("s"):
            save(out_path, masks, fps)
        elif key == ord(" "):
            paused = not paused
        elif chr(key) in LABELS:
            brush = None if brush == LABELS[chr(key)] else LABELS[chr(key)]
        elif key == ord("z"):
            brush = None if brush == "erase" else "erase"
        elif key in (ord("-"), ord("_")):
            speed_i = max(0, speed_i - 1)
        elif key in (ord("+"), ord("=")):
            speed_i = min(len(SPEEDS) - 1, speed_i + 1)
        elif key == ord("a"):
            pos = max(0, pos - (1 if paused else int(2 * fps)))
            continue
        elif key == ord("d"):
            pos = min(n - 1, pos + (1 if paused else int(2 * fps)))
            continue

        if not paused:
            pos = min(n - 1, pos + 1)
            if pos == n - 1:
                paused = True
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
