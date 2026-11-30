"""
Prepara el dataset Eyeblink8 (Fogelton & Benesova, 2018; licencia GPL-3) para
la evaluación del sistema.

Uso:
    python src/prepare_eyeblink8.py

Descarga (si hace falta) https://www.blinkingmatters.com/files/upload/research/eyeblink8.zip
y convierte cada video a nuestro formato en data/videos/eyeblink8/:

    eb8_<n>.avi             video original (640x480, 30 FPS, webcam doméstica)
    eb8_<n>_timestamps.csv  marca de tiempo de cada frame (del .txt original)
    eb8_<n>_labels.csv      segmentos start,end,label

Conversión de la anotación (.tag, un renglón por frame):
    frame : blinkID : NF : LE_FC : LE_NV : RE_FC : RE_NV : ...
    * closed : algún ojo marcado como totalmente cerrado (FC = 'C', 90-100 %)
    * blink  : intervalo completo de cada parpadeo (mismo blinkID != -1)
    * ignore : frames de parpadeo parcialmente cerrados (transición), rostro
               no frontal (NF = 'N'), ojos no visibles o frames sin anotar.
"""
import csv
import shutil
import zipfile

import numpy as np

import config as C
from download_data import download

EB8_URL = "https://www.blinkingmatters.com/files/upload/research/eyeblink8.zip"
OUT_DIR = C.VIDEOS_DIR / "eyeblink8"


def runs(mask):
    """Índices [inicio, fin) de los tramos donde mask es True."""
    idx = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return list(zip(idx[::2], idx[1::2]))


def convert(folder, name):
    avi = next(folder.glob("*.avi"))
    tag = next(folder.glob("*.tag"))
    txt = next(folder.glob("*.txt"))

    ts = np.loadtxt(txt, usecols=1)
    ts = ts - ts[0]                              # tiempo relativo al primer frame
    n = len(ts)
    dt = float(np.median(np.diff(ts)))
    t_end = np.r_[ts[1:], ts[-1] + dt]           # fin de cada frame

    annotated = np.zeros(n, bool)
    closed = np.zeros(n, bool)
    in_blink = np.zeros(n, bool)
    bad = np.zeros(n, bool)
    blink_frames = {}
    glasses = "NO"
    started = False
    for line in tag.read_text(encoding="latin-1").splitlines():
        if line.startswith("#glasses:"):
            glasses = line.split(":", 1)[1].strip()
        if line.strip() == "#start":
            started = True
            continue
        if not started or not line or line.startswith("#"):
            continue
        f = line.split(":")
        i, blink_id = int(f[0]), int(f[1])
        if i >= n:
            continue
        nf, le_fc, le_nv, re_fc, re_nv = f[2:7]
        annotated[i] = True
        bad[i] = nf == "N" or (le_nv == "N" and re_nv == "N")
        closed[i] = (le_fc == "C" and le_nv != "N") or (re_fc == "C" and re_nv != "N")
        if blink_id != -1:
            in_blink[i] = True
            blink_frames.setdefault(blink_id, []).append(i)

    ignore = ~annotated | bad | (in_blink & ~closed)
    closed &= ~bad

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy(avi, OUT_DIR / f"{name}.avi")
    with open(OUT_DIR / f"{name}_timestamps.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "t"])
        w.writerows((i, f"{t:.4f}") for i, t in enumerate(ts))
    with open(OUT_DIR / f"{name}_labels.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["start", "end", "label"])
        segs = [(ts[a], t_end[b - 1], "closed") for a, b in runs(closed)]
        segs += [(ts[a], t_end[b - 1], "ignore") for a, b in runs(ignore)]
        segs += [(ts[min(fr)], t_end[max(fr)], "blink") for fr in blink_frames.values() if max(fr) < n]
        for a, b, lab in sorted(segs):
            w.writerow([f"{a:.4f}", f"{b:.4f}", lab])
    return {"name": name, "frames": n, "blinks": len(blink_frames), "glasses": glasses,
            "minutes": ts[-1] / 60}


def main():
    zip_path = C.DOWNLOADS_DIR / "eyeblink8.zip"
    raw = C.DATA_DIR / "eyeblink8_raw"
    download(EB8_URL, zip_path)
    if not any(raw.rglob("*.tag")):
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(raw)

    folders = sorted((p.parent for p in raw.rglob("*.tag")), key=lambda p: int(p.name))
    rows = [convert(f, f"eb8_{f.name}") for f in folders]

    # Registrar las fuentes para la tabla del artículo (conserva otras filas)
    src = C.VIDEOS_DIR / "sources.csv"
    old = []
    if src.exists():
        with open(src, newline="", encoding="utf-8") as fh:
            old = [r for r in csv.DictReader(fh) if not r["name"].startswith("eb8_")]
    with open(src, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["name", "source", "description"])
        w.writeheader()
        w.writerows(old)
        for r in rows:
            w.writerow({"name": r["name"], "source": "Eyeblink8" + (" (gafas)" if r["glasses"] == "YES" else ""),
                        "description": "Fogelton & Benesova (2018), GPL-3"})

    for r in rows:
        print(f"{r['name']}: {r['frames']} frames, {r['minutes']:.1f} min, {r['blinks']} parpadeos, "
              f"gafas={r['glasses']}")
    print(f"Total: {sum(r['blinks'] for r in rows)} parpadeos en "
          f"{sum(r['minutes'] for r in rows):.1f} min -> {OUT_DIR}")


if __name__ == "__main__":
    main()
