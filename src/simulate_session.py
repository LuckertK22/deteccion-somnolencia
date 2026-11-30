"""
Sesión de conducción SIMULADA con la webcam y etiquetado automático.

Uso:
    python src/simulate_session.py --name juan_dia
    python src/simulate_session.py --name maria_gafas --camera 1

La persona se sienta frente a la cámara como si condujera y sigue las
instrucciones que aparecen en pantalla (protocolo de 121 s). Como el
protocolo define CUÁNDO debe cerrar los ojos o bostezar, la etiqueta de cada
instante se conoce de antemano y se guarda automáticamente.

Archivos generados en data/videos/:
    <name>.mp4              video sin espejar
    <name>_timestamps.csv   marca de tiempo real de cada frame
    <name>_labels.csv       segmentos etiquetados: start,end,label

Etiquetas: closed (ojos cerrados), yawn (bostezo), ignore (tramos ambiguos
como parpadeo rápido, excluidos de la métrica por frame).
"""
import argparse
import csv
import time

import cv2
import numpy as np

import config as C

# (duración en s, instrucción en pantalla, etiqueta o None)
PROTOCOL = [
    (8, "Calibracion: mire al frente con los ojos abiertos", None),
    (15, "Conduzca normal (parpadee de forma natural)", None),
    (3, "CIERRE LOS OJOS", "closed"),
    (8, "Conduzca normal", None),
    (6, "Parpadee rapido varias veces", "ignore"),
    (6, "Conduzca normal", None),
    (4, "BOSTECE (abra bien la boca)", "yawn"),
    (8, "Conduzca normal", None),
    (2, "CIERRE LOS OJOS", "closed"),
    (8, "Conduzca normal", None),
    (5, "Mire el espejo lateral (gire la cabeza)", None),
    (6, "Conduzca normal", None),
    (5, "CIERRE LOS OJOS", "closed"),
    (8, "Conduzca normal", None),
    (1, "CIERRE LOS OJOS (solo 1 segundo)", "closed"),
    (6, "Conduzca normal", None),
    (4, "BOSTECE", "yawn"),
    (6, "Conduzca normal", None),
    (4, "Cabecee: baje la cabeza y cierre los ojos", "closed"),
    (8, "Conduzca normal", None),
]


def draw_ui(frame, text, remaining, step, n_steps, label, next_text):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 95), (0, 0, 0), -1)
    frame[:] = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
    color = {"closed": (0, 0, 255), "yawn": (0, 165, 255), "ignore": (255, 200, 0)}.get(label, (0, 255, 0))
    cv2.putText(frame, text, (15, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(frame, f"{remaining:4.1f} s   paso {step}/{n_steps}", (15, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    if next_text:
        cv2.putText(frame, f"Siguiente: {next_text}", (15, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="nombre de la sesión (sin espacios)")
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        raise SystemExit("No se pudo abrir la cámara (pruebe --camera 1).")
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("La cámara no entrega imágenes.")
    h, w = frame.shape[:2]

    # Pantalla de espera
    while True:
        ok, frame = cap.read()
        view = cv2.flip(frame, 1)
        cv2.putText(view, "Ubiquese como si condujera. ESPACIO = iniciar, q = salir",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow("Sesion simulada", view)
        k = cv2.waitKey(1) & 0xFF
        if k == ord(" "):
            break
        if k in (ord("q"), 27):
            return

    base = C.VIDEOS_DIR / args.name
    writer = cv2.VideoWriter(str(base.with_suffix(".mp4")), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
    timestamps = []
    bounds = np.cumsum([0] + [d for d, _, _ in PROTOCOL])
    t_start = time.perf_counter()
    aborted = False

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = time.perf_counter() - t_start
        if t >= bounds[-1]:
            break
        writer.write(frame)
        timestamps.append(t)

        step = int(np.searchsorted(bounds, t, side="right") - 1)
        dur, text, label = PROTOCOL[step]
        next_text = PROTOCOL[step + 1][1] if step + 1 < len(PROTOCOL) else ""
        view = cv2.flip(frame, 1)
        draw_ui(view, text, bounds[step + 1] - t, step + 1, len(PROTOCOL), label, next_text)
        cv2.imshow("Sesion simulada", view)
        if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
            aborted = True
            break

    writer.release()
    cap.release()
    cv2.destroyAllWindows()

    with open(f"{base}_timestamps.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "t"])
        wr.writerows((i, f"{t:.4f}") for i, t in enumerate(timestamps))

    t_end = timestamps[-1] if timestamps else 0
    with open(f"{base}_labels.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["start", "end", "label"])
        for (dur, _, label), s in zip(PROTOCOL, bounds[:-1]):
            if label and s < t_end:
                wr.writerow([f"{s:.3f}", f"{min(s + dur, t_end):.3f}", label])

    # Registrar la fuente para la tabla de videos del artículo
    src = C.VIDEOS_DIR / "sources.csv"
    rows = []
    if src.exists():
        with open(src, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["name"] != args.name]
    rows.append({"name": args.name, "source": "Webcam (simulada)",
                 "description": "Sesión simulada con protocolo guiado"})
    with open(src, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["name", "source", "description"])
        wr.writeheader()
        wr.writerows(rows)

    fps = len(timestamps) / t_end if t_end else 0
    print(f"{'Sesión interrumpida' if aborted else 'Sesión completa'}: {len(timestamps)} frames "
          f"en {t_end:.1f} s ({fps:.1f} FPS reales)")
    print(f"Guardado en {base}.mp4 (+ _timestamps.csv, _labels.csv)")


if __name__ == "__main__":
    main()
