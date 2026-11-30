"""
Demostración en tiempo real del detector de somnolencia.

Uso:
    python src/demo.py                         # webcam
    python src/demo.py --camera 1              # otra cámara
    python src/demo.py --video data/videos/x.mp4
    python src/demo.py --method ear_adaptive   # ear_fixed | ear_adaptive | cnn | fusion

Controles:
    m  cambiar de método     c  recalibrar EAR (mire al frente 5 s)
    l  mostrar/ocultar landmarks     s  silenciar alarma     q / ESC  salir

En pantalla: puntos de ojos y boca, recortes de los ojos que ve la CNN,
EAR, MAR, p(cerrado), PERCLOS, gráfica de los últimos segundos, FPS y el
estado (ATENTO / MICROSUEÑO / FATIGA / BOSTEZO).
"""
import argparse
import threading
import time
from collections import deque

import cv2
import numpy as np

import config as C
from detector import DrowsinessDetector
from eye_cnn import EyeStateClassifier
from landmarks import FaceAnalyzer

try:
    import winsound            # alarma sonora en Windows
except ImportError:            # en Linux/macOS solo alarma visual
    winsound = None


class Beeper:
    """Emite pitidos en un hilo aparte para no bloquear el video."""

    def __init__(self):
        self.active = False
        self.muted = False
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            if self.active and not self.muted and winsound:
                winsound.Beep(1800, 250)
                time.sleep(0.1)
            else:
                time.sleep(0.05)


def draw_plot(history, width, height, thr):
    """Gráfica de EAR (azul) y p_CNN (morado) de los últimos segundos."""
    img = np.full((height, width, 3), 30, np.uint8)
    if len(history) < 2:
        return img
    ear = np.array([h[0] for h in history])
    p = np.array([h[1] for h in history])
    xs = np.linspace(0, width - 1, len(history)).astype(int)

    def y_of(v, vmax):
        return (height - 5 - np.clip(v / vmax, 0, 1) * (height - 10)).astype(int)

    y_thr = int(y_of(np.array([thr]), 0.45)[0])
    cv2.line(img, (0, y_thr), (width, y_thr), (0, 200, 0), 1)
    cv2.polylines(img, [np.stack([xs, y_of(ear, 0.45)], 1)], False, (255, 160, 0), 2)
    valid = ~np.isnan(p)
    if valid.sum() > 1:
        cv2.polylines(img, [np.stack([xs[valid], y_of(p[valid], 1.0)], 1)], False, (200, 80, 200), 1)
    cv2.putText(img, "EAR", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 160, 0), 1)
    cv2.putText(img, "p CNN", (45, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 80, 200), 1)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video", type=str, default=None)
    ap.add_argument("--method", default="fusion", choices=C.METHODS)
    args = ap.parse_args()

    source = args.video if args.video else args.camera
    cap = cv2.VideoCapture(source)
    if not args.video:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        raise SystemExit(f"No se pudo abrir la fuente de video: {source}")

    analyzer = FaceAnalyzer()
    classifier = EyeStateClassifier()
    method_i = C.METHODS.index(args.method)
    detector = DrowsinessDetector(C.METHODS[method_i])
    beeper = Beeper()
    show_lm = True
    history = deque(maxlen=150)
    fps_hist = deque(maxlen=30)
    t_start = time.perf_counter()
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_i = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if not args.video:
            frame = cv2.flip(frame, 1)          # espejo para la webcam
        h, w = frame.shape[:2]
        if w > 960:
            frame = cv2.resize(frame, (960, int(h * 960 / w)))
            h, w = frame.shape[:2]
        t_loop = time.perf_counter()
        t = frame_i / video_fps if args.video else t_loop - t_start
        frame_i += 1

        obs = analyzer.analyze(frame, int(t * 1000))
        p = None
        if obs is not None:
            eyes = [e for e in (obs.eye_left, obs.eye_right) if e is not None]
            probs = classifier.predict(eyes)
            p = float(probs.mean()) if len(probs) else None
        st = detector.update(t, obs.ear if obs else None, obs.mar if obs else None, p)
        fps_hist.append(time.perf_counter() - t_loop)

        # ---------------- Dibujo ----------------
        view = frame
        if obs is not None and show_lm:
            for idx in (C.LEFT_EYE_CONTOUR, C.RIGHT_EYE_CONTOUR):
                cv2.polylines(view, [obs.landmarks[idx].astype(np.int32)], True, (0, 255, 255), 1)
            for i in C.LEFT_EYE + C.RIGHT_EYE:
                cv2.circle(view, tuple(obs.landmarks[i].astype(int)), 2, (0, 255, 0), -1)
            for a, b in C.MOUTH_VERTICAL + [C.MOUTH_CORNERS]:
                cv2.line(view, tuple(obs.landmarks[a].astype(int)), tuple(obs.landmarks[b].astype(int)),
                         (0, 165, 255), 1)

        panel = np.full((h, 260, 3), 20, np.uint8)
        y = 25

        def put(text, color=(230, 230, 230), scale=0.55, dy=24):
            nonlocal y
            cv2.putText(panel, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1)
            y += dy

        put(f"Metodo: {C.METHOD_NAMES[detector.method]}", (255, 255, 0), 0.5)
        put(f"FPS: {1 / max(1e-6, np.mean(fps_hist)):.1f}")
        if obs is None:
            put("Sin rostro", (0, 0, 255))
            history.append((np.nan, np.nan))
        else:
            history.append((obs.ear, p if p is not None else np.nan))
            put(f"EAR: {obs.ear:.3f}  (umbral {st.ear_threshold:.3f})")
            put(f"MAR: {obs.mar:.3f}")
            put(f"p CNN cerrado: {p:.2f}" if p is not None else "p CNN: --")
            put(f"Ojos: {'CERRADOS' if st.closed else 'abiertos'}  {st.closed_duration:.1f}s",
                (0, 0, 255) if st.closed else (0, 255, 0))
            put(f"PERCLOS {int(C.PERCLOS_WINDOW_SECONDS)}s: {100 * st.perclos:.0f}%")
            put(f"Bostezos: {st.yawn_count}")
            put("Calibrado" if st.calibrated else "Calibrando... mire al frente",
                (0, 255, 0) if st.calibrated else (0, 200, 255), 0.5)
            for k, eye in enumerate((obs.eye_right, obs.eye_left)):
                if eye is not None:
                    panel[y:y + 72, 10 + 80 * k:82 + 80 * k] = cv2.cvtColor(
                        cv2.resize(eye, (72, 72)), cv2.COLOR_GRAY2BGR)
            y += 85
        panel[h - 110:h - 10, 10:250] = draw_plot(history, 240, 100, st.ear_threshold)

        if st.microsleep:
            status, color = "MICROSUENO! DESPIERTE", (0, 0, 255)
        elif st.fatigue:
            status, color = "FATIGA (PERCLOS alto)", (0, 0, 255)
        elif st.yawn:
            status, color = "BOSTEZO", (0, 165, 255)
        else:
            status, color = "ATENTO", (0, 200, 0)
        beeper.active = st.alarm
        if st.alarm and int(time.time() * 4) % 2 == 0:
            cv2.rectangle(view, (0, 0), (w - 1, h - 1), (0, 0, 255), 12)
        cv2.rectangle(view, (0, h - 45), (w, h), (0, 0, 0), -1)
        cv2.putText(view, status, (15, h - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        if beeper.muted:
            cv2.putText(view, "silencio", (w - 110, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        cv2.imshow("Deteccion de somnolencia", np.hstack([view, panel]))
        key = cv2.waitKey(1 if not args.video else max(1, int(1000 / video_fps))) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("m"):
            method_i = (method_i + 1) % len(C.METHODS)
            detector.method = C.METHODS[method_i]
        elif key == ord("c"):
            detector.recalibrate()
        elif key == ord("l"):
            show_lm = not show_lm
        elif key == ord("s"):
            beeper.muted = not beeper.muted

    beeper.active = False
    cap.release()
    analyzer.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
