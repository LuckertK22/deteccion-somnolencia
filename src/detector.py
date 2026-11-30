"""
Lógica temporal del detector de somnolencia.

Recibe, frame a frame, las señales ya calculadas (EAR, MAR y p(cerrado) de la
CNN) junto con la marca de tiempo, y decide:

  * si el ojo está cerrado en ese frame (según el método elegido),
  * microsueño: ojos cerrados de forma continua >= MICROSLEEP_SECONDS,
  * PERCLOS: porcentaje de tiempo con ojos cerrados en una ventana deslizante,
  * bostezo: MAR > MAR_THRESHOLD durante >= YAWN_SECONDS.

Métodos de decisión por frame:
  ear_fixed     EAR < 0.21 (umbral clásico de la literatura)
  ear_adaptive  EAR < 0.75 * EAR_abierto, calibrado en los primeros segundos
  cnn           p_CNN(cerrado) > 0.5
  fusion        0.5 * p_CNN + 0.5 * sigma((T_adapt - EAR) / s)  > 0.5

Se trabaja con marcas de tiempo (no con número de frames), de modo que el
comportamiento es el mismo a 15 o a 30 FPS.
"""
from collections import deque
from dataclasses import dataclass

import numpy as np

import config as C


@dataclass
class DetectorState:
    face: bool = False
    closed: bool = False           # decisión suavizada del frame actual
    score: float = 0.0             # puntaje de "cerrado" en [0, 1]
    closed_duration: float = 0.0   # segundos con ojos cerrados de forma continua
    microsleep: bool = False
    perclos: float = 0.0
    fatigue: bool = False          # PERCLOS por encima del umbral
    yawn: bool = False
    yawn_count: int = 0
    ear_threshold: float = C.EAR_FIXED_THRESHOLD
    calibrated: bool = False

    @property
    def alarm(self) -> bool:
        return self.microsleep or self.fatigue


class DrowsinessDetector:
    def __init__(self, method: str = "fusion"):
        if method not in C.METHODS:
            raise ValueError(f"Método desconocido: {method}")
        self.method = method
        self.reset()

    def reset(self):
        self.t0 = None
        self.calib_ears = []
        self.ear_open = None
        self.recent = deque(maxlen=C.SMOOTH_FRAMES)
        self.window = deque()          # (t, closed) para PERCLOS
        self.closed_since = None
        self.mouth_since = None
        self.in_yawn = False
        self.state = DetectorState()

    # ------------------------------------------------------------------
    def recalibrate(self):
        """Vuelve a medir el EAR de ojos abiertos (p. ej., al cambiar de persona)."""
        self.t0, self.calib_ears, self.ear_open = None, [], None

    @property
    def adaptive_threshold(self) -> float:
        if self.ear_open is None:
            return C.EAR_FIXED_THRESHOLD
        return C.EAR_ADAPTIVE_FACTOR * self.ear_open

    def _closed_score(self, ear: float, p_cnn: float | None) -> float:
        if self.method == "ear_fixed":
            return float(ear < C.EAR_FIXED_THRESHOLD)
        if self.method == "ear_adaptive":
            return float(ear < self.adaptive_threshold)
        if self.method == "cnn":
            return float(p_cnn) if p_cnn is not None else float(ear < self.adaptive_threshold)
        # Fusión: el EAR se transforma en una "probabilidad" con una sigmoide
        # centrada en el umbral adaptativo; se promedia con la salida de la CNN.
        thr = self.adaptive_threshold
        s_ear = 1.0 / (1.0 + np.exp(-(thr - ear) / (0.08 * thr)))
        if p_cnn is None:
            return float(s_ear)
        return float(0.5 * s_ear + 0.5 * p_cnn)

    # ------------------------------------------------------------------
    def update(self, t: float, ear: float | None, mar: float | None,
               p_cnn: float | None) -> DetectorState:
        st = self.state
        if self.t0 is None:
            self.t0 = t

        if ear is None:                      # sin rostro: no se actualiza el estado ocular
            st.face = False
            self.closed_since = None
            st.closed_duration, st.microsleep = 0.0, False
            return st
        st.face = True

        # --- Calibración del EAR con ojos abiertos (primeros segundos) ---
        if self.ear_open is None:
            self.calib_ears.append(ear)
            if t - self.t0 >= C.CALIBRATION_SECONDS and len(self.calib_ears) >= 10:
                # percentil 75: robusto frente a parpadeos durante la calibración
                self.ear_open = float(np.percentile(self.calib_ears, 75))
        st.calibrated = self.ear_open is not None
        st.ear_threshold = (C.EAR_FIXED_THRESHOLD if self.method == "ear_fixed"
                            else self.adaptive_threshold)

        # --- Decisión por frame + suavizado (mediana móvil) ---
        st.score = self._closed_score(ear, p_cnn)
        self.recent.append(st.score > 0.5)
        st.closed = bool(np.median(self.recent) > 0.5) if len(self.recent) else False

        # --- Microsueño ---
        if st.closed:
            self.closed_since = t if self.closed_since is None else self.closed_since
            st.closed_duration = t - self.closed_since
        else:
            self.closed_since, st.closed_duration = None, 0.0
        st.microsleep = st.closed_duration >= C.MICROSLEEP_SECONDS

        # --- PERCLOS en ventana deslizante ---
        self.window.append((t, st.closed))
        while self.window and t - self.window[0][0] > C.PERCLOS_WINDOW_SECONDS:
            self.window.popleft()
        st.perclos = float(np.mean([c for _, c in self.window]))
        window_full = t - self.window[0][0] >= 0.5 * C.PERCLOS_WINDOW_SECONDS
        st.fatigue = window_full and st.perclos > C.PERCLOS_ALARM

        # --- Bostezo ---
        if mar is not None and mar > C.MAR_THRESHOLD:
            self.mouth_since = t if self.mouth_since is None else self.mouth_since
            yawning = t - self.mouth_since >= C.YAWN_SECONDS
        else:
            self.mouth_since, yawning = None, False
        if yawning and not self.in_yawn:
            st.yawn_count += 1
        self.in_yawn = yawning
        st.yawn = yawning
        return st


def run_detector(signals: dict, method: str) -> dict[str, np.ndarray]:
    """Ejecuta el detector sobre las señales de un video completo (offline)."""
    det = DrowsinessDetector(method)
    n = len(signals["t"])
    out = {k: np.zeros(n, dtype=bool) for k in ("face", "closed", "microsleep", "fatigue", "yawn")}
    # closed_raw: decisión por frame SIN suavizar (score > 0.5). Se usa para medir el
    # clasificador y detectar parpadeos, que duran pocos frames; "closed" (suavizado)
    # es el que alimenta las alarmas.
    out["closed_raw"] = np.zeros(n, dtype=bool)
    out["score"] = np.zeros(n)
    out["perclos"] = np.zeros(n)
    for i in range(n):
        face = bool(signals["face"][i])
        p = signals["p_cnn"][i]
        st = det.update(float(signals["t"][i]),
                        float(signals["ear"][i]) if face else None,
                        float(signals["mar"][i]) if face else None,
                        float(p) if face and not np.isnan(p) else None)
        for k in ("face", "closed", "microsleep", "fatigue", "yawn"):
            out[k][i] = getattr(st, k)
        out["score"][i], out["perclos"][i] = st.score, st.perclos
        out["closed_raw"][i] = face and st.score > 0.5
    out["ear_threshold"] = det.adaptive_threshold if method != "ear_fixed" else C.EAR_FIXED_THRESHOLD
    return out
