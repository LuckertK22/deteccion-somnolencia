"""
Extracción de landmarks faciales (MediaPipe Face Landmarker) y cálculo de
los descriptores geométricos usados para detectar somnolencia:

  * EAR  (Eye Aspect Ratio, Soukupová & Čech 2016)
        EAR = (||p2 - p6|| + ||p3 - p5||) / (2 ||p1 - p4||)
  * MAR  (Mouth Aspect Ratio): media de 3 aperturas verticales de los labios
        internos dividida entre el ancho de la boca.

También recorta cada ojo (en escala de grises + CLAHE) para alimentar la CNN.
"""
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision

import config as C

# CLAHE: ecualización adaptativa del histograma. Se aplica igual a las
# imágenes del MRL (infrarrojo) y a las de la webcam (RGB) para reducir la
# diferencia de dominio entre ambas fuentes.
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))


def preprocess_eye(gray_crop: np.ndarray) -> np.ndarray:
    """Normaliza un recorte de ojo: redimensiona a EYE_SIZE y aplica CLAHE."""
    eye = cv2.resize(gray_crop, (C.EYE_SIZE, C.EYE_SIZE), interpolation=cv2.INTER_AREA)
    return _CLAHE.apply(eye)


def eye_aspect_ratio(pts: np.ndarray) -> float:
    """EAR a partir de los 6 puntos p1..p6 (array 6x2 en píxeles)."""
    p1, p2, p3, p4, p5, p6 = pts
    vertical = np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)
    horizontal = 2.0 * np.linalg.norm(p1 - p4)
    return float(vertical / horizontal) if horizontal > 1e-6 else 0.0


def mouth_aspect_ratio(lm: np.ndarray) -> float:
    """MAR: apertura vertical media de los labios internos / ancho de la boca."""
    a, b = C.MOUTH_CORNERS
    width = np.linalg.norm(lm[a] - lm[b])
    if width < 1e-6:
        return 0.0
    vertical = np.mean([np.linalg.norm(lm[u] - lm[d]) for u, d in C.MOUTH_VERTICAL])
    return float(vertical / width)


def crop_eye(gray: np.ndarray, lm: np.ndarray, contour_idx) -> np.ndarray | None:
    """Recorte cuadrado centrado en el ojo, de lado EYE_CROP_SCALE x ancho del ojo."""
    pts = lm[contour_idx]
    cx, cy = pts.mean(axis=0)
    side = C.EYE_CROP_SCALE * (pts[:, 0].max() - pts[:, 0].min())
    if side < 8:
        return None
    h, w = gray.shape
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x1, y1 = int(round(cx + side / 2)), int(round(cy + side / 2))
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
        return None
    return preprocess_eye(gray[y0:y1, x0:x1])


@dataclass
class FaceObservation:
    """Resultado del análisis de un frame."""
    landmarks: np.ndarray          # (478, 2) en píxeles
    ear_left: float
    ear_right: float
    mar: float
    eye_left: np.ndarray | None    # recorte 48x48 preprocesado
    eye_right: np.ndarray | None

    @property
    def ear(self) -> float:
        return 0.5 * (self.ear_left + self.ear_right)


class FaceAnalyzer:
    """Envoltura de MediaPipe Face Landmarker en modo VIDEO (con seguimiento)."""

    def __init__(self, model_path=C.FACE_MODEL):
        options = vision.FaceLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._lm = vision.FaceLandmarker.create_from_options(options)
        self._last_ts = -1

    def analyze(self, frame_bgr: np.ndarray, timestamp_ms: int) -> FaceObservation | None:
        # MediaPipe exige marcas de tiempo estrictamente crecientes
        timestamp_ms = max(int(timestamp_ms), self._last_ts + 1)
        self._last_ts = timestamp_ms

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self._lm.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms)
        if not result.face_landmarks:
            return None

        h, w = frame_bgr.shape[:2]
        lm = np.array([(p.x * w, p.y * h) for p in result.face_landmarks[0]], dtype=np.float32)
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        return FaceObservation(
            landmarks=lm,
            ear_left=eye_aspect_ratio(lm[C.LEFT_EYE]),
            ear_right=eye_aspect_ratio(lm[C.RIGHT_EYE]),
            mar=mouth_aspect_ratio(lm),
            eye_left=crop_eye(gray, lm, C.LEFT_EYE_CONTOUR),
            eye_right=crop_eye(gray, lm, C.RIGHT_EYE_CONTOUR),
        )

    def close(self):
        self._lm.close()
