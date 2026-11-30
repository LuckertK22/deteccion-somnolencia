"""
Configuración central del proyecto "Detección de somnolencia en tiempo real".

Todas las rutas, umbrales e hiperparámetros viven aquí para que los demás
scripts sean reproducibles y se ajusten desde un único lugar.
"""
from pathlib import Path

# --------------------------------------------------------------------------
# Rutas
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DOWNLOADS_DIR = DATA_DIR / "downloads"
MRL_DIR = DATA_DIR / "mrl"                 # MRL Eye Dataset descomprimido
MRL_CACHE = DATA_DIR / "mrl_48.npz"        # imágenes preprocesadas en caché
VIDEOS_DIR = DATA_DIR / "videos"           # videos de evaluación + etiquetas
FRAMES_CACHE_DIR = DATA_DIR / "per_frame"  # señales por frame ya calculadas
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
PAPER_DIR = ROOT / "paper"
PAPER_FIG_DIR = PAPER_DIR / "figures"
PAPER_GEN_DIR = PAPER_DIR / "generated"

for _d in (DOWNLOADS_DIR, VIDEOS_DIR, FRAMES_CACHE_DIR, MODELS_DIR,
           RESULTS_DIR, PAPER_FIG_DIR, PAPER_GEN_DIR):
    _d.mkdir(parents=True, exist_ok=True)

MRL_URL = "https://mrl.cs.vsb.cz/data/eyedataset/mrlEyes_2018_01.zip"
FACE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                  "face_landmarker/float16/latest/face_landmarker.task")
FACE_MODEL = MODELS_DIR / "face_landmarker.task"
CNN_WEIGHTS = MODELS_DIR / "eye_cnn.pt"

# --------------------------------------------------------------------------
# Landmarks de MediaPipe Face Mesh (478 puntos)
# Orden p1..p6 de Soukupová & Čech (2016): esquina, sup1, sup2, esquina, inf2, inf1
# --------------------------------------------------------------------------
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]
# Contorno completo de cada ojo (para recortar la imagen que va a la CNN)
RIGHT_EYE_CONTOUR = [33, 7, 163, 144, 145, 153, 154, 155, 133,
                     173, 157, 158, 159, 160, 161, 246]
LEFT_EYE_CONTOUR = [362, 382, 381, 380, 374, 373, 390, 249, 263,
                    466, 388, 387, 386, 385, 384, 398]
# Boca (labios internos): comisuras y tres pares verticales
MOUTH_CORNERS = (78, 308)
MOUTH_VERTICAL = [(82, 87), (13, 14), (312, 317)]

# --------------------------------------------------------------------------
# CNN de estado del ojo (abierto / cerrado)
# --------------------------------------------------------------------------
SEED = 42
EYE_SIZE = 48              # entrada de la red: 1 x 48 x 48 (escala de grises)
EYE_CROP_SCALE = 1.6       # lado del recorte = 1.6 x ancho del ojo
BATCH_SIZE = 128
EPOCHS = 8
SAMPLES_PER_EPOCH = 16000  # imágenes muestreadas al azar por época (0 = todas)
LR = 1e-3
WEIGHT_DECAY = 1e-4
# Partición POR SUJETO (los sujetos de test nunca se ven en entrenamiento)
VAL_SUBJECT_FRAC = 0.15
TEST_SUBJECT_FRAC = 0.15

# --------------------------------------------------------------------------
# Lógica temporal de somnolencia
# --------------------------------------------------------------------------
EAR_FIXED_THRESHOLD = 0.21     # umbral clásico de la literatura
EAR_ADAPTIVE_FACTOR = 0.75     # umbral adaptativo = 0.75 x EAR medio con ojos abiertos
CALIBRATION_SECONDS = 5.0      # primeros segundos (ojos abiertos) para calibrar
CNN_THRESHOLD = 0.5            # p(cerrado) > 0.5  => ojo cerrado
MICROSLEEP_SECONDS = 1.5       # ojos cerrados >= 1.5 s  => alarma de microsueño
MAR_THRESHOLD = 0.45           # apertura de boca para bostezo
YAWN_SECONDS = 1.5             # boca abierta >= 1.5 s => bostezo
PERCLOS_WINDOW_SECONDS = 30.0  # ventana deslizante para PERCLOS
PERCLOS_ALARM = 0.30           # PERCLOS > 30 % => fatiga acumulada
SMOOTH_FRAMES = 3              # mediana móvil sobre la decisión por frame

# Evaluación: margen (s) alrededor de cada transición etiquetada que se ignora,
# porque el anotador / la persona tarda en reaccionar.
TRANSITION_MARGIN = 0.4
EVENT_TOLERANCE = 1.0          # la alarma cuenta si llega hasta 1 s después del fin

METHODS = ["ear_fixed", "ear_adaptive", "cnn", "fusion"]
METHOD_NAMES = {
    "ear_fixed": "EAR (umbral fijo)",
    "ear_adaptive": "EAR (umbral adaptativo)",
    "cnn": "CNN",
    "fusion": "Fusión EAR+CNN",
}
