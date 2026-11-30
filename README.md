# Detección de somnolencia en tiempo real (Visión por Computador — CUC)

Sistema que detecta **microsueños**, **fatiga acumulada (PERCLOS)** y **bostezos** con una
cámara web convencional y sin GPU. Combina:

- **MediaPipe Face Landmarker** (478 puntos faciales) → **EAR** (Eye Aspect Ratio) y **MAR** (Mouth Aspect Ratio).
- Una **CNN ligera** (287 mil parámetros, PyTorch) que clasifica cada ojo como abierto o cerrado,
  entrenada con el **MRL Eye Dataset** (84 898 imágenes, 37 personas) con partición **por sujeto**.
- Una **lógica temporal** con umbral EAR adaptativo por usuario, fusión EAR+CNN, PERCLOS y alarma sonora.

Se comparan 4 métodos de decisión: EAR con umbral fijo, EAR con umbral adaptativo, CNN y fusión.

## Estructura

```
src/
  config.py            Rutas, umbrales e hiperparámetros (todo en un solo lugar)
  download_data.py     Descarga el MRL Eye Dataset y el modelo de MediaPipe
  landmarks.py         Landmarks, EAR, MAR y recorte/preprocesado de ojos (CLAHE)
  eye_cnn.py           Arquitectura de la CNN e inferencia
  train_eye_cnn.py     Entrenamiento + evaluación de la CNN (métricas, figuras)
  detector.py          Lógica temporal: umbral adaptativo, fusión, microsueño, PERCLOS, bostezo
  simulate_session.py  Sesión de conducción simulada con la webcam (etiquetas automáticas)
  label_video.py       Herramienta para etiquetar videos externos (internet, NITYMED...)
  prepare_eyeblink8.py Descarga y convierte el dataset Eyeblink8 (evaluación del artículo)
  process_video.py     Extrae las señales por frame de los videos (caché en CSV)
  evaluate_videos.py   Compara los 4 métodos y genera tablas/figuras del artículo
  benchmark.py         Mide ms por etapa y FPS (tabla de tiempos del artículo)
  demo.py              Demostración en tiempo real (webcam o video)
paper/                 Artículo LaTeX (IEEE). generated/ y figures/ los llenan los scripts
models/                eye_cnn.pt (CNN entrenada) y face_landmarker.task
results/               Métricas en JSON y registro del entrenamiento
data/videos/           Videos de evaluación + etiquetas (<video>_labels.csv)
```

## Instalación (Windows, Python 3.12)

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src/download_data.py
```

Linux/macOS: igual, pero activando con `source .venv/bin/activate`.
El modelo ya entrenado viene en `models/eye_cnn.pt`, así que **no hace falta reentrenar para el demo**.

## 1. Demo en vivo (para la sustentación)

```bat
python src/demo.py                          REM webcam (use --camera 1 si no abre)
python src/demo.py --video data/videos/x.mp4
```

Teclas: `m` cambia de método · `c` recalibra (mire al frente 5 s) · `l` muestra u oculta los landmarks ·
`s` silencia la alarma · `q` sale.

Para ver la alarma: mire al frente 5 s (calibración) y luego cierre los ojos 2 s → **MICROSUEÑO**.
Si bosteza durante 2 s → **BOSTEZO**.

## 2. Entrenar la CNN (opcional, unos 60 min en CPU)

```bat
python src/train_eye_cnn.py                 REM 8 épocas (si se interrumpe: --resume)
python src/train_eye_cnn.py --epochs 3      REM prueba rápida
```

Salida: `models/eye_cnn.pt`, `results/cnn_metrics.json` y las figuras `paper/figures/cnn_*.pdf`.

## 3. Evaluar el sistema completo en video

**a) Eyeblink8 (evaluación del artículo).** 8 videos de webcam doméstica con 408 parpadeos anotados
frame a frame (Fogelton & Benesova, 2018; licencia GPL-3). Las etiquetas convertidas ya vienen en
`data/videos/eyeblink8/`; este comando descarga los videos (~300 MB) y vuelve a generar las etiquetas:

```bat
python src/prepare_eyeblink8.py
python src/process_video.py        REM ~40 min en CPU (se guarda en caché)
python src/evaluate_videos.py
```

**b) Sesiones simuladas con la webcam (opcional, para ampliar la evaluación con microsueños y bostezos):**

```bat
python src/simulate_session.py --name karl_dia
python src/simulate_session.py --name juan_noche
```

Siéntese como si condujera y siga las instrucciones en pantalla (121 s). Las etiquetas se generan solas.

**c) Videos externos (opcional).** Copie el video a `data/videos/`, etiquételo y agregue su fuente
a `data/videos/sources.csv`:

```bat
python src/label_video.py data/videos/clip.mp4
```

Teclas: `c` pincel de ojos cerrados · `y` bostezo · `i` ignorar · `z` borrar · `ESPACIO` pausa ·
`a`/`d` retroceder/avanzar · `-`/`+` velocidad · `q` guardar y salir.

Una buena fuente es el dataset **NITYMED** (conductores reales de noche, licencia CC BY 4.0),
que se solicita en https://datasets.esdalab.ece.uop.gr/ o en Kaggle (DOI 10.34740/KAGGLE/DSV/3921886).

**d) Evaluar y actualizar el artículo:**

```bat
python src/evaluate_videos.py
```

Esto imprime la tabla comparativa y regenera `paper/generated/*.tex` y `paper/figures/*.pdf`.
Luego hay que subir esas dos carpetas a Overleaf.

**e) Tiempos de inferencia** (cualquier video con una cara, o la webcam):

```bat
python src/benchmark.py --video data/videos/eyeblink8/eb8_2.avi
```

## 4. Artículo (Overleaf)

1. En Overleaf: *New Project → Upload Project* y suba la carpeta `paper/` comprimida en .zip.
2. Compilador: **pdfLaTeX** (Menu → Compiler). El archivo principal es `main.tex`.
3. *Share → Turn on link sharing* y copie el enlace de solo lectura (`https://www.overleaf.com/read/...`).
4. Pegue ese enlace en `\OverleafURL`, al inicio de `main.tex` (el de GitHub ya está puesto), y recompile.
5. Descargue el PDF y nómbrelo `GrupoX_Articulo_VC.pdf`.

## Créditos de datos y modelos

- MRL Eye Dataset — R. Fusek, *Pupil Localization Using Geodesic Distance*, ISVC 2018.
- Eyeblink8 — A. Fogelton y W. Benesova, *Eye Blink Completeness Detection*, CVIU 2018 (GPL-3).
- MediaPipe Face Landmarker — Google (Apache 2.0).
- NITYMED (si se usa) — Petrellis et al., IEEE Dataport, 2022, doi:10.21227/85xe-3f88.
