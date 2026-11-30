# Guion de sustentación (12–14 min + preguntas)

Reparto para 2 integrantes (unos 6–7 min cada uno). Cada uno domina su parte, pero ambos deben poder contestar preguntas de todo el proyecto.
Tener abierto antes de empezar: el PDF del artículo, una terminal con el `.venv` activado y la webcam probada.

---

## Karl Luckert — Problema, fundamentos e implementación (≈7 min)

1. **Motivación (1 min).** Unas 1,19 millones de muertes al año en siniestros viales (OMS 2023). La
   somnolencia produce *microsueños*: a 80 km/h, 2 s con los ojos cerrados son más de 44 m sin control.
2. **Enfoques (1 min).** Fisiológicos (EEG: precisos pero invasivos), basados en el vehículo y
   **visión por computador** (no invasivo, una cámara barata). Dentro de visión: geométrico (EAR) vs. CNN.
3. **Fundamento matemático (2 min).** Explicar en el tablero o en la diapositiva:
   - EAR = (|p2−p6| + |p3−p5|) / (2|p1−p4|). Es invariante a la escala porque es un cociente.
     Con el ojo abierto vale ≈0,3 y cerrado ≈0.
   - Umbral adaptativo: 0,75 × percentil 75 del EAR en los primeros 5 s, porque el EAR con el ojo
     abierto cambia entre personas.
   - MAR para el bostezo; PERCLOS = % de tiempo con los ojos cerrados en 30 s (fatiga acumulada).

### (continúa Karl) Implementación y CNN

1. **Pipeline (1 min)** con la Fig. 1: cámara → MediaPipe (478 landmarks) → EAR/MAR + recorte de
   ojos → CNN → lógica temporal → alarma.
2. **Preprocesamiento (1 min):** recorte cuadrado de 1,6× el ancho del ojo → gris → 48×48 → **CLAHE**.
   CLAHE se aplica tanto al MRL (infrarrojo) como a la webcam (RGB) para acercar los dos dominios.
   Aumento de datos: rotación, escala, brillo/contraste, ruido y volteo.
3. **CNN (1 min):** 3 bloques [Conv-BN-ReLU ×2 + MaxPool], Global Average Pooling, dropout y
   una salida sigmoide. 287 mil parámetros; entrenada en CPU con Adam y BCE.
4. **Resultados de la CNN (1 min, los presenta Juan para equilibrar los tiempos):** recalcar que la **partición es por sujeto**, así que el test
   se hace con personas que el modelo nunca vio. Mostrar la tabla, la matriz de confusión, la ROC y
   el análisis por subgrupos (gafas y reflejos son lo más difícil).

## Juan Carrascal — Resultados, evaluación en video, demo y conclusiones (≈7 min)

1. **Dataset de evaluación (1 min):** Eyeblink8 son 8 videos de webcam doméstica de 4 personas
   (una con gafas), con 408 parpadeos anotados frame a frame por sus autores. El modelo **nunca**
   lo vio. Como nadie se duerme en esos videos, cualquier alarma de microsueño es falsa: así se
   mide si los parpadeos normales disparan la alarma.
2. **Comparación de métodos (2 min):** usar la tabla de métodos y la figura de señales.
   - El AUC por frame es 0,998 (EAR) y 0,992 (CNN): las dos señales funcionan; la clave es el umbral.
   - Parpadeos: la **fusión** tiene el mejor F1 (91,8 %), del mismo orden que el 91,3 % de los
     autores del dataset.
   - Falsas alarmas por minuto: el EAR fijo da 0,88 y la fusión 0,30 (un 66 % menos). La CNN
     da 0,15, pero perdió 1 de los 2 cierres largos reales.
   - Video con gafas: el EAR fijo da 75,5 % y la fusión 92,2 %.
   - Errores: risa, mirar hacia abajo y beber de una lata (el ojo se ve cerrado de verdad).
3. **DEMO EN VIVO (2 min):**
   ```
   .venv\Scripts\python src\demo.py
   ```
   - Mirar al frente 5 s ("Calibrado").
   - Parpadear normal → no suena.
   - Cerrar los ojos 2 s → **MICROSUEÑO** + pitido.
   - Bostezar → **BOSTEZO**.
   - Reírse con ganas → mostrar que la alarma puede dispararse (es la limitación del artículo).
   - Pulsar `m` para mostrar cómo cambia el método (umbral fijo vs. fusión).
   - Plan B si falla la cámara: `.venv\Scripts\python src\demo.py --video data/videos/eyeblink8/eb8_2.avi`
4. **Conclusiones (0,5 min):** leer las conclusiones del artículo y el trabajo futuro.

---

## Preguntas probables del docente (y cómo responderlas)

**¿Por qué partir por sujeto y no aleatoriamente?**
El MRL tiene miles de fotos casi idénticas de la misma persona. Una partición aleatoria pondría
fotos de la misma persona en train y en test, y la exactitud saldría inflada. Por sujeto, el test
mide la generalización a personas nuevas, que es el caso real.

**¿Por qué no usar solo el EAR, si es tan simple?**
El umbral fijo de 0,21 falla con personas de ojos pequeños o rasgados, con gafas o con la cabeza
inclinada. Por eso proponemos calibrarlo por usuario y fusionarlo con la CNN, que mira la
apariencia del ojo y no solo la geometría.

**¿Por qué no YOLO?**
YOLO es un detector de objetos. Aquí la cara ya se localiza con MediaPipe, que además da los
landmarks necesarios para el EAR y el MAR. Para clasificar un recorte de 48×48 basta una CNN
pequeña, que es mucho más rápida en CPU.

**¿Cómo evitan que un parpadeo dispare la alarma?**
Por tres mecanismos: la mediana móvil de 3 frames, el requisito de 1,5 s *continuos* con los ojos
cerrados y el protocolo, que incluye parpadeo rápido y un cierre de 1 s como casos negativos para
medir las falsas alarmas.

**¿Por qué CLAHE?**
Ecualiza el contraste por regiones sin amplificar el ruido (por el límite de recorte). Así una
imagen infrarroja del MRL y una de webcam con poca luz quedan con una distribución de intensidades
parecida.

**¿Qué es el Global Average Pooling?**
Promedia cada mapa de características a un solo número. Reemplaza las capas densas grandes, reduce
mucho los parámetros y ayuda contra el sobreajuste.

**¿Por qué el umbral adaptativo usa el percentil 75 y no la media?**
Si la persona parpadea durante la calibración, esos valores bajos arrastran la media hacia abajo.
El percentil 75 representa el ojo abierto y es robusto a esos parpadeos.

**Limitaciones.**
Cabeza muy girada o de perfil (los landmarks del ojo se degradan); gafas de sol; noche sin
iluminación infrarroja; la CNN se entrenó con imágenes infrarrojas y se aplica a RGB (diferencia
de dominio); y el umbral adaptativo asume que la persona tiene los ojos bien abiertos al calibrar.

**¿Cuánto tarda?**
MediaPipe ≈24 ms + CNN ≈10 ms + lógica temporal 0,3 ms ≈ 35 ms por frame, es decir ~29 FPS en CPU, sin GPU (tabla de tiempos del artículo).

**¿Por qué evaluaron en Eyeblink8 y no con conductores reales?**
Eyeblink8 tiene anotación independiente frame a frame y es público, así que el resultado es
reproducible y comparable con la literatura. Los datasets de conductores (NITYMED, YawDD, UTA-RLDD)
requieren solicitud y no traen anotación por frame. El repositorio incluye el protocolo de
conducción simulada y el etiquetador para ampliar la evaluación a microsueños y bostezos.

**¿Por qué la precisión por frame del EAR es tan baja (25 %) si su AUC es 0,998?**
Porque solo el 2,6 % de los frames son "cerrado" (ojo cerrado al 90–100 %). Con el umbral fijo
de 0,21, cualquier ojo entrecerrado cuenta como falso positivo. El AUC mide la separación con
cualquier umbral; la precisión depende del umbral elegido. Por eso proponemos calibrarlo.
