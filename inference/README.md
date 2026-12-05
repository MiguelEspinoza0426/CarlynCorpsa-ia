# Servicio de inferencia – CARLYNCORPSA

Servicio Python que analiza las cámaras con YOLO y envía eventos y métricas a la API .NET. Puede ejecutarse en otra PC con GPU (por ejemplo, la PC de la empresa junto al DVR).

```
Cámaras / DVR ──RTSP──► CameraReader ──► Detector (YOLO + ByteTrack + postura) ──► RuleEngine (zonas y reglas)
                                                                                      │
API .NET ◄── eventos + evidencias, métricas, heartbeat ◄── Outbox (reintentos)
API .NET ──► /cameras/{id}/snapshot.jpg, /cameras/{id}/stream.mjpeg, /config/reload
```

## Qué detecta

| Regla | Cómo |
|---|---|
| Incumplimiento de EPP | El EPP se asigna a la persona que lo contiene. Un elemento falta si no aparece en ≥ 70 % de los frames de la ventana (`minDurationSec`), para tolerar oclusiones. |
| Ingreso a zona restringida | Punto de apoyo (centro inferior de la caja) dentro del polígono durante `minDurationSec`. |
| Permanencia en zona de peligro | Estancia continua ≥ `MaxDwellSeconds`. |
| Proximidad | Distancia al polígono ≤ `ProximityDistance` (fracción del ancho de la imagen). |
| Aforo excedido | Personas en la zona ≥ `MaxOccupancy` durante `minDurationSec`. |
| Inactividad | Sin desplazamiento (> 2 % de la imagen) durante `InactivitySeconds`. |
| Posible accidente | Persona más ancha que alta **y** torso a ≥ 60° de la vertical (modelo de postura) durante ≥ 2 s. Siempre requiere validación humana en la plataforma. |
| Condición insegura | Objeto estático en zona de circulación (solo si se configura `OBJECT_MODEL`, p. ej. `yolo11n.pt`; clases COCO). |

**Métricas anónimas:**
- ocupación por zona, en ventanas de 10 s;
- sesiones de permanencia y desplazamientos entre zonas;
- intervalos de inactividad.

Los IDs de track son temporales: **no hay reconocimiento facial ni identidades**.

**Privacidad:** los rostros se **pixelan** en el video en vivo y en las evidencias de las alertas de cada cámara que tenga activa la opción «Pixelar rostros» (activa por defecto), y siempre en el snapshot del editor de zonas. Las evidencias ya enviadas no cambian: el pixelado queda grabado en la imagen. En el video en vivo, que muestra fotogramas más recientes que el último análisis, la zona pixelada se amplía, y si el análisis se detiene más de 1 s el video se congela en lugar de mostrar rostros sin pixelar. Se usan los puntos de la cara del modelo de postura y, si no hay, la parte superior de la caja de la persona.

## Motor de reglas (`carlyn_inference/rules/`)

Cada regla es una clase. `RuleEngine` no conoce ninguna regla concreta: solo coordina.
- Actualiza los tracks y la pertenencia a zonas.
- Ejecuta las reglas registradas en una tabla indexada por `EventType`.
- Acumula las métricas (ocupación, permanencia e inactividad).

| Archivo | Contenido |
|---|---|
| `models.py` | `EventType`, observaciones (`PersonObs`, `ObjectObs`), `EventOut` y métricas |
| `state.py` | `EngineState`: tracks, presencias por zona, objetos, *cooldowns* y búferes de métricas, compartido por todas las reglas |
| `base.py` | Las cuatro interfaces de regla, según su alcance |
| `epp.py`, `restricted.py`, `dwell.py`, `inactivity.py`, `proximity.py`, `fall.py`, `occupancy.py`, `unsafe.py` | Una regla por archivo |
| `registry.py` | `default_rules()`: la tabla `EventType → regla` |
| `engine.py` | `RuleEngine` |

| Interfaz | Se evalúa | Ejemplos |
|---|---|---|
| `PersonZoneRule` | por persona y zona (dentro o fuera; `track.zones` lo indica) | EPP, ingreso restringido, permanencia, inactividad, proximidad |
| `PersonRule` | por persona | posible accidente |
| `ZoneRule` | por zona, con el número de personas dentro | aforo |
| `FrameRule` | una vez por frame, con los objetos | condición insegura |

### Cómo agregar una regla

1. Agrega el tipo a `EventType` en `models.py`. Debe coincidir con el `type` de la regla configurada en la API.
2. Crea `rules/<nombre>.py` con una clase que herede de la interfaz adecuada:
   - define `event_type`;
   - implementa `evaluate(...)`;
   - lee la configuración con `zone.rule(self.event_type)` y `zone.threshold(...)`;
   - usa `state.cooldown_ok(rule, clave, now)` antes de emitir;
   - guarda el estado propio en `EngineState` (o en `Presence`/`Track` si es por persona).
3. Regístrala en `default_rules()` de `registry.py`. El orden de la tabla solo define el orden de los eventos dentro de un frame.
4. Agrega un test en `tests/test_rule_strategies.py` que evalúe la clase sin el motor.

`RuleEngine`, `worker.py` y las demás reglas no cambian. Para pruebas también se puede pasar una tabla propia: `RuleEngine(camera, {**default_rules(), "MiRegla": MiRegla()})`.

## Instalación

```bash
python -m venv C:\venvs\carlyn
C:\venvs\carlyn\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu128
C:\venvs\carlyn\Scripts\pip install -r requirements-dev.txt
```

## Configuración (variables de entorno)

| Variable | Descripción | Por defecto |
|---|---|---|
| `API_BASE_URL` | URL de la API .NET | `http://localhost:5000` |
| `INGEST_API_KEY` | Clave del nodo (debe coincidir con `Ingest:Nodes` de la API) | **obligatoria** |
| `INTERNAL_KEY` | Clave que la API envía en `X-Internal-Key` (`Inference:InternalKey`) | vacío (sin control) |
| `MODEL_PATH` | Pesos YOLO de EPP + persona | `../ml/runs/epp_v3_completo/weights/best.pt` |
| `DETECTION_MODE` | `two_stage`: personas con `PERSON_MODEL` y luego EPP sobre el recorte de cada persona a resolución completa; `single`: solo `MODEL_PATH` sobre el cuadro completo (modo anterior, como respaldo) | `two_stage` |
| `PERSON_MODEL`, `PERSON_CONF` | Modelo de personas de la primera etapa (COCO) y su confianza mínima (baja a propósito: ByteTrack solo inicia tracks desde 0,25) | `yolo11s.pt`, `0.2` |
| `MIN_PERSON_HEIGHT_PX` | Altura mínima (px de la imagen original) para evaluar el EPP de una persona. Las más pequeñas se cuentan y siguen, pero la regla de EPP las ignora | `150` |
| `TRACK_BUFFER_SEC` | Segundos que una persona que deja de verse (columna, camión, contraluz) conserva su ID de seguimiento. También es el tiempo tras el cual el motor de reglas cierra su permanencia | `4` |
| `DECODE_HW` | Decodificación del video RTSP o de archivo: `auto` usa el decodificador de la GPU (NVDEC, por D3D11VA en Windows) si está disponible y si no la CPU; `off` fuerza la CPU | `auto` |
| `MAX_BATCH` | Imágenes por llamada a la GPU (mosaicos SAHI, recortes de personas). No puede superar el batch con el que se exportaron los motores TensorRT | `8` |
| `HALF` | Media precisión (FP16) en el detector de personas. Pon `false` en una GTX serie 16 (p. ej. GTX 1650): allí los lotes de 2 o más imágenes en FP16, como los mosaicos SAHI, no detectan a nadie | `true` |
| `NO_SIGNAL_SEC` | Segundos de imagen negra, uniforme o con el logo del DVR antes de reportar la cámara sin señal (imagen congelada: 30 s). Mientras tanto no se analiza | `5` |
| `NO_SIGNAL_STATUS` | Estado que se envía en el heartbeat para una cámara sin señal; el motivo va en `error`. `Offline` solo para una API anterior al estado `NoSignal` | `NoSignal` |
| `EPP_IMGSZ`, `EPP_CROP_MARGIN` | Tamaño de inferencia de los recortes de EPP y margen alrededor de cada persona | `640`, `0.15` |
| `POSE_MODEL` | Modelo de postura (caídas y pixelado de rostros); vacío lo desactiva | `yolo11n-pose.pt` |
| `OBJECT_MODEL` | Modelo COCO para condiciones inseguras; vacío lo desactiva | vacío |
| `DEVICE` | `auto`, `0` (GPU) o `cpu` | `auto` |
| `IMGSZ`, `CONF` | Resolución y confianza mínima de detección | `640`, `0.25` |
| `PORT` | Puerto HTTP del servicio | `8100` |
| `<REF>_USER`, `<REF>_PASS` | Credenciales de las cámaras con `credentialsRef = REF` (p. ej. `CAM_DVR1_USER`) | — |
| `INFERENCE_OVERRIDES` | JSON `{ "nombre o id de cámara": { "slice": {...}, "preprocess": {...}, "personConfidence": 0.2 } }`: reemplaza el bloque `inference` que envía la API para esa cámara, para pruebas. En producción se configura en la plataforma (Parámetros → Cámaras) | `{}` |
| `SOURCE_OVERRIDES` | JSON `{ "nombre o id de cámara": "fuente" }` para pruebas sin el DVR (video, `0` = webcam) | `{}` |
| `BLUR_STREAM` | Interruptor general del pixelado de rostros en el video en vivo. Con `true`, cada cámara decide con su opción «Pixelar rostros» de la plataforma; `false` lo desactiva en todas (las evidencias siguen la opción de cada cámara) | `true` |
| `VIEW_ONLY_CAMERAS` | Nombres o ids de cámaras separados por coma que solo muestran el video en vivo: sin análisis, reglas, alertas ni métricas, y sin usar la GPU. Si la cámara tiene «Pixelar rostros», no muestra video (sin análisis no se sabe dónde están las caras) | vacío |
| `STREAM_FPS` | Fotogramas por segundo del video en vivo. Es independiente del análisis, que va a los «FPS objetivo» de cada cámara; el límite real lo pone la cámara | `30` |
| `EVIDENCE_TRAINING_FRAME` | Cada alerta sube también su cuadro sin el recuadro del evento y a resolución completa (rostros pixelados si la cámara lo pide). La API lo usa en la exportación «Dataset de reentrenamiento» de Historial en lugar de la captura con recuadro. `false` lo desactiva (ahorra subida) | `true` |
| `DATASET_CAPTURE` | Nombres o ids de cámaras separados por coma (`*` = todas las analizadas) cuyos cuadros se guardan además de las que tienen «Guardar cuadros para entrenar el modelo» en la plataforma. Ver «Captura de dataset» | vacío |
| `DATASET_DIR` | Carpeta donde se crea `captura_nodo_<cámara>/` | `../ml/datasets` |
| `DATASET_INTERVAL_SEC`, `DATASET_HARD_INTERVAL_SEC` | Segundos mínimos entre cuadros guardados de una cámara: normales y casos difíciles | `120`, `30` |
| `DATASET_HARD_CONF` | Confianza de EPP por debajo de la cual un cuadro cuenta como caso difícil | `0.5` |
| `DATASET_MIN_CHANGE_PCT` | % de píxeles que deben cambiar respecto del último cuadro guardado (descarta escenas quietas) | `0.1` |
| `DATASET_MAX_MB` | Tamaño máximo de la carpeta de cada cámara; al llegar, la captura se detiene con un aviso en el log | `5000` |
| `MODELS_DIR` | Carpeta de los modelos entrenados desde la plataforma (`<versión>/weights/best.pt`). Ver «Reentrenamiento desde la plataforma» | `../ml/models` |
| `TRAINING_BASE_DATASET` | Dataset YOLO que se une a las imágenes etiquetadas en la plataforma al reentrenar | `../ml/epp_unificado_persona_v3` |
| `TRAINING_IMGSZ`, `TRAINING_BATCH`, `TRAINING_WORKERS` | Resolución, imágenes por lote y procesos de carga del reentrenamiento. `TRAINING_BATCH=-1` (AutoBatch) elige el lote que ocupa ~60 % de la memoria de la GPU, así sirve igual en la RTX 5070 que en una GTX 1650 de 4 GB; un número fijo (p. ej. `4`) lo fuerza | `640`, `-1`, `4` |
| `REMOTE_LOG_LEVEL` | Nivel mínimo de los logs que se envían a la API para la página **Logs del sistema** (`DEBUG`, `INFO`, `WARNING`, `ERROR`); `OFF` lo desactiva | `INFO` |

## Ejecución

En PowerShell, desde la carpeta `inference`:

```powershell
$env:INGEST_API_KEY = "dev-ingest-key-change-me-0123456789"
$env:INTERNAL_KEY = "dev-internal-key"
C:\venvs\carlyn\Scripts\python -m carlyn_inference
```

En PowerShell `set` no define variables de entorno: hay que usar `$env:NOMBRE = "valor"`. Las variables solo valen para esa ventana.

El servicio descarga su configuración de la API (cámaras activas, zonas y reglas) y la vuelve a consultar cada 30 s. También la recarga al instante cuando la API llama a `/config/reload`.

## Fuentes de video

La fuente de cada cámara se elige en la plataforma (**Parámetros → Cámaras → Nueva cámara → Fuente de video**), sin tocar este servicio:

| Opción del formulario | `streamUrl` | Qué captura |
|---|---|---|
| Cámara IP / DVR | `rtsp://192.168.100.14:554/Streaming/Channels/102` | El canal del DVR. Usuario y clave se leen de `<REF>_USER` / `<REF>_PASS` en este equipo |
| Ventana (Hik-Connect / iVMS) | `window:Hik-Connect:0,0,960,540` | Una ventana del escritorio de este equipo. El formulario lista las ventanas abiertas y muestra una vista previa para arrastrar la región de una cámara de la cuadrícula |
| Cámara USB | `webcam:0` | Una cámara conectada a este equipo (0 = la primera) |

Al guardar, el servicio abre la nueva fuente en segundos. Si se cambia la fuente de una cámara, la reabre sin reiniciarse.

**Captura de ventanas en el PC de la empresa.** Se captura lo que se ve en pantalla, así que:
- Hik-Connect o iVMS-4200 debe estar abierto con la vista en vivo, **sin minimizar ni tapar**. Conviene un monitor (o escritorio) dedicado.
- La sesión de Windows debe estar **iniciada y desbloqueada**. Desactiva el bloqueo de pantalla y la suspensión, y no cierres la sesión de Escritorio remoto: con la pantalla bloqueada no hay imagen.
- Este servicio debe ejecutarse en esa misma sesión de usuario, no como servicio de Windows, que no ve el escritorio.
- No cambies el diseño de la cuadrícula ni el tamaño de la ventana después de marcar las regiones; si cambian, vuelve a marcarlas.
- La región está en píxeles del área interna de la ventana, así que funciona aunque la ventana se mueva de sitio.

La «Cámara USB» y la «Ventana» siempre son del **equipo donde corre este servicio**, no del navegador del usuario. Así funciona aunque la plataforma se abra desde un dominio en otro equipo.

**Pruebas locales.** `SOURCE_OVERRIDES` reemplaza la fuente sin tocar la plataforma, por ejemplo con un video de la empresa:

```powershell
$env:SOURCE_OVERRIDES = '{"Soldadura - Nave 1": "C:/ruta/video.mp4"}'
```

## Captura de dataset para Roboflow

Con **«Guardar cuadros para entrenar el modelo»** activo en la cámara (Parámetros → Cámaras), o con `DATASET_CAPTURE`, el servicio guarda, mientras trabaja, cuadros de las cámaras para etiquetarlos y reentrenar el modelo de EPP. No usa la GPU: aprovecha las detecciones que ya hizo. La compresión y la escritura en disco van en un hilo aparte; si el disco se atrasa, se pierde el cuadro, no el análisis.

```powershell
$env:DATASET_CAPTURE = "Camara 1"      # o "*" para todas las cámaras analizadas
C:\venvs\carlyn\Scripts\python -m carlyn_inference
```

Qué guarda de cada cámara:

- **Solo cuadros con personas**, y solo si la escena cambió respecto del último guardado.
- **Como máximo uno cada 2 minutos**, o uno cada 30 s en los **casos difíciles**: un EPP con confianza menor a 0,5, una persona evaluada sin ningún EPP, o una persona que aparece o desaparece. Son los cuadros que más enseñan al modelo una vez corregidos.
- **El cuadro original a resolución completa** de la fuente configurada (use el *main stream*): sin la corrección de CLAHE ni el pixelado de rostros, porque para etiquetar hay que ver el EPP.

La carpeta `ml/datasets/captura_nodo_<cámara>/` queda lista para subirla a Roboflow:

- `images/`: `nodo_camara1_20261128-101530_00012.jpg` (cámara, día y hora real, para separar train/valid/test por día);
- `labels/`: las detecciones del modelo como etiquetas YOLO sugeridas, con las 8 clases unificadas. **Hay que revisarlas todas**;
- `data.yaml`.

La numeración continúa entre reinicios. La fusión de datasets ignora las carpetas `captura_*`, así que nada entra al entrenamiento sin revisar. Las imágenes muestran a los trabajadores sin pixelar: la carpeta queda solo en el PC de la empresa, y conviene vaciarla después de subirla. La subida a Roboflow es manual (sección 2 de `ml/training/README.md`).

**Etiquetado en la plataforma (lo habitual):** cada noche a la 01:00 la API pasa los días anteriores a **Parámetros → Entrenamiento del modelo › Etiquetado** como imágenes pendientes, con estas detecciones como sugerencias, y los borra de este PC (así no se llena `DATASET_MAX_MB`). El PC tiene que estar encendido a esa hora; si no, se agregan la noche siguiente o con «Agregar imágenes › Equipo de IA › Agregar los días anteriores a hoy». Flujo semanal sugerido: etiquetar durante la semana y reentrenar el fin de semana desde **Reentrenar**, que muestra cuántas imágenes nuevas hay desde el último entrenamiento.

**Descarga desde la plataforma:** en **Historial y reportes → Dataset de las cámaras** (supervisores y administradores) aparece cada día capturado por cámara, con su número de cuadros y tamaño. Cada día se descarga como ZIP listo para Roboflow y, después, se puede borrar del PC de la empresa desde el mismo diálogo. Si la carpeta había llegado a `DATASET_MAX_MB`, la captura se reanuda. La API pide el ZIP a este servicio (`/dataset/...`, con `X-Internal-Key`), así que el PC tiene que estar encendido y con el servicio corriendo. Cada descarga y cada borrado quedan en la auditoría.

## Reentrenamiento desde la plataforma

Para enseñar al modelo un EPP nuevo sin salir de la plataforma (`carlyn_inference/training.py`):

1. En **Parámetros → Clases EPP** se crea la clase (el código es el nombre de la clase en el modelo, p. ej. `casco`). Mientras el modelo no la conozca aparece como «Sin entrenar».
2. En **Parámetros → Entrenamiento del modelo › Etiquetado** se agregan imágenes (cuadros de alertas, días capturados por este equipo o fotos subidas) y se dibujan las cajas. Los días capturados traen las detecciones del modelo como sugerencias.
3. En **Reentrenar** se elige el número de épocas. La API llama a `POST /training/{jobId}` y este equipo descarga las imágenes etiquetadas, las une con `TRAINING_BASE_DATASET` (las clases se remapean por nombre), **pausa el análisis de todas las cámaras** (quedan en solo video) y ajusta el modelo activo con Ultralytics. La plataforma muestra una barra de progreso que avanza lote por lote (época y lote en curso, porcentaje y tiempo restante, que este equipo calcula con la velocidad medida) y permite cancelarlo.
4. Al terminar compara el modelo nuevo con el actual en el split de validación (mAP50 por clase), guarda los pesos en `MODELS_DIR/<versión>/weights/best.pt`, reanuda el análisis con el modelo de siempre y envía las métricas.
5. En **Modelos** el administrador revisa las métricas y lo activa. La configuración trae `model.activeVersion` y el servicio reinicia las cámaras con esos pesos; «Volver al modelo del equipo de IA» regresa a `MODEL_PATH`.

Advertencias:

- **Pocas imágenes:** con menos de unas 50 cajas de la clase nueva el resultado es solo una prueba; para producción se necesitan cientos, de varias cámaras y días.
- **El dataset base no tiene la clase nueva:** si en esas imágenes aparece el EPP nuevo sin etiquetar, el modelo lo aprende como fondo. Por eso el modelo nuevo no se activa solo y conviene comparar también las clases existentes.
- **Sin alertas mientras entrena:** en la RTX 5070 son del orden de 1–2 h para 60 épocas.
- **GTX 1650 (4 GB):** entrena varias veces más lento. Ultralytics desactiva allí la media precisión (AMP), así que entrena en FP32, y el lote es más chico. Con `TRAINING_BATCH=-1` el lote se ajusta solo y, si aun así falta memoria en la primera época, Ultralytics lo reduce a la mitad y reintenta. Cuente con muchas horas para 60 épocas: conviene empezar con pocas (10–20), ver el tiempo restante en la barra y entrenar fuera del horario de trabajo. Después del primer entrenamiento, la plataforma estima la duración con la velocidad medida en este equipo.
- **TensorRT:** el modelo nuevo se usa en `.pt`. Si se quiere exportar a TensorRT, siga la sección siguiente con `MODELS_DIR/<versión>/weights/best.pt` y apunte `MODEL_PATH` al motor.

## TensorRT (HU-35)

En la PC de inferencia, con las mismas variables de entorno que el servicio:

```powershell
pip install "tensorrt-cu12>=10.8,<12"
C:\venvs\carlyn\Scripts\python -m carlyn_inference.export
```

Genera motores FP16 con batch dinámico (`*_fp16_640_b8.engine`) junto a cada modelo, e imprime los valores de `PERSON_MODEL`, `MODEL_PATH`, `POSE_MODEL` y `MAX_BATCH` para el servicio. Un motor solo funciona en la GPU y la versión de TensorRT que lo generaron. En la RTX 5070, el pipeline procesa un 58 % más de cuadros que con los `.pt` (ver `docs/benchmarks`).

## Benchmark del equipo (HU-35)

Mide el mismo pipeline del servicio (detección + tracking, pose, pixelado y codificación) y guarda el resultado en `docs/benchmarks/` (JSON + resumen). Ver [docs/benchmarks/README.md](../docs/benchmarks/README.md).

```bash
# Video o carpeta de imágenes
C:\venvs\carlyn\Scripts\python -m carlyn_inference.benchmark --label linea-base offline --source C:/ruta/video.mp4 --resize 1280x720
# Cámaras reales del nodo (detenga antes el servicio; no envía nada a la API)
C:\venvs\carlyn\Scripts\python -m carlyn_inference.benchmark --label linea-base live --seconds 120
```

En la GTX 1650 de la empresa conviene un modelo YOLO11s (`ml/training/train.py --modelo yolo11s.pt`) y 3–5 FPS por cámara.

## Tests

```bash
C:\venvs\carlyn\Scripts\python -m pytest -q
```

Cubren el motor de reglas (sin GPU), la asociación EPP–persona, el ángulo del torso, el pixelado, el cliente de la API con reintentos, el orquestador y el servidor HTTP.
