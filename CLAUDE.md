# SeñaViva

Intérprete por webcam del alfabeto dactilológico de la Lengua de Señas Chilena (LSCh).
Mejora el enfoque del paper `Paper.pdf` (Rojas, Mamani, Aracena — Ingeniare 2025, "SeñaUtaEduca").

## Reglas del proyecto

- **Windows nativo + PowerShell.** Nada de WSL ni comandos POSIX en las instrucciones al usuario.
- **Python 3.14** (`D:\Python\python.exe`) en un venv en `.venv`. El usuario verificó que mediapipe,
  opencv-contrib, scikit-learn, pillow y torch tienen versión para 3.14 en Windows: **no instalar 3.12**.
  Ejecutar siempre con `.\.venv\Scripts\python.exe ...`
  (no hace falta activar el venv, así se evita el problema de ExecutionPolicy con `Activate.ps1`).
- PowerShell 5.1 rompe las comillas dobles al pasar `python -c "..."` a un exe nativo: para pruebas usar un script `.py`.
- Versiones probadas: mediapipe 1.2.3, opencv-contrib 5.1.0.95, numpy 2.5.5, pillow 13.0.0, scikit-learn 1.9.1,
  piper-tts 1.8.0, faster-whisper 1.2.1 (ctranslate2 4.9.1), torch 2.14.1+cu130 (ver `requirements.txt`).
- **CUDA y Whisper:** torch trae cuBLAS/cuDNN de CUDA 13; ctranslate2 (faster-whisper) pide los de CUDA 12
  (`cublas64_12.dll`). Vienen de `nvidia-cublas-cu12` / `nvidia-cudnn-cu12` y `escuchar.registrar_dlls_cuda12()`
  los registra antes de cargar Whisper. Probado: torch (GRU cuDNN) y Whisper conviven en el mismo proceso.
- Modelos descargados la primera vez en `modelos/`: `hand_landmarker.task`, `voces/` (Piper, ~63 MB),
  `whisper/` (large-v3-turbo, ~1,6 GB).
- **MediaPipe HandLandmarker con la Tasks API** (`mediapipe.tasks.python.vision`).
  `mp.solutions` ya no existe en versiones recientes: no usarlo, ni para dibujar.
  Las conexiones de la mano se definen a mano en `comun.py`.
- El modelo `hand_landmarker.task` **se descarga solo la primera vez** a `modelos/`
  (lo hace `comun.asegurar_modelo()`). Se carga con `model_asset_buffer` (bytes), no con ruta,
  para evitar problemas de MediaPipe con rutas no ASCII.
- **Rutas y nombres de archivo sin Ñ ni tildes.** Dentro de los archivos (etiquetas, CSV) la Ñ sí se permite;
  abrir siempre con `encoding="utf-8"`.
- **Texto en pantalla con Pillow** (`comun.poner_texto`), porque `cv2.putText` no dibuja Ñ ni tildes.
  Los títulos de ventana de OpenCV van en ASCII.
- **Orientación (comprobado por el usuario):** la webcam entrega la imagen sin espejar y MediaPipe 1.2.3
  acierta Derecha/Izquierda con ese cuadro tal cual → `comun.VOLTEAR_CUADRO = False`
  (con volteo la lateralidad salía invertida). Leer siempre con `comun.leer_cuadro()`, nunca `cv2.flip` suelto.
- **Vista espejo solo visual:** `comun.vista_pantalla()` espeja la imagen y los puntos *para dibujar*
  (`ESPEJO_PANTALLA = True`, tecla E). Lo que se guarda y lo que se clasifica es siempre el cuadro de la cámara.
- **CSV de captura** (`datos/capturas.csv`, UTF-8): `toma, persona, etiqueta, mano, score, cuadro, t_ms, ancho, alto,
  x0, y0, z0 … x20, y20, z20`. Puntos crudos de MediaPipe (x, y en 0..1). Pasar a píxeles con ancho/alto en `comun`.
  Solo cuadros con exactamente una mano. `mano` = `Right`/`Left` de MediaPipe.
- Rendimiento medido en Fase 0: ~30 FPS (límite de la webcam).
- Cámara: `cv2.VideoCapture(i, cv2.CAP_DSHOW)` (abre más rápido en Windows que MSMF).

## Repositorio
- Público: https://github.com/ancastanedab/senaviva (licencia GPL-3.0). `main` protegida con una regla
  ("Proteger main"): solo por PR, sin push forzado ni borrado. **El usuario mezcla los PRs**: trabajar en una rama,
  abrir el PR y no mezclarlo.
- Commits firmados con el Gmail del usuario (config local del repo). **Commits y PRs sin "Co-Authored-By" ni
  "Generated with Claude Code".**
- No se suben: `datos/` (tomas del usuario), `Paper.pdf`, `.venv`, modelos descargables. Sí se suben los modelos
  entrenados y `modelos/avatar_formas.npz` (poses del avatar, para que funcione sin `datos/`; `avatar.py` lo
  actualiza solo si cambió).

## Mejoras respecto al paper

| Paper | SeñaViva |
|---|---|
| Normalización por bounding box en coordenadas normalizadas (deforma con la relación de aspecto) | Puntos en píxeles, muñeca como origen, mano izquierda reflejada, escala por tamaño de la mano |
| Precisión 98,51% probablemente con división por cuadro (fuga de datos entre cuadros casi idénticos) | Evaluación separando por **toma** (GroupKFold / split por id de toma) + matriz de confusión con las letras más confundidas |
| Sin aumento de datos | Aumento con rotación y ruido |
| Letra = clase más probable del cuadro actual | Predicción suavizada en el tiempo; la letra se escribe al mantenerla ~1 s |
| Letras dinámicas como subclases estáticas encadenadas | Fase 2: modelo de secuencias (PyTorch + CUDA) |
| pyttsx3 | Fase 2: Piper (voz) + Whisper (oyente → texto) |

## Plan

### Fase 0 — Entorno ✅
- [x] `requirements.txt`, `comun.py` (descarga del modelo, detector, dibujo, texto con Pillow)
- [x] `probar_camara.py`: cámara con los 21 puntos dibujados — confirmado por el usuario (~30 FPS)

### Fase 1 — Letras estáticas ✅ (el usuario confirmó que el intérprete funciona en vivo)
1. [x] `etiquetas.txt`: una etiqueta por línea (acepta Ñ, `#` = comentario; incluye `NADA` = reposo/transición).
   `capturar.py`: flechas cambian etiqueta, **espacio** graba una toma (2 s, tras 0,6 s de espera),
   retroceso borra la última toma de la sesión. Columna `persona` para evaluar luego también por persona.
   - [x] Letras con movimiento comentadas por el usuario: G, J, Ñ, S, X, Z (quedan 21 estáticas + NADA).
   - [x] El usuario grabó tomas de las 21 letras + NADA.
2. [x] `comun.normalizar_lote` / `normalizar` (VERSION_NORMALIZACION = 1). Escala = media de 4 segmentos
   de la palma en 3D. No se corrige rotación (la orientación distingue letras en LSCh).
3. [x] `entrenar.py` probado con datos sintéticos (`--csv` permite otro archivo). Modelo →
   `modelos/clasificador_estatico.joblib`, matriz → `resultados/matriz_confusion.png`.
   Falta correrlo con datos reales.
   - **Q en LSCh = índice apoyado en el mentón** (dato del usuario). El modelo solo ve la forma y orientación
     de la mano (origen en la muñeca), no dónde está respecto de la cara. Si Q se confunde con otra letra
     de forma parecida, agregar referencia de la cara (FaceLandmarker, p. ej. mentón/nariz) a captura,
     normalización e intérprete, y regrabar Q y las letras con que se confunda.
   - Entrenamiento 30/11 (datos reiniciados; 208 tomas, 20 letras, solo p1, misma sesión): 99,1 % por cuadro,
     99,5 % por toma. Mayor confusión M→P (8 %), luego H→K (2 %). Faltan Y y NADA.
     Tomas de A (5) y B (3) grabadas con la mano izquierda → la reflexión funciona.
   - Con Y y NADA (229 tomas, 22 clases): 98,6 % por cuadro, 99,6 % por toma. NADA recall 86 %
     (solo ~29 cuadros/toma: la mano se pierde al moverse) y se va a B/Q/T; M→P 9 %; C→D/I/U ~5 %.
   - 03/12: +9 M y +5 P (243 tomas): 98,9 % por cuadro, 99,6 % por toma. **M→P bajó de 9 % a 0,9 %.**
     Lo más débil ahora: NADA (recall 78 %, se va a I 10 %), U→V 2 %, H→K 2 %.
     Modelo anterior respaldado en `modelos/clasificador_estatico_v1.joblib`.
   - Primer entrenamiento real (25 tomas, 7 letras evaluables): 84 % por cuadro; confusiones B/C/E/F.
     Las clases con 1 sola toma entran al modelo pero no a la evaluación.
4. [x] `interprete.py` (lógica probada con probabilidades simuladas; falta prueba en vivo del usuario).
   Media móvil exponencial de probabilidades (`--alfa`), umbral (`--umbral`), sostener ~1 s (`--sostener`,
   +/-). NADA nunca se escribe. La misma letra no se repite hasta soltarla (permite LL, RR…).
   Teclas: Espacio, Retroceso (borrar), Supr (limpiar).
   - `tomas.py`: listar tomas por etiqueta, borrar por id o cambiar etiqueta (`--etiquetar W id…`);
     respaldo en `datos/<archivo>.bak.csv`. `--secuencias` opera sobre `datos/secuencias.csv`.

### Fase 2 — Secuencias, voz y oyente (entrenado con datos reales; falta prueba en vivo de secuencias)
- [x] **Voz (Piper)** `voz.py`: hilo aparte, voz `es_MX-claude-high` por defecto (no hay voz chilena en Piper),
  `--velocidad`, `--salida` (salida por defecto de Windows = monitor VX2728 por HDMI). Letras sueltas se dicen
  por su nombre ("be", "eme"…). En `interprete.py`: modos palabras / letras y palabras / solo letras / apagada (V),
  Enter dice todo, espacio automático tras ~2 s de **reposo** (`--espacio-auto`): solo cuenta mano bajada o NADA,
  no una transición lenta entre letras (antes "ANDER" se cortaba en "ANDE" + "R").
  ✅ Confirmado por el usuario (voz y oyente funcionan en vivo, 30/11).
- [x] **Oyente → texto (Whisper)** `escuchar.py`: faster-whisper large-v3-turbo en GPU (float16), corte de frases por
  volumen con umbral adaptativo, filtro de alucinaciones típicas ("Subtítulos por Amara.org"…). Probado ida y
  vuelta Piper → Whisper: 3/3 frases exactas, ~0,3 s por frase. Ventana propia o `interprete.py --escuchar`
  (subtítulos sobre el texto, M = micrófono; no escucha mientras habla nuestra propia voz).
  **Micrófono:** el predeterminado de Windows es el de un "Wireless Controller" que no capta nada (RMS ≈ 0);
  por eso `escuchar.MICROFONO_POR_DEFECTO = "WEBCAM"` (se busca por nombre, versión MME a 16 kHz).
  Probado con micrófono real (Piper por parlantes del monitor → mic de la webcam → Whisper): frase exacta.
  `hotwords` con "SeñaViva" para que no la escriba "señaliva".
- [x] **Secuencias** (`secuencias.py`, `entrenar_secuencias.py`, `capturar.py --secuencias`,
  `etiquetas_secuencias.txt`): ventana de 2 s → 32 pasos × 132 rasgos (forma de mano dominante + trayectoria de
  la muñeca en palmas + otra mano). Modelo Conv1D + GRU bidireccional. Las tomas estáticas se usan como NADA;
  pesos 1/√n por clase; negativos "congelados" (seña con movimiento quieta = NADA) contra falsos positivos.
  `VigiaSecuencias` en vivo: umbral 0,85, 2 confirmaciones, pausa tras detectar. En `interprete.py`: reemplaza la
  letra estática recién escrita si era el inicio del movimiento (I→J), no escribe estáticas con la mano rápida
  (`--vel-max`), palabras completas con voz.
  - Probado con secuencias **sintéticas** (formas reales + trayectorias inventadas): 95 % separando por toma;
    en vivo simulado 70/70 detectadas una sola vez y 0/229 estáticas con falsa detección.
    Lo que queda de confusión (D quieta→X, N quieta→Ñ) es porque las tomas estáticas tienen tanto movimiento
    como las sintéticas (p90 1,6 palmas): no seguir afinando con sintéticos.
  - [x] 03/12: el usuario grabó G J Ñ S X Z (10–12 tomas c/u). Z = **mano cerrada** con movimiento (confirmado por
    el usuario; se borró una primera tanda de Z con índice estirado). Entrenado con las 243 estáticas como NADA:
    99,4 % por toma, ventana corrida ±0,4 s ≈ 99,5 %. Confusiones: Z→X 1 toma, NADA→J 1 toma.
  - [ ] Falta: prueba en vivo; tomas de NADA **con movimiento** (aún ninguna); palabras.
- [x] **Avatar que deletrea** (`avatar.py`, opción 1 de "al revés": voz → mano animada). Sin grabar nada nuevo:
  letras estáticas = pose medoide de `capturas.csv`; G J Ñ S X Z = toma más típica de `secuencias.csv`
  recortada al movimiento (forma + trayectoria de muñeca), máx. 1,3 s. Transiciones suavizadas (0,22 s),
  sostener 0,45 s, letra doble corrida al lado, mano baja en reposo. Mano estilizada dibujada con OpenCV
  (cápsulas por profundidad z, supermuestreo ×2, ~6 ms/cuadro), vista como la cámara = como la ve quien mira.
  `interprete.py --avatar` (activa `--escuchar`) abre una segunda ventana. Probado: Piper por parlantes →
  mic → Whisper → avatar ("Hola, me llamo Javiera."). [ ] Falta que el usuario lo vea en vivo.
  - Siguientes opciones (no empezadas): 2) palabras LSCh con diccionario de señas grabadas (manos + pose + cara)
    y español → glosas; 3) avatar 3D. Advertencia dada: validar con personas sordas usuarias de LSCh.
- [ ] Siguiente: referencia de la cara (Q en el mentón; muchas palabras de LSCh se ubican respecto al cuerpo).

## Forma de trabajo
Avanzar paso a paso y esperar confirmación del usuario antes de pasar a la siguiente etapa
(salvo que pida avanzar solo: entonces probar todo lo posible sin él, con datos sintéticos o grabados,
y dejarle claro qué falta probar en vivo).

## Comandos
```powershell
.\.venv\Scripts\python.exe probar_camara.py
.\.venv\Scripts\python.exe capturar.py [--persona p1]              # letras estáticas
.\.venv\Scripts\python.exe capturar.py --secuencias                # letras con movimiento / palabras
.\.venv\Scripts\python.exe tomas.py [--secuencias] [--etiqueta X | --borrar ID… | --etiquetar Y ID…]
.\.venv\Scripts\python.exe entrenar.py
.\.venv\Scripts\python.exe entrenar_secuencias.py [--zurdo]
.\.venv\Scripts\python.exe interprete.py [--escuchar] [--avatar] [--sin-voz] [--sin-secuencias]
.\.venv\Scripts\python.exe avatar.py ["texto"] [--escuchar] [--velocidad 1.0] [--video x.mp4]
.\.venv\Scripts\python.exe voz.py "texto" [--listar] [--salida N]
.\.venv\Scripts\python.exe escuchar.py [--listar] [--microfono N] [--archivo x.wav]
```
