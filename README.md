# SeñaViva

Intérprete por webcam del **alfabeto dactilológico de la Lengua de Señas Chilena (LSCh)**, en Python,
con voz para la persona oyente y un avatar que deletrea lo que ella dice.

- **Señas → texto y voz:** reconoce las 27 letras (A–Z con Ñ). Las 21 estáticas con un clasificador por cuadro;
  G, J, Ñ, S, X y Z (con movimiento) con un modelo de secuencias en GPU. Al mantener una letra ~1 s se
  escribe, y al cerrar cada palabra la dice una voz (Piper).
- **Voz → texto:** lo que dice la persona oyente se transcribe con Whisper y aparece como subtítulo.
- **Voz → avatar:** una mano animada deletrea en LSCh lo que dice la persona oyente.

Todo corre en local; nada se envía a internet (solo se descargan los modelos la primera vez).

> SeñaViva deletrea; no traduce la LSCh, que tiene su propio vocabulario y gramática. Es una herramienta de apoyo
> y aprendizaje: no reemplaza a un intérprete.

## Origen

Mejora el enfoque de *I. Rojas Flores, M. Mamani Chambi y D. Aracena Pizarro, "Tecnologías de reconocimiento de
manos para fomentar la inclusión: interpretación automática del lenguaje de señas chilena", Ingeniare. Revista
chilena de ingeniería 33:7 (2025)*:

| Paper | SeñaViva |
|---|---|
| Normalización por bounding box en coordenadas 0..1 (se deforma con la relación de aspecto) | Puntos en píxeles, muñeca como origen, mano izquierda reflejada, escala por tamaño de la palma |
| Evaluación por cuadro (cuadros casi idénticos en entrenamiento y prueba) | Evaluación separando por **toma**, matriz de confusión y letras más confundidas |
| Sin aumento de datos | Aumento con rotación y ruido |
| Letra = clase del cuadro actual | Predicción suavizada en el tiempo; la letra se escribe al mantenerla ~1 s |
| Letras con movimiento como poses estáticas | Modelo de secuencias (Conv1D + GRU bidireccional, PyTorch + CUDA) |
| pyttsx3 | Piper (voz neuronal) + Whisper (oyente → texto) + avatar |

Resultados con los datos del autor (una persona, separando por toma): letras estáticas **99,6 %** por toma;
letras con movimiento **99,4 %**.

## Requisitos

- Windows 10/11 con PowerShell, webcam y micrófono.
- Python 3.14 (probado; también debería funcionar con 3.12+).
- GPU NVIDIA para las letras con movimiento y Whisper (probado en una RTX 3060). Sin GPU funcionan las
  letras estáticas, la voz y el avatar.

## Instalación

```powershell
git clone https://github.com/ancastanedab/senaviva.git
cd senaviva
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe probar_camara.py      # la mano con sus 21 puntos
```

La primera vez se descargan solos el modelo de manos de MediaPipe (~7 MB), la voz de Piper (~60 MB) y
Whisper large-v3-turbo (~1,6 GB, solo si se usa el oyente).

## Uso

```powershell
.\.venv\Scripts\python.exe interprete.py                 # señas → texto y voz
.\.venv\Scripts\python.exe interprete.py --escuchar      # + subtítulos de la persona oyente
.\.venv\Scripts\python.exe interprete.py --avatar        # + avatar que le deletrea a quien seña
.\.venv\Scripts\python.exe avatar.py "hola"              # solo el avatar
```

Teclas del intérprete: Espacio (cerrar palabra), Enter (decir todo), Retroceso (borrar), Supr (limpiar),
V (modo de voz), +/- (tiempo para escribir), E (espejo), M (micrófono), Q/Esc (salir).

Los modelos incluidos (`modelos/`) se entrenaron con **una sola persona**. Para que funcione bien contigo,
graba tus propias tomas y reentrena:

```powershell
.\.venv\Scripts\python.exe capturar.py --persona yo                  # letras estáticas (lista en etiquetas.txt)
.\.venv\Scripts\python.exe capturar.py --persona yo --secuencias     # letras con movimiento (etiquetas_secuencias.txt)
.\.venv\Scripts\python.exe tomas.py                                  # revisar, borrar o reetiquetar tomas
.\.venv\Scripts\python.exe entrenar.py
.\.venv\Scripts\python.exe entrenar_secuencias.py
```

Las tomas se guardan en `datos/` como coordenadas de los 21 puntos de la mano (sin imágenes) y no se suben al repo.

## Archivos

| Archivo | Qué hace |
|---|---|
| `comun.py` | Detector (MediaPipe Tasks), cámara, normalización única, texto con Pillow |
| `capturar.py`, `tomas.py` | Grabar y administrar tomas |
| `entrenar.py` | Clasificador de letras estáticas (scikit-learn MLP) |
| `secuencias.py`, `entrenar_secuencias.py` | Modelo de letras con movimiento (PyTorch) |
| `interprete.py` | Intérprete en vivo |
| `voz.py` | Voz con Piper |
| `escuchar.py` | Oyente con faster-whisper |
| `avatar.py` | Avatar que deletrea |
| `CLAUDE.md` | Reglas del proyecto, decisiones y estado del plan |

## Contribuir

Los PRs son bienvenidos. `main` está protegida: todo cambio entra por pull request y lo revisa el mantenedor.
Sobre todo se agradecen tomas de más personas (para que el modelo generalice) y la revisión de personas sordas
o intérpretes de LSCh.

## Licencia

[GPL-3.0](LICENSE).
