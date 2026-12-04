"""Utilidades compartidas de SeñaViva: modelo, detector, cámara, dibujo y texto."""

from __future__ import annotations

import time
import unicodedata
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

RAIZ = Path(__file__).resolve().parent
DIR_MODELOS = RAIZ / "modelos"
RUTA_MODELO = DIR_MODELOS / "hand_landmarker.task"
URL_MODELO = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)

# Conexiones de los 21 puntos (equivalente a HAND_CONNECTIONS de la API antigua).
CONEXIONES = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # pulgar
    (0, 5), (5, 6), (6, 7), (7, 8),          # índice
    (5, 9), (9, 10), (10, 11), (11, 12),     # medio
    (9, 13), (13, 14), (14, 15), (15, 16),   # anular
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # meñique y palma
]
PUNTAS = (4, 8, 12, 16, 20)

# Orientación del cuadro que se entrega a MediaPipe (y que se guarda en los CSV).
# Comprobado en este equipo: con el cuadro SIN voltear, MediaPipe 1.2.3 acierta Derecha/Izquierda.
# Si con otra cámara la lateralidad sale invertida, cambiar a True.
VOLTEAR_CUADRO = False

# Solo visual: mostrar la imagen como espejo (más natural para señar). No afecta datos ni detección.
ESPEJO_PANTALLA = True


# ---------------------------------------------------------------- modelo / detector

def asegurar_modelo() -> Path:
    """Descarga hand_landmarker.task la primera vez."""
    if RUTA_MODELO.exists() and RUTA_MODELO.stat().st_size > 0:
        return RUTA_MODELO
    DIR_MODELOS.mkdir(parents=True, exist_ok=True)
    temporal = RUTA_MODELO.with_suffix(".part")
    print(f"Descargando modelo de manos a {RUTA_MODELO} ...")
    urllib.request.urlretrieve(URL_MODELO, temporal)
    temporal.replace(RUTA_MODELO)
    print("Modelo descargado.")
    return RUTA_MODELO


def crear_detector(num_manos: int = 1,
                   conf_deteccion: float = 0.5,
                   conf_presencia: float = 0.5,
                   conf_seguimiento: float = 0.5) -> vision.HandLandmarker:
    """HandLandmarker en modo VIDEO (usar con detectar())."""
    datos = asegurar_modelo().read_bytes()  # buffer: evita problemas con rutas no ASCII
    opciones = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=datos),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=num_manos,
        min_hand_detection_confidence=conf_deteccion,
        min_hand_presence_confidence=conf_presencia,
        min_tracking_confidence=conf_seguimiento,
    )
    return vision.HandLandmarker.create_from_options(opciones)


class Detector:
    """Envuelve HandLandmarker y garantiza timestamps estrictamente crecientes."""

    def __init__(self, **kwargs):
        self._lm = crear_detector(**kwargs)
        self._ultimo_ms = -1

    def detectar(self, cuadro_bgr: np.ndarray) -> list[dict]:
        """Devuelve una lista de manos: {'mano': 'Right'|'Left', 'score': float,
        'crudos': ndarray (21, 3) tal como los entrega MediaPipe (x, y en 0..1, z relativo),
        'puntos': ndarray (21, 3) en píxeles (x, y) y z escalado al ancho}."""
        alto, ancho = cuadro_bgr.shape[:2]
        rgb = cv2.cvtColor(cuadro_bgr, cv2.COLOR_BGR2RGB)
        imagen = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ms = int(time.monotonic() * 1000)
        if ms <= self._ultimo_ms:
            ms = self._ultimo_ms + 1
        self._ultimo_ms = ms
        res = self._lm.detect_for_video(imagen, ms)

        manos = []
        for puntos, lateralidad in zip(res.hand_landmarks, res.handedness):
            crudos = np.array([[p.x, p.y, p.z] for p in puntos], dtype=np.float64)
            arr = (crudos * np.array([ancho, alto, ancho])).astype(np.float32)
            cat = lateralidad[0]
            manos.append({"mano": cat.category_name, "score": float(cat.score),
                          "crudos": crudos, "puntos": arr})
        return manos

    def cerrar(self):
        self._lm.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.cerrar()


# ---------------------------------------------------------------- cámara

def abrir_camara(indice: int = 0, ancho: int = 1280, alto: int = 720) -> cv2.VideoCapture:
    cam = cv2.VideoCapture(indice, cv2.CAP_DSHOW)
    if not cam.isOpened():
        cam = cv2.VideoCapture(indice)  # respaldo: backend por defecto (MSMF)
    if not cam.isOpened():
        raise RuntimeError(f"No se pudo abrir la cámara {indice}.")
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, ancho)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, alto)
    return cam


def leer_cuadro(cam: cv2.VideoCapture, voltear: bool | None = None):
    """Lee un cuadro y lo deja espejado (volteándolo si hace falta) ANTES de detectar.
    voltear=None usa VOLTEAR_CUADRO. Devuelve (ok, cuadro)."""
    ok, cuadro = cam.read()
    if ok and (VOLTEAR_CUADRO if voltear is None else voltear):
        cuadro = cv2.flip(cuadro, 1)
    return ok, cuadro


def vista_pantalla(cuadro: np.ndarray, manos: list[dict], espejo: bool | None = None):
    """Imagen para mostrar (espejada si corresponde) y copia de las manos con los puntos
    en coordenadas de esa imagen. Solo para dibujar: nunca guardar estos puntos."""
    espejo = ESPEJO_PANTALLA if espejo is None else espejo
    if not espejo:
        return cuadro.copy(), manos
    ancho = cuadro.shape[1]
    vistas = []
    for m in manos:
        p = m["puntos"].copy()
        p[:, 0] = ancho - p[:, 0]
        vistas.append({**m, "puntos": p})
    return cv2.flip(cuadro, 1), vistas


# ---------------------------------------------------------------- normalización
# ÚNICA normalización del proyecto: la usan entrenar.py e interprete.py.
# Si se cambia, subir VERSION_NORMALIZACION (el intérprete rechaza modelos de otra versión).
VERSION_NORMALIZACION = 1

# Segmentos de la palma (casi rígidos) para medir el tamaño de la mano.
PARES_PALMA = [(0, 5), (0, 9), (0, 17), (5, 17)]


def a_pixeles(crudos: np.ndarray, ancho: float, alto: float) -> np.ndarray:
    """Puntos crudos de MediaPipe (x, y en 0..1) → píxeles. z se escala con el ancho, como x."""
    return np.asarray(crudos, dtype=np.float64) * np.array([ancho, alto, ancho])


def tamano_palma(puntos_px: np.ndarray) -> np.ndarray:
    """(N, 21, 3) o (21, 3) en píxeles → tamaño de la palma (media de PARES_PALMA en 3D)."""
    p = np.asarray(puntos_px, dtype=np.float64)
    return np.mean([np.linalg.norm(p[..., a, :] - p[..., b, :], axis=-1) for a, b in PARES_PALMA], axis=0)


def normalizar_lote(puntos_px: np.ndarray, es_izquierda) -> np.ndarray:
    """(N, 21, 3) en píxeles → (N, 63).
    1) muñeca como origen; 2) refleja en x la mano izquierda (queda como una derecha);
    3) divide por el tamaño de la palma (media de PARES_PALMA en 3D).
    No se corrige la rotación: en LSCh la orientación de la mano distingue letras."""
    p = np.asarray(puntos_px, dtype=np.float64).reshape(-1, 21, 3).copy()
    p -= p[:, :1, :]
    izq = np.asarray(es_izquierda, dtype=bool).reshape(-1)
    p[izq, :, 0] *= -1.0
    escala = np.mean([np.linalg.norm(p[:, a] - p[:, b], axis=1) for a, b in PARES_PALMA], axis=0)
    p /= np.maximum(escala, 1e-6)[:, None, None]
    return p.reshape(len(p), -1)


def normalizar(puntos_px: np.ndarray, mano: str) -> np.ndarray:
    """Una mano: (21, 3) en píxeles + 'Right'/'Left' → vector (63,)."""
    return normalizar_lote(puntos_px[None], [mano == "Left"])[0]


# ---------------------------------------------------------------- etiquetas

def leer_etiquetas(ruta: Path = RAIZ / "etiquetas.txt") -> list[str]:
    """Una etiqueta por línea (UTF-8, acepta Ñ y BOM del Bloc de notas). Ignora vacías y '#'."""
    vistas, etiquetas = set(), []
    for linea in ruta.read_text(encoding="utf-8-sig").splitlines():
        e = unicodedata.normalize("NFC", linea.strip())
        if e and not e.startswith("#") and e not in vistas:
            vistas.add(e)
            etiquetas.append(e)
    if not etiquetas:
        raise ValueError(f"{ruta} no tiene etiquetas.")
    return etiquetas


# ---------------------------------------------------------------- dibujo

def dibujar_mano(img: np.ndarray, puntos: np.ndarray, color=(0, 220, 255),
                 numeros: bool = False) -> None:
    p = puntos[:, :2].astype(int)
    for a, b in CONEXIONES:
        cv2.line(img, tuple(p[a]), tuple(p[b]), (255, 255, 255), 4, cv2.LINE_AA)
        cv2.line(img, tuple(p[a]), tuple(p[b]), color, 2, cv2.LINE_AA)
    for i, (x, y) in enumerate(p):
        r = 6 if i in PUNTAS or i == 0 else 4
        cv2.circle(img, (x, y), r + 1, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, (x, y), r, (40, 40, 200), -1, cv2.LINE_AA)
        if numeros:
            cv2.putText(img, str(i), (x + 6, y - 6), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (255, 255, 255), 1, cv2.LINE_AA)


_FUENTES: dict[int, ImageFont.FreeTypeFont] = {}
_CANDIDATAS = [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"]


def _fuente(tam: int):
    if tam not in _FUENTES:
        for ruta in _CANDIDATAS:
            if Path(ruta).exists():
                _FUENTES[tam] = ImageFont.truetype(ruta, tam)
                break
        else:
            _FUENTES[tam] = ImageFont.load_default(tam)
    return _FUENTES[tam]


def poner_texto(img: np.ndarray, lineas: list[tuple[str, tuple[int, int], int, tuple[int, int, int]]],
                fondo: bool = True) -> np.ndarray:
    """Dibuja texto Unicode (Ñ, tildes) con Pillow.
    lineas: [(texto, (x, y), tamaño, color_BGR), ...]. Devuelve la imagen nueva."""
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil, "RGBA")
    for texto, (x, y), tam, (b, g, r) in lineas:
        f = _fuente(tam)
        if fondo:
            x0, y0, x1, y1 = d.textbbox((x, y), texto, font=f)
            d.rectangle((x0 - 6, y0 - 4, x1 + 6, y1 + 4), fill=(0, 0, 0, 150))
        d.text((x, y), texto, font=f, fill=(r, g, b))
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
