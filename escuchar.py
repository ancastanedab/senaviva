r"""Sentido oyente → texto: escucha el micrófono y transcribe con Whisper (faster-whisper, GPU).

Uso:
  .\.venv\Scripts\python.exe escuchar.py                 ventana con subtítulos grandes
  .\.venv\Scripts\python.exe escuchar.py --archivo x.wav transcribir un archivo
  .\.venv\Scripts\python.exe escuchar.py --listar        listar micrófonos (luego --microfono N)

El modelo se descarga la primera vez a modelos\whisper\ (large-v3-turbo ≈ 1,6 GB).
Teclas en la ventana: M = micrófono sí/no, Supr = limpiar, Q / Esc = salir.

Cómo corta las frases: mide el volumen; cuando hay voz y luego ~0,7 s de silencio, manda ese
trozo a Whisper. El umbral se adapta al ruido de fondo.
"""

from __future__ import annotations

import queue
import re
import threading
import time
from collections import deque
from typing import Callable

import numpy as np
import sounddevice as sd

from comun import RAIZ

DIR_WHISPER = RAIZ / "modelos" / "whisper"
MODELO_POR_DEFECTO = "large-v3-turbo"
# Parte del nombre del micrófono a usar si no se indica --microfono. En este equipo el predeterminado de
# Windows es el de un control inalámbrico (no capta nada), por eso se elige el de la webcam.
# None = usar el predeterminado de Windows.
MICROFONO_POR_DEFECTO = "WEBCAM"
SR = 16000
BLOQUE_S = 0.03

# Frases que Whisper "alucina" con silencio o ruido (sobre todo en español).
ALUCINACIONES = [
    r"subt[ií]tulos? (realizados|hechos|por)", r"amara\.org", r"gracias por ver", r"suscr[ií]b",
    r"^\W*(m+|eh+|ah+)\W*$", r"www\.", r"\.com\b",
]


def registrar_dlls_cuda12() -> None:
    """ctranslate2 (motor de faster-whisper) necesita cuBLAS/cuDNN de CUDA 12; PyTorch trae los de
    CUDA 13. Los de 12 vienen de los paquetes pip nvidia-cublas-cu12 / nvidia-cudnn-cu12."""
    import os
    import sys
    from pathlib import Path

    base = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    for sub in ("cublas", "cudnn", "cuda_nvrtc"):
        d = base / sub / "bin"
        if d.is_dir():
            os.add_dll_directory(str(d))
            if str(d) not in os.environ.get("PATH", ""):
                os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")


def resolver_microfono(microfono=None) -> int | None:
    """Número de dispositivo, o parte del nombre (se usa la versión MME, que acepta 16 kHz).
    Sin argumento usa MICROFONO_POR_DEFECTO; si no se encuentra, el predeterminado de Windows."""
    if microfono is None:
        microfono = MICROFONO_POR_DEFECTO
    if microfono is None:
        return None
    if str(microfono).isdigit():
        return int(microfono)
    for i, d in enumerate(sd.query_devices()):
        if (d["max_input_channels"] > 0 and str(microfono).lower() in d["name"].lower()
                and sd.query_hostapis(d["hostapi"])["name"] == "MME"):
            return i
    print(f"[oyente] no encontré un micrófono que contenga '{microfono}'; uso el predeterminado de Windows")
    return None


def es_alucinacion(texto: str) -> bool:
    t = texto.strip().lower()
    return not t or any(re.search(p, t) for p in ALUCINACIONES)


class Transcriptor:
    def __init__(self, modelo: str = MODELO_POR_DEFECTO, dispositivo: str = "auto"):
        registrar_dlls_cuda12()
        from faster_whisper import WhisperModel

        if dispositivo == "auto":
            import ctranslate2
            dispositivo = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        tipo = "float16" if dispositivo == "cuda" else "int8"
        DIR_WHISPER.mkdir(parents=True, exist_ok=True)
        print(f"Cargando Whisper {modelo} en {dispositivo} ({tipo})...")
        self.modelo = WhisperModel(modelo, device=dispositivo, compute_type=tipo,
                                   download_root=str(DIR_WHISPER))
        self.dispositivo = dispositivo

    def transcribir(self, audio: np.ndarray) -> str:
        """audio: float32 mono a 16 kHz."""
        segmentos, _ = self.modelo.transcribe(
            audio.astype(np.float32), language="es", beam_size=5, vad_filter=True,
            condition_on_previous_text=False, no_speech_threshold=0.6,
            hotwords="SeñaViva, lengua de señas chilena, LSCh")
        partes = [s.text.strip() for s in segmentos
                  if s.no_speech_prob < 0.6 and not es_alucinacion(s.text)]
        return " ".join(partes).strip()


class Segmentador:
    """Corta el audio continuo en frases según el volumen (independiente del micrófono,
    para poder probarlo alimentándolo con bloques)."""

    def __init__(self, silencio_fin=0.7, min_voz=0.3, max_frase=15.0, margen=0.25):
        self.silencio_fin, self.min_voz, self.max_frase = silencio_fin, min_voz, max_frase
        self.previo = deque(maxlen=int(margen / BLOQUE_S))  # audio justo antes de la voz
        self.ruido = 0.003       # nivel de ruido de fondo (RMS), se adapta
        self.frase: list[np.ndarray] = []
        self.t_voz = 0.0
        self.t_silencio = 0.0
        self.nivel = 0.0

    def alimentar(self, bloque: np.ndarray) -> np.ndarray | None:
        """Devuelve una frase completa cuando termina, si no None."""
        rms = float(np.sqrt(np.mean(bloque ** 2)) + 1e-9)
        self.nivel = rms
        umbral = max(0.01, self.ruido * 3.0)
        hay_voz = rms > umbral
        dur = len(bloque) / SR
        if not self.frase:
            if hay_voz:
                self.frase = list(self.previo) + [bloque]
                self.t_voz, self.t_silencio = dur, 0.0
            else:
                self.ruido = 0.95 * self.ruido + 0.05 * rms  # solo aprende en silencio
                self.previo.append(bloque)
            return None
        self.frase.append(bloque)
        if hay_voz:
            self.t_voz += dur
            self.t_silencio = 0.0
        else:
            self.t_silencio += dur
        total = sum(len(b) for b in self.frase) / SR
        if self.t_silencio >= self.silencio_fin or total >= self.max_frase:
            audio = np.concatenate(self.frase)
            voz_suficiente = self.t_voz >= self.min_voz
            self.frase, self.previo = [], deque(maxlen=self.previo.maxlen)
            return audio if voz_suficiente else None
        return None

    def descartar(self):
        self.frase = []


class Oyente:
    """Micrófono → Segmentador → Whisper en hilos aparte. al_transcribir(texto) se llama por frase.
    silenciar(): si devuelve True se ignora el audio (p. ej. mientras habla nuestra propia voz)."""

    def __init__(self, al_transcribir: Callable[[str], None], modelo=MODELO_POR_DEFECTO,
                 microfono=None, silenciar: Callable[[], bool] | None = None):
        self.transcriptor = Transcriptor(modelo)
        self.al_transcribir = al_transcribir
        self.silenciar = silenciar or (lambda: False)
        self.segmentador = Segmentador()
        self.activo = True
        self.procesando = False
        self._frases: queue.Queue[np.ndarray | None] = queue.Queue()
        self._t_silenciado = 0.0
        dispositivo = resolver_microfono(microfono)
        self.nombre_microfono = sd.query_devices(dispositivo, kind="input")["name"]
        print(f"[oyente] micrófono: {self.nombre_microfono}")
        self._stream = sd.InputStream(samplerate=SR, channels=1, dtype="float32",
                                      blocksize=int(SR * BLOQUE_S), device=dispositivo,
                                      callback=self._callback)
        self._hilo = threading.Thread(target=self._trabajar, daemon=True)
        self._hilo.start()
        self._stream.start()

    @property
    def nivel(self) -> float:
        return self.segmentador.nivel

    def _callback(self, datos, frames, tiempo, estado):
        ahora = time.monotonic()
        if self.silenciar():
            self._t_silenciado = ahora
        # durante nuestra voz y 0,4 s después, o con el micrófono apagado: no escuchar
        if not self.activo or ahora - self._t_silenciado < 0.4:
            self.segmentador.descartar()
            return
        frase = self.segmentador.alimentar(datos[:, 0].copy())
        if frase is not None:
            self._frases.put(frase)

    def _trabajar(self):
        while True:
            audio = self._frases.get()
            if audio is None:
                return
            self.procesando = True
            try:
                texto = self.transcriptor.transcribir(audio)
                if texto:
                    self.al_transcribir(texto)
            except Exception as e:
                print(f"[whisper] error: {e}")
            finally:
                self.procesando = False

    def cerrar(self):
        self._stream.stop()
        self._stream.close()
        self._frases.put(None)
        self._hilo.join(timeout=5)


def leer_wav_16k(ruta) -> np.ndarray:
    import wave
    from scipy.signal import resample_poly

    with wave.open(str(ruta), "rb") as w:
        sr, canales, ancho = w.getframerate(), w.getnchannels(), w.getsampwidth()
        datos = np.frombuffer(w.readframes(w.getnframes()), dtype={2: np.int16, 4: np.int32}[ancho])
    audio = datos.reshape(-1, canales).mean(axis=1).astype(np.float32) / np.iinfo(datos.dtype).max
    if sr != SR:
        g = np.gcd(sr, SR)
        audio = resample_poly(audio, SR // g, sr // g).astype(np.float32)
    return audio


def ventana_subtitulos(args):
    import cv2
    from comun import poner_texto

    lineas: deque[str] = deque(maxlen=6)
    oyente = Oyente(lambda t: (lineas.append(t), print(f"» {t}")), args.modelo, args.microfono)
    ventana = "SenaViva - escuchar"
    try:
        while True:
            img = np.full((540, 1100, 3), 20, np.uint8)
            nivel = min(1.0, oyente.nivel / 0.1)
            cv2.rectangle(img, (20, 500), (20 + int(300 * nivel), 516), (120, 255, 120), -1)
            estado = ("micrófono apagado (M)" if not oyente.activo else
                      "transcribiendo…" if oyente.procesando else "escuchando…")
            txt = [(f"SeñaViva — lo que se dice · {estado}", (20, 14), 26, (190, 190, 190))]
            for i, l in enumerate(lineas):
                reciente = i == len(lineas) - 1
                txt.append((l[-60:], (20, 70 + i * 66), 44 if reciente else 34,
                            (255, 255, 255) if reciente else (150, 150, 150)))
            txt.append(("M: micrófono · Supr: limpiar · Q/Esc: salir", (360, 494), 20, (190, 190, 190)))
            cv2.imshow(ventana, poner_texto(img, txt, fondo=False))
            k = cv2.waitKeyEx(30)
            if k in (27, ord("q"), ord("Q")):
                break
            if k in (ord("m"), ord("M")):
                oyente.activo = not oyente.activo
            if k == 3014656:
                lineas.clear()
            if cv2.getWindowProperty(ventana, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        oyente.cerrar()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Oyente → texto con Whisper.")
    ap.add_argument("--modelo", default=MODELO_POR_DEFECTO,
                    help="tiny, base, small, medium, large-v3, large-v3-turbo")
    ap.add_argument("--microfono", default=None, help="número o parte del nombre (ver --listar)")
    ap.add_argument("--archivo", help="transcribir un .wav en vez del micrófono")
    ap.add_argument("--listar", action="store_true")
    args = ap.parse_args()

    if args.listar:
        por_defecto = sd.query_devices(kind="input")["name"]
        for i, d in enumerate(sd.query_devices()):
            if d["max_input_channels"] > 0:
                print(f"  {i:3d}  {d['name']}  ({sd.query_hostapis(d['hostapi'])['name']})"
                      + ("  <- por defecto" if d["name"] == por_defecto else ""))
    elif args.archivo:
        tr = Transcriptor(args.modelo)
        t = time.perf_counter()
        print(tr.transcribir(leer_wav_16k(args.archivo)))
        print(f"[{time.perf_counter() - t:.2f} s]")
    else:
        ventana_subtitulos(args)
