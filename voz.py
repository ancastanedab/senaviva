r"""Voz con Piper (TTS local, sin internet una vez descargada la voz).

La voz se descarga la primera vez a modelos\voces\. Voces en español disponibles en Piper
(no hay chilena): es_MX-claude-high, es_MX-ald-medium, es_AR-daniela-high, es_ES-davefx-medium,
es_ES-sharvard-medium, es_ES-carlfm-x_low, ...

Prueba:  .\.venv\Scripts\python.exe voz.py "hola, soy SeñaViva" [--voz es_AR-daniela-high] [--velocidad 1.1]
Salidas: .\.venv\Scripts\python.exe voz.py --listar      (luego --salida <índice o nombre>)
"""

from __future__ import annotations

import queue
import threading
import urllib.request
from pathlib import Path

import numpy as np
import sounddevice as sd
from piper import PiperVoice, SynthesisConfig

from comun import RAIZ

DIR_VOCES = RAIZ / "modelos" / "voces"
VOZ_POR_DEFECTO = "es_MX-claude-high"
URL_VOZ = ("https://huggingface.co/rhasspy/piper-voices/resolve/main/"
           "{familia}/{codigo}/{nombre}/{calidad}/{codigo}-{nombre}-{calidad}{ext}?download=true")

# Cómo se dice cada letra suelta (si se le pasa "b" sola a la voz, a veces suena raro).
NOMBRE_LETRA = {
    "A": "a", "B": "be", "C": "ce", "D": "de", "E": "e", "F": "efe", "G": "ge", "H": "hache",
    "I": "i", "J": "jota", "K": "ka", "L": "ele", "M": "eme", "N": "ene", "Ñ": "eñe", "O": "o",
    "P": "pe", "Q": "cu", "R": "erre", "S": "ese", "T": "te", "U": "u", "V": "ve",
    "W": "doble ve", "X": "equis", "Y": "ye", "Z": "zeta",
}


def asegurar_voz(voz: str = VOZ_POR_DEFECTO) -> Path:
    """Descarga <voz>.onnx y <voz>.onnx.json la primera vez. Devuelve la ruta del .onnx."""
    try:
        codigo, nombre, calidad = voz.split("-")
    except ValueError:
        raise SystemExit(f"Nombre de voz inválido: {voz} (formato: es_MX-claude-high)")
    DIR_VOCES.mkdir(parents=True, exist_ok=True)
    onnx = DIR_VOCES / f"{voz}.onnx"
    for ext, destino in ((".onnx", onnx), (".onnx.json", DIR_VOCES / f"{voz}.onnx.json")):
        if destino.exists() and destino.stat().st_size > 0:
            continue
        url = URL_VOZ.format(familia=codigo.split("_")[0], codigo=codigo, nombre=nombre,
                             calidad=calidad, ext=ext)
        print(f"Descargando voz {destino.name} ...")
        temporal = destino.with_name(destino.name + ".part")
        urllib.request.urlretrieve(url, temporal)
        temporal.replace(destino)
    return onnx


def listar_salidas() -> None:
    por_defecto = sd.query_devices(kind="output")["name"]
    for i, d in enumerate(sd.query_devices()):
        if d["max_output_channels"] > 0:
            marca = "  <- por defecto" if d["name"] == por_defecto else ""
            print(f"  {i:3d}  {d['name']}  ({sd.query_hostapis(d['hostapi'])['name']}){marca}")


class Voz:
    """Habla en un hilo aparte para no congelar el video. decir() vuelve al instante."""

    def __init__(self, voz: str = VOZ_POR_DEFECTO, velocidad: float = 1.0, salida=None):
        if salida is not None:  # índice o parte del nombre del dispositivo (ver listar_salidas)
            sd.default.device = (sd.default.device[0], int(salida) if str(salida).isdigit() else salida)
        self._voz = PiperVoice.load(asegurar_voz(voz))
        self._config = SynthesisConfig(length_scale=1.0 / max(velocidad, 0.1))
        self._cola: queue.Queue[str | None] = queue.Queue()
        self.hablando = False
        self._hilo = threading.Thread(target=self._trabajar, daemon=True)
        self._hilo.start()

    def decir(self, texto: str, interrumpir: bool = False) -> None:
        texto = texto.strip()
        if not texto:
            return
        if interrumpir:
            self.callar()
        self._cola.put(texto)

    def decir_letra(self, letra: str) -> None:
        self.decir(NOMBRE_LETRA.get(letra.upper(), letra.lower()))

    def callar(self) -> None:
        try:
            while True:
                self._cola.get_nowait()
                self._cola.task_done()
        except queue.Empty:
            pass
        sd.stop()

    def esperar(self) -> None:
        """Bloquea hasta que se haya dicho todo lo pendiente."""
        self._cola.join()

    def sintetizar(self, texto: str) -> tuple[np.ndarray, int]:
        trozos = list(self._voz.synthesize(texto.lower(), syn_config=self._config))
        if not trozos:
            return np.zeros(0, dtype=np.int16), self._voz.config.sample_rate
        return np.concatenate([t.audio_int16_array for t in trozos]), trozos[0].sample_rate

    def _trabajar(self) -> None:
        try:
            self.sintetizar("hola")  # calienta el motor: la primera síntesis tarda ~1 s
        except Exception as e:
            print(f"[voz] error al iniciar: {e}")
        while True:
            texto = self._cola.get()
            if texto is None:
                self._cola.task_done()
                return
            try:
                audio, sr = self.sintetizar(texto)
                if audio.size:
                    self.hablando = True
                    sd.play(audio, sr)
                    sd.wait()
            except Exception as e:  # sin audio no debe caerse el intérprete
                print(f"[voz] error: {e}")
            finally:
                self.hablando = False
                self._cola.task_done()

    def cerrar(self) -> None:
        self.callar()
        self._cola.put(None)
        self._hilo.join(timeout=2)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Prueba de voz con Piper.")
    ap.add_argument("texto", nargs="?", default="Hola, soy SeñaViva. Lengua de señas chilena.")
    ap.add_argument("--voz", default=VOZ_POR_DEFECTO)
    ap.add_argument("--velocidad", type=float, default=1.0)
    ap.add_argument("--salida", help="dispositivo de audio (índice o parte del nombre)")
    ap.add_argument("--listar", action="store_true", help="listar dispositivos de salida")
    args = ap.parse_args()
    if args.listar:
        listar_salidas()
        raise SystemExit
    v = Voz(args.voz, args.velocidad, args.salida)
    v.decir(args.texto)
    v.esperar()
    v.cerrar()
