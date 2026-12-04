r"""Avatar que deletrea en LSCh: texto → mano animada con las formas de tus propias tomas.

- Letras estáticas: la pose más típica (medoide) de cada letra en datos/capturas.csv.
- Letras con movimiento (G J Ñ S X Z): la toma más típica de datos/secuencias.csv, recortada al
  movimiento (forma de la mano + trayectoria de la muñeca), reproducida a su velocidad real.
- Entre letras, transición suave. Letra doble (LL, RR, SS…): la segunda se corre un poco al lado.
Todo está en el espacio normalizado de comun (muñeca = origen, mano derecha, unidades de palma),
y se dibuja tal como lo vio la cámara = como lo ve quien mira a la persona que seña.

Uso:
  .\.venv\Scripts\python.exe avatar.py "hola mundo"     deletrea el texto
  .\.venv\Scripts\python.exe avatar.py --escuchar       deletrea lo que dice la persona oyente (Whisper)
En la ventana: escribe con el teclado y Enter para deletrear (Enter vacío = repetir),
Retroceso borra, +/- velocidad, M micrófono (con --escuchar), Esc sale.
"""

from __future__ import annotations

import csv
import threading
import time
import unicodedata
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from comun import RAIZ, _fuente, a_pixeles, normalizar, tamano_palma

RUTA_ESTATICAS = RAIZ / "datos" / "capturas.csv"
RUTA_SECUENCIAS = RAIZ / "datos" / "secuencias.csv"
RUTA_FORMAS = RAIZ / "modelos" / "avatar_formas.npz"   # lo que usa el avatar si no hay tomas (repo clonado)
CLASE_REPOSO = "NADA"
COLS = [f"{e}{i}" for i in range(21) for e in "xyz"]
VENTANA = "SenaViva - avatar"

FPS = 30
TRANSICION = 0.22      # s para pasar de una letra a la siguiente
SOSTENER = 0.45        # s que se mantiene cada letra estática
SOSTENER_DIN = 0.15    # s al final de una letra con movimiento
DUR_MAX_DIN = 1.3      # s: las tomas más lentas se reproducen más rápido
PAUSA_PALABRA = 0.5    # s entre palabras
ESPERA_REPOSO = 1.2    # s sin nada que deletrear antes de bajar la mano
CORRIDA_DOBLE = 0.55   # palmas: corrimiento lateral de la segunda letra en LL, RR…
REPOSO_OFF = np.array([0.3, 1.3])  # mano bajada (palmas; y hacia abajo)

PIEL, BORDE, MANGA, FONDO, SILUETA = (150, 182, 224), (60, 80, 120), (110, 70, 45), (38, 32, 30), (58, 52, 50)
BLANCO, GRIS, AMARILLO, GRIS_OSC = (255, 255, 255), (170, 170, 170), (0, 220, 255), (110, 110, 110)

DEDOS = [((1, 2, 3, 4), 0.26), ((5, 6, 7, 8), 0.21), ((9, 10, 11, 12), 0.22),
         ((13, 14, 15, 16), 0.20), ((17, 18, 19, 20), 0.17)]   # cadena, ancho en palmas
PALMA = (0, 1, 2, 5, 9, 13, 17)


# ---------------------------------------------------------------- formas desde los datos

def _leer_csv(ruta: Path) -> dict[str, dict]:
    """toma → {'etiqueta', 'cuadros': {n: (t_s, [(mano, puntos_px), ...])}}"""
    tomas: dict[str, dict] = {}
    if not ruta.exists():
        return tomas
    with ruta.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            info = tomas.setdefault(r["toma"], {"etiqueta": unicodedata.normalize("NFC", r["etiqueta"]),
                                                "cuadros": {}})
            crudos = np.array([float(r[c]) for c in COLS]).reshape(21, 3)
            px = a_pixeles(crudos, float(r["ancho"]), float(r["alto"]))
            _, manos = info["cuadros"].setdefault(int(r["cuadro"]), (int(r["t_ms"]) / 1000.0, []))
            manos.append((r["mano"], px))
    return tomas


def _medoide(X: np.ndarray) -> int:
    """Índice de la fila más cercana a la mediana (robusto a tomas raras)."""
    return int(np.argmin(np.linalg.norm(X - np.median(X, axis=0), axis=1)))


def _trayectoria(info: dict):
    """Una toma con movimiento → (formas (K,21,3), muñeca (K,2) en palmas centrada, duración s) o None."""
    cuadros = [info["cuadros"][k] for k in sorted(info["cuadros"])]
    lado = Counter(m for _, manos in cuadros for m, _ in manos).most_common(1)[0][0]
    ts, formas, munecas, palmas = [], [], [], []
    for t, manos in cuadros:
        px = next((p for m, p in manos if m == lado), None)
        if px is None:
            continue
        ts.append(t)
        formas.append(normalizar(px, lado).reshape(21, 3))
        w = px[0, :2].copy()
        if lado == "Left":
            w[0] = -w[0]   # reflejada como una derecha, igual que la forma
        munecas.append(w)
        palmas.append(float(tamano_palma(px)))
    if len(ts) < 8:
        return None
    ts = np.array(ts) - ts[0]
    formas = np.array(formas)
    mu = np.array(munecas) / np.median(palmas)
    # recortar a la parte con movimiento (quietud al inicio y al final fuera)
    d = (np.linalg.norm(np.diff(mu, axis=0), axis=1)
         + np.sqrt((np.diff(formas, axis=0) ** 2).sum(-1).mean(-1)))
    c = np.concatenate([[0], np.cumsum(d)])
    if c[-1] < 1e-6:
        return None
    t_ini = max(0.0, np.interp(0.04 * c[-1], c, ts) - 0.08)
    t_fin = min(ts[-1], np.interp(0.96 * c[-1], c, ts) + 0.08)
    n = max(4, int(round((t_fin - t_ini) * FPS)) + 1)
    tt = np.linspace(t_ini, t_fin, n)
    plano = np.concatenate([formas.reshape(len(ts), -1), mu], axis=1)
    rem = np.stack([np.interp(tt, ts, plano[:, j]) for j in range(plano.shape[1])], axis=1)
    # suavizado de 3 cuadros contra el temblor de MediaPipe
    pad = np.concatenate([rem[:1], rem, rem[-1:]])
    rem = (pad[:-2] + pad[1:-1] + pad[2:]) / 3
    f, m = rem[:, :63].reshape(n, 21, 3), rem[:, 63:]
    return f, m - m.mean(axis=0), float(t_fin - t_ini)


class Formas:
    """Diccionario letra → pose (estática) o secuencia de poses (con movimiento)."""

    def __init__(self, ruta_estaticas: Path = RUTA_ESTATICAS, ruta_secuencias: Path = RUTA_SECUENCIAS,
                 ruta_formas: Path = RUTA_FORMAS):
        """Con tomas (datos/*.csv) calcula las formas y actualiza modelos/avatar_formas.npz;
        sin tomas (repo recién clonado) usa ese archivo."""
        if ruta_estaticas.exists():
            self._desde_tomas(ruta_estaticas, ruta_secuencias)
            self.guardar(ruta_formas)
        elif ruta_formas.exists():
            self._cargar(ruta_formas)
        else:
            raise FileNotFoundError(f"No hay tomas en {ruta_estaticas} ni formas en {ruta_formas}.")

    def _arreglos(self) -> dict[str, np.ndarray]:
        din = sorted(self.dinamicas)
        a = {"estaticas_letras": np.array(sorted(self.estaticas)),
             "estaticas": np.array([self.estaticas[k] for k in sorted(self.estaticas)]),
             "reposo": self.reposo, "dinamicas_letras": np.array(din),
             "dinamicas_dur": np.array([self.dinamicas[k][2] for k in din])}
        for i, k in enumerate(din):
            a[f"d{i}_poses"], a[f"d{i}_offs"] = self.dinamicas[k][0], self.dinamicas[k][1]
        return a

    def guardar(self, ruta: Path) -> None:
        """Guarda solo si cambió (así git no ve el archivo modificado en cada ejecución)."""
        nuevos = {k: np.asarray(v, dtype=np.float32) if v.dtype.kind == "f" else v
                  for k, v in self._arreglos().items()}
        if ruta.exists():
            with np.load(ruta, allow_pickle=False) as viejo:
                if set(viejo.files) == set(nuevos) and all(
                        viejo[k].shape == nuevos[k].shape and np.array_equal(viejo[k], nuevos[k])
                        for k in nuevos):
                    return
        ruta.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(ruta, **nuevos)

    def _cargar(self, ruta: Path) -> None:
        with np.load(ruta, allow_pickle=False) as z:
            self.estaticas = {str(k): z["estaticas"][i].astype(np.float64)
                              for i, k in enumerate(z["estaticas_letras"])}
            self.reposo = z["reposo"].astype(np.float64)
            self.dinamicas = {str(k): (z[f"d{i}_poses"].astype(np.float64), z[f"d{i}_offs"].astype(np.float64),
                                       float(z["dinamicas_dur"][i]))
                              for i, k in enumerate(z["dinamicas_letras"])}

    def _desde_tomas(self, ruta_estaticas: Path, ruta_secuencias: Path) -> None:
        self.estaticas: dict[str, np.ndarray] = {}
        por_et = defaultdict(list)
        for info in _leer_csv(ruta_estaticas).values():
            for _, manos in info["cuadros"].values():
                mano, px = manos[0]
                por_et[info["etiqueta"]].append(normalizar(px, mano))
        for et, X in por_et.items():
            X = np.array(X)
            self.estaticas[et] = X[_medoide(X)].reshape(21, 3)
        self.reposo = self.estaticas.pop(CLASE_REPOSO, None)

        self.dinamicas: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
        por_et = defaultdict(list)
        for info in _leer_csv(ruta_secuencias).values():
            if info["etiqueta"] == CLASE_REPOSO:
                continue
            tr = _trayectoria(info)
            if tr is not None:
                por_et[info["etiqueta"]].append(tr)
        for et, trs in por_et.items():
            # la toma más típica: comparar todas remuestreadas a 24 pasos (forma + trayectoria)
            def vec(tr):
                f, m, _ = tr
                idx = np.linspace(0, len(f) - 1, 24)
                fi = np.stack([np.interp(idx, np.arange(len(f)), f.reshape(len(f), -1)[:, j])
                               for j in range(63)], axis=1)
                mi = np.stack([np.interp(idx, np.arange(len(m)), m[:, j]) for j in range(2)], axis=1)
                return np.concatenate([fi.ravel(), 2.0 * mi.ravel()])
            V = np.array([vec(tr) for tr in trs])
            dist = np.linalg.norm(V[:, None] - V[None], axis=-1).sum(1)
            self.dinamicas[et] = trs[int(np.argmin(dist))]
        if self.reposo is None:
            self.reposo = self.estaticas.get("B", next(iter(self.estaticas.values())))

    @property
    def letras(self) -> list[str]:
        return sorted(set(self.estaticas) | set(self.dinamicas), key=lambda c: c.replace("Ñ", "N~"))


# ---------------------------------------------------------------- texto → clips

def letras_de(texto: str) -> str:
    """Mayúsculas, sin tildes (pero con Ñ), espacios simples. Lo que no es letra separa palabras."""
    salida = []
    for ch in unicodedata.normalize("NFC", texto.upper()):
        if ch == "Ñ":
            salida.append(ch)
        elif ch.isalpha():
            base = unicodedata.normalize("NFD", ch)[0]
            if "A" <= base <= "Z":
                salida.append(base)
        elif salida and salida[-1] != " ":
            salida.append(" ")
    return "".join(salida).strip()


@dataclass
class Clip:
    letra: str
    i: int                       # posición en el texto mostrado
    poses: np.ndarray | None     # (K, 21, 3); None = pausa
    offs: np.ndarray | None      # (K, 2) posición de la muñeca en palmas
    dur: float                   # s de movimiento (0 si estática)
    sostener: float


def clips_de(texto: str, formas: Formas, base: int = 0) -> list[Clip]:
    clips, previa = [], None
    for i, letra in enumerate(texto):
        if letra == " ":
            clips.append(Clip(" ", base + i, None, None, 0.0, PAUSA_PALABRA))
            previa = None
            continue
        if letra in formas.dinamicas:
            f, m, dur = formas.dinamicas[letra]
            poses, offs, d, s = f, m.copy(), min(dur, DUR_MAX_DIN), SOSTENER_DIN
        elif letra in formas.estaticas:
            poses, offs, d, s = formas.estaticas[letra][None], np.zeros((1, 2)), 0.0, SOSTENER
        else:   # sin datos para esa letra: se muestra escrita, sin mano
            clips.append(Clip(letra, base + i, None, None, 0.0, SOSTENER))
            previa = None
            continue
        if letra == previa:
            offs = offs + np.array([CORRIDA_DOBLE, 0.0])
        clips.append(Clip(letra, base + i, poses, offs, d, s))
        previa = letra
    return clips


def _suave(a: float) -> float:
    a = min(1.0, max(0.0, a))
    return a * a * (3 - 2 * a)


# ---------------------------------------------------------------- reproductor

class Avatar:
    """Cola de letras → pose de la mano en cada instante. deletrear() se puede llamar desde otro hilo."""

    def __init__(self, formas: Formas | None = None, velocidad: float = 1.0):
        self.formas = formas or Formas()
        self.velocidad = velocidad
        self.texto = ""
        self.pos = -1
        self.pose = self.formas.reposo.copy()
        self.off = REPOSO_OFF.copy()
        self._cola: deque[Clip] = deque()
        self._clip: Clip | None = None
        self._t0 = 0.0
        self._desde = (self.pose, self.off)
        self._t_libre = -1e9
        self._lock = threading.Lock()

    @property
    def ocupado(self) -> bool:
        return self._clip is not None or bool(self._cola)

    def deletrear(self, texto: str) -> None:
        t = letras_de(texto)
        if not t:
            return
        with self._lock:
            if not self.ocupado or len(self.texto) > 400:
                self.texto, base = t, 0
                self._cola.clear()
            else:
                self.texto += " " + t
                base = len(self.texto) - len(t)
                self._cola.append(Clip(" ", base - 1, None, None, 0.0, PAUSA_PALABRA))
            self._cola.extend(clips_de(t, self.formas, base))

    def callar(self) -> None:
        with self._lock:
            self._cola.clear()
            self._clip = None

    def actualizar(self, ahora: float) -> tuple[np.ndarray, np.ndarray, float]:
        """Devuelve (pose (21,3), muñeca (2,), reposo 0..1) para el instante `ahora` (time.monotonic)."""
        with self._lock:
            while True:
                if self._clip is None:
                    if not self._cola:
                        break
                    self._clip = self._cola.popleft()
                    # si venía de reposo o de una pausa larga, empezar ahora; si no, encadenar sin saltos
                    self._t0 = ahora if ahora - self._t_libre > 0.05 else self._t_libre
                    self._desde = (self.pose.copy(), self.off.copy())
                    self.pos = self._clip.i
                c = self._clip
                tt = (ahora - self._t0) * self.velocidad
                tr = TRANSICION if c.poses is not None else 0.0
                total = tr + c.dur + c.sostener
                if tt >= total:
                    if c.poses is not None:
                        self.pose, self.off = c.poses[-1].copy(), c.offs[-1].copy()
                    self._t_libre = self._t0 + total / self.velocidad
                    self._clip = None
                    continue
                if c.poses is not None:
                    if tt < tr:
                        a = _suave(tt / tr)
                        self.pose = (1 - a) * self._desde[0] + a * c.poses[0]
                        self.off = (1 - a) * self._desde[1] + a * c.offs[0]
                    else:
                        k = min(1.0, (tt - tr) / c.dur) * (len(c.poses) - 1) if c.dur > 0 else len(c.poses) - 1
                        k0 = int(k)
                        k1, a = min(k0 + 1, len(c.poses) - 1), k - k0
                        self.pose = (1 - a) * c.poses[k0] + a * c.poses[k1]
                        self.off = (1 - a) * c.offs[k0] + a * c.offs[k1]
                break
            if self.ocupado:
                return self.pose, self.off, 0.0
            if self.pos >= 0 and ahora - self._t_libre > ESPERA_REPOSO:
                self.pos = len(self.texto)    # terminó: todo el texto queda como "ya deletreado"
            a = _suave((ahora - self._t_libre - ESPERA_REPOSO) / 0.6)
            if a >= 1.0:
                self.pose, self.off, self._t_libre = self.formas.reposo.copy(), REPOSO_OFF.copy(), -1e9
                return self.pose, self.off, 1.0
            return ((1 - a) * self.pose + a * self.formas.reposo,
                    (1 - a) * self.off + a * REPOSO_OFF, a)

    @property
    def letra_actual(self) -> str:
        c = self._clip
        return c.letra if c is not None and c.letra != " " else ""


# ---------------------------------------------------------------- dibujo

def _tono(color, factor):
    return tuple(int(min(255, max(0, v * factor))) for v in color)


def dibujar_mano_avatar(img: np.ndarray, pose: np.ndarray, muneca_px: np.ndarray, palma_px: float,
                        ss: int = 2) -> None:
    """Mano estilizada (dedos como cápsulas, ordenados por profundidad) + antebrazo, con antialias por
    supermuestreo. pose: (21,3) normalizada; muneca_px: (x, y) donde va la muñeca en img."""
    alto, ancho = img.shape[:2]
    lienzo = cv2.resize(img, (ancho * ss, alto * ss), interpolation=cv2.INTER_NEAREST)
    esc = palma_px * ss
    p = (pose[:, :2] * esc + np.asarray(muneca_px) * ss)
    z = pose[:, 2]
    pi = lambda i: tuple(np.round(p[i]).astype(int))

    # antebrazo y manga, hacia "atrás" del eje nudillo medio → muñeca
    # el brazo viene siempre desde abajo: la prolongación de la mano se inclina hacia abajo
    eje = p[0] - p[9]
    eje /= max(np.linalg.norm(eje), 1e-6)
    eje = eje + np.array([0.0, 1.3])
    eje /= max(np.linalg.norm(eje), 1e-6)
    normal = np.array([-eje[1], eje[0]])
    def tramo(d0, d1, a0, a1):
        return np.array([p[0] + eje * d0 * esc + normal * a0 * esc, p[0] + eje * d1 * esc + normal * a1 * esc,
                         p[0] + eje * d1 * esc - normal * a1 * esc, p[0] + eje * d0 * esc - normal * a0 * esc]
                        ).round().astype(np.int32)
    for poli, color in ((tramo(-0.1, 0.9, 0.34, 0.4), PIEL), (tramo(0.75, 4.0, 0.45, 0.6), MANGA)):
        cv2.fillConvexPoly(lienzo, poli, color, cv2.LINE_AA)
        cv2.polylines(lienzo, [poli], True, BORDE if color == PIEL else _tono(MANGA, 0.6), 2 * ss, cv2.LINE_AA)

    # elementos ordenados de atrás (z mayor) hacia adelante
    elementos = [("palma", PALMA, None, float(z[list(PALMA)].mean()))]
    for cadena, ancho_d in DEDOS:
        elementos.append(("dedo", cadena, ancho_d, float(z[list(cadena[1:])].mean())))
    elementos.sort(key=lambda e: -e[3])
    for tipo, idx, ancho_d, prof in elementos:
        luz = 1.0 + float(np.clip(-prof * 0.8, -0.18, 0.15))   # más cerca de la cámara = más claro
        color = _tono(PIEL, luz)
        if tipo == "palma":
            casco = cv2.convexHull(p[list(idx)].round().astype(np.int32))
            cv2.fillConvexPoly(lienzo, casco, color, cv2.LINE_AA)
            cv2.polylines(lienzo, [casco], True, BORDE, 2 * ss, cv2.LINE_AA)
            continue
        anchos = [max(2, int(ancho_d * esc * 0.88 ** j)) for j in range(len(idx) - 1)]
        for relleno in (False, True):
            for j, (a, b) in enumerate(zip(idx[:-1], idx[1:])):
                w = anchos[j] + (0 if relleno else 3 * ss)
                cv2.line(lienzo, pi(a), pi(b), color if relleno else BORDE, w, cv2.LINE_AA)
    img[:] = cv2.resize(lienzo, (ancho, alto), interpolation=cv2.INTER_AREA)


def _texto_resaltado(pil_draw, texto, pos, xy, tam, ancho_max):
    """Texto con lo ya deletreado en blanco, la letra actual en amarillo y lo que falta en gris."""
    f = _fuente(tam)
    # ventana de texto alrededor de la letra actual
    ini = 0
    while f.getlength(texto[ini:]) > ancho_max and ini < pos - 6:
        ini += 1
    fin = len(texto)
    while f.getlength(texto[ini:fin]) > ancho_max and fin > pos + 1:
        fin -= 1
    x, y = xy
    if ini > 0:
        pil_draw.text((x, y), "…", font=f, fill=GRIS_OSC[::-1])
        x += f.getlength("…")
    for j in range(ini, fin):
        ch = texto[j]
        color = AMARILLO if j == pos else (BLANCO if j < pos else GRIS_OSC)
        pil_draw.text((x, y), ch, font=f, fill=color[::-1])
        if j == pos and ch != " ":
            w = f.getlength(ch)
            pil_draw.rectangle((x, y + tam * 1.25, x + w, y + tam * 1.25 + 4), fill=AMARILLO[::-1])
        x += f.getlength(ch)


def dibujar(avatar: Avatar, ahora: float, ancho: int = 560, alto: int = 720,
            subtitulo: str = "", estado: str = "") -> np.ndarray:
    """Imagen completa de la ventana del avatar."""
    pose, off, reposo = avatar.actualizar(ahora)
    img = np.full((alto, ancho, 3), FONDO, np.uint8)
    alto_esc = alto - 140
    # silueta de la persona intérprete (detrás de la mano)
    cx = int(ancho * 0.56)
    cv2.ellipse(img, (cx, int(alto_esc * 0.2)), (70, 88), 0, 0, 360, SILUETA, -1, cv2.LINE_AA)
    cv2.ellipse(img, (cx, alto_esc + 40), (int(ancho * 0.42), int(alto_esc * 0.5)), 0, 180, 360,
                SILUETA, -1, cv2.LINE_AA)
    palma_px = alto_esc * 0.16
    base = np.array([ancho * 0.40, alto_esc * 0.72])
    escena = img[:alto_esc]
    dibujar_mano_avatar(escena, pose, base + off * palma_px, palma_px)

    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil, "RGBA")
    letra = avatar.letra_actual
    if letra:
        d.text((18, 6), letra, font=_fuente(96), fill=AMARILLO[::-1])
    if estado:
        d.text((ancho - 18 - _fuente(18).getlength(estado), 12), estado, font=_fuente(18), fill=GRIS[::-1])
    d.rectangle((0, alto_esc, ancho, alto), fill=(20, 20, 20))
    if avatar.texto:
        _texto_resaltado(d, avatar.texto, avatar.pos, (18, alto_esc + 18), 40, ancho - 36)
    if subtitulo:
        f = _fuente(20)
        s = subtitulo
        while f.getlength(s) > ancho - 36 and len(s) > 4:
            s = "…" + s[2:]
        d.text((18, alto_esc + 86), s, font=f, fill=GRIS[::-1])
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------- programa

def main():
    import argparse

    ap = argparse.ArgumentParser(description="Avatar que deletrea en LSCh.")
    ap.add_argument("texto", nargs="?", default="", help="texto a deletrear al abrir")
    ap.add_argument("--velocidad", type=float, default=1.0, help="1 = normal, 0.6 = lento")
    ap.add_argument("--escuchar", action="store_true", help="deletrear lo que dice la persona oyente")
    ap.add_argument("--microfono", default=None)
    ap.add_argument("--whisper", default="large-v3-turbo")
    ap.add_argument("--video", default=None, help="guardar la animación del texto en un .mp4 y salir")
    args = ap.parse_args()

    t = time.monotonic()
    formas = Formas()
    print(f"Formas: {len(formas.estaticas)} estáticas + {len(formas.dinamicas)} con movimiento "
          f"({time.monotonic() - t:.1f} s). Letras: {' '.join(formas.letras)}")
    faltan = [c for c in "ABCDEFGHIJKLMNÑOPQRSTUVWXYZ" if c not in formas.letras]
    if faltan:
        print(f"Sin datos (se muestran solo escritas): {' '.join(faltan)}")
    av = Avatar(formas, args.velocidad)

    if args.video:
        av.deletrear(args.texto or "hola")
        out = cv2.VideoWriter(args.video, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (560, 720))
        t = 0.0
        while av.ocupado or t < 0.5:
            out.write(dibujar(av, 1000.0 + t))
            t += 1 / FPS
        for _ in range(int(FPS * 2.2)):
            out.write(dibujar(av, 1000.0 + t))
            t += 1 / FPS
        out.release()
        print(f"Video: {args.video} ({t:.1f} s)")
        return

    oyente, ultimo = None, [""]
    if args.escuchar:
        from escuchar import Oyente

        def oido(texto):
            ultimo[0] = texto
            print(f"» {texto}")
            av.deletrear(texto)
        oyente = Oyente(oido, args.whisper, args.microfono)
    if args.texto:
        av.deletrear(args.texto)
        ultimo[0] = args.texto

    escrito = ""
    try:
        while True:
            estado = f"velocidad {av.velocidad:.1f}"
            if oyente:
                estado = ("mic apagado (M)" if not oyente.activo else
                          "transcribiendo…" if oyente.procesando else "escuchando…") + " · " + estado
            sub = (f"> {escrito}▏" if escrito else
                   "Escribe y Enter · +/- velocidad · Esc salir" + (" · M micrófono" if oyente else ""))
            cv2.imshow(VENTANA, dibujar(av, time.monotonic(), subtitulo=sub, estado=estado))
            k = cv2.waitKeyEx(15)
            if k == 27:
                break
            if k == 13:
                if escrito.strip():
                    ultimo[0] = escrito
                    av.deletrear(escrito)
                    escrito = ""
                elif ultimo[0]:
                    av.callar()
                    av.deletrear(ultimo[0])
            elif k == 8:
                escrito = escrito[:-1]
            elif k in (ord("+"),):
                av.velocidad = min(2.5, av.velocidad + 0.1)
            elif k in (ord("-"),):
                av.velocidad = max(0.3, av.velocidad - 0.1)
            elif oyente and not escrito and k in (ord("m"), ord("M")):
                oyente.activo = not oyente.activo
            elif 0 < k < 0x250 and (chr(k).isalpha() or k == 32):
                escrito += chr(k)
            if cv2.getWindowProperty(VENTANA, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        if oyente:
            oyente.cerrar()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
