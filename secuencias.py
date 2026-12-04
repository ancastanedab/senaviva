"""Fase 2: rasgos y modelo de secuencias (letras con movimiento y palabras).

Una "ventana" son los últimos VENTANA_S segundos de detecciones. Se remuestrea a PASOS pasos
(el cuadro más cercano a cada instante; si no hay mano cerca, el paso queda "ausente").

Rasgos por paso (RASGOS_POR_PASO = 132):
  mano dominante:  forma normalizada (63, igual que la Fase 1) · posición de la muñeca (2) · presente (1)
  otra mano:       forma normalizada (63) · posición de su muñeca respecto de la dominante (2) · presente (1)
Las posiciones se expresan en "palmas" (tamaño de la mano dominante en la ventana) y relativas a la
posición media de la muñeca dominante: así la trayectoria (J, Z…) no depende de dónde esté la mano
en la imagen ni de la distancia a la cámara. Si la dominante es la izquierda, todo se refleja en x.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import torch
from torch import nn

from comun import normalizar_lote, tamano_palma

VERSION_RASGOS = 1
VENTANA_S = 2.0          # igual a la duración de las tomas de capturar.py
PASOS = 32
MAX_HUECO_S = 0.12       # si el cuadro más cercano está más lejos, el paso queda ausente
RASGOS_POR_PASO = 132
CLASE_REPOSO = "NADA"
LETRAS_MULTIPLES = {"CH", "LL", "RR"}


def es_palabra(etiqueta: str) -> bool:
    return len(etiqueta) > 1 and etiqueta not in LETRAS_MULTIPLES and etiqueta != CLASE_REPOSO


def elegir_manos(manos: list[dict], dominante: str = "Right"):
    """De las manos de un cuadro devuelve (dominante, otra|None). Con una sola mano, esa es la dominante."""
    if not manos:
        return None, None
    principal = next((m for m in manos if m["mano"] == dominante), manos[0])
    otra = next((m for m in manos if m is not principal), None)
    return principal, otra


def rasgos_ventana(cuadros: list[tuple[float, list[dict]]], t_ini: float, t_fin: float,
                   dominante: str = "Right") -> np.ndarray:
    """cuadros: [(t_segundos, [mano, ...]), ...] ordenados por tiempo; cada mano con 'mano' y
    'puntos' (21, 3) en píxeles. Devuelve (PASOS, RASGOS_POR_PASO) float32."""
    x = np.zeros((PASOS, RASGOS_POR_PASO), dtype=np.float32)
    if not cuadros:
        return x
    tiempos = np.array([c[0] for c in cuadros])
    objetivos = t_ini + (np.arange(PASOS) + 0.5) * (t_fin - t_ini) / PASOS
    idx = np.abs(tiempos[None, :] - objetivos[:, None]).argmin(axis=1)
    validos = np.abs(tiempos[idx] - objetivos) <= MAX_HUECO_S

    dom_pts, dom_izq, otr_pts, otr_izq, pasos_dom, pasos_otr = [], [], [], [], [], []
    for k in range(PASOS):
        if not validos[k]:
            continue
        d, o = elegir_manos(cuadros[idx[k]][1], dominante)
        if d is None:
            continue
        pasos_dom.append(k)
        dom_pts.append(d["puntos"])
        dom_izq.append(d["mano"] == "Left")
        if o is not None:
            pasos_otr.append(k)
            otr_pts.append(o["puntos"])
            otr_izq.append(o["mano"] == "Left")
    if not pasos_dom:
        return x

    dom_pts = np.asarray(dom_pts, dtype=np.float64)
    # reflejo global: si la mano dominante de la ventana es la izquierda, se refleja todo en x
    reflejar = np.mean(dom_izq) > 0.5
    signo = -1.0 if reflejar else 1.0
    escala = max(float(np.median(tamano_palma(dom_pts))), 1e-6)
    munecas = dom_pts[:, 0, :2]
    centro = munecas.mean(axis=0)

    x[pasos_dom, 0:63] = normalizar_lote(dom_pts, dom_izq)
    pos = (munecas - centro) / escala
    pos[:, 0] *= signo
    x[pasos_dom, 63:65] = pos
    x[pasos_dom, 65] = 1.0

    if pasos_otr:
        otr_pts = np.asarray(otr_pts, dtype=np.float64)
        x[pasos_otr, 66:129] = normalizar_lote(otr_pts, otr_izq)
        mapa = {k: i for i, k in enumerate(pasos_dom)}
        rel = (otr_pts[:, 0, :2] - munecas[[mapa[k] for k in pasos_otr]]) / escala
        rel[:, 0] *= signo
        x[pasos_otr, 129:131] = rel
        x[pasos_otr, 131] = 1.0
    return x


# ---------------------------------------------------------------- aumento (sobre los rasgos)

def aumentar_rasgos(x: np.ndarray, rng: np.random.Generator, rot_grados=12.0, ruido=0.02,
                    escala_mov=(0.8, 1.25), p_hueco=0.08) -> np.ndarray:
    """Misma rotación para toda la secuencia (formas y trayectorias), amplitud del movimiento
    aleatoria, ruido en las formas y pasos perdidos al azar."""
    x = x.copy()
    th = np.deg2rad(rng.uniform(-rot_grados, rot_grados))
    c, s = np.cos(th), np.sin(th)

    def rotar(xy):
        a, b = xy[..., 0].copy(), xy[..., 1].copy()
        xy[..., 0], xy[..., 1] = c * a - s * b, s * a + c * b

    for ini, pres in ((0, 65), (66, 131)):
        presentes = x[:, pres] > 0
        forma = x[presentes, ini:ini + 63].reshape(-1, 21, 3)
        rotar(forma)
        forma += rng.normal(0, ruido, forma.shape)
        forma[:, 0] = 0.0
        x[presentes, ini:ini + 63] = forma.reshape(-1, 63)
    pos = x[:, 63:65]
    rotar(pos)
    x[:, 63:65] = pos * rng.uniform(*escala_mov)
    rel = x[:, 129:131]
    rotar(rel)
    x[:, 129:131] = rel
    huecos = rng.random(PASOS) < p_hueco
    x[huecos] = 0.0
    return x


# ---------------------------------------------------------------- modelo

class ModeloSecuencias(nn.Module):
    """Proyección → 2 convoluciones temporales (residual) → GRU bidireccional → media y máximo."""

    def __init__(self, n_rasgos: int, n_clases: int, oculto: int = 128, abandono: float = 0.3):
        super().__init__()
        self.entrada = nn.Sequential(nn.Linear(n_rasgos, oculto), nn.GELU(), nn.Dropout(abandono / 2))
        self.conv = nn.Sequential(
            nn.Conv1d(oculto, oculto, 5, padding=2), nn.GELU(),
            nn.Conv1d(oculto, oculto, 5, padding=2), nn.GELU())
        self.gru = nn.GRU(oculto, oculto, batch_first=True, bidirectional=True)
        self.salida = nn.Sequential(nn.LayerNorm(4 * oculto), nn.Dropout(abandono),
                                    nn.Linear(4 * oculto, n_clases))

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # x: (B, PASOS, n_rasgos)
        h = self.entrada(x)
        h = h + self.conv(h.transpose(1, 2)).transpose(1, 2)
        o, _ = self.gru(h)
        return self.salida(torch.cat([o.mean(dim=1), o.amax(dim=1)], dim=1))


class ClasificadorSecuencias:
    """Carga modelos/secuencias.pt y clasifica ventanas (para el intérprete)."""

    def __init__(self, ruta, dispositivo: str | None = None):
        datos = torch.load(ruta, map_location="cpu", weights_only=True)
        if datos["version_rasgos"] != VERSION_RASGOS:
            raise ValueError("El modelo de secuencias usa otra versión de rasgos: reentrenar.")
        self.clases: list[str] = list(datos["clases"])
        self.dominante: str = datos.get("dominante", "Right")
        self.ventana_s: float = float(datos["ventana_s"])
        self.dispositivo = dispositivo or ("cuda" if torch.cuda.is_available() else "cpu")
        self.modelo = ModeloSecuencias(RASGOS_POR_PASO, len(self.clases), **datos["hiper"])
        self.modelo.load_state_dict(datos["estado"])
        self.modelo.to(self.dispositivo).eval()
        self.media = datos["media"].to(self.dispositivo)
        self.desv = datos["desv"].to(self.dispositivo)
        self.metricas = datos.get("metricas", {})

    @torch.no_grad()
    def predecir(self, x: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(x).to(self.dispositivo)[None]
        t = (t - self.media) / self.desv
        return torch.softmax(self.modelo(t), dim=1)[0].cpu().numpy()


class VigiaSecuencias:
    """Mira los últimos ventana_s segundos en vivo y avisa cuando reconoce una seña con movimiento.

    Cada `cada` cuadros clasifica la ventana; si la misma clase (≠ NADA) supera `umbral` en
    `confirmaciones` evaluaciones seguidas, la devuelve. Después vacía la ventana y descansa
    `pausa` segundos para no detectar la misma seña dos veces."""

    def __init__(self, clasificador: ClasificadorSecuencias, umbral=0.85, confirmaciones=2,
                 cada=3, pausa: float | None = None):
        self.clf = clasificador
        self.umbral, self.confirmaciones, self.cada = umbral, confirmaciones, cada
        self.pausa = 0.75 * clasificador.ventana_s if pausa is None else pausa
        self.buffer: deque[tuple[float, list[dict]]] = deque()
        self._n = 0
        self._racha: tuple[str | None, int] = (None, 0)
        self._t_bloqueo = -1e9
        self.ultima: tuple[str | None, float] = (None, 0.0)   # para mostrar en pantalla

    def actualizar(self, ahora: float, manos: list[dict]) -> str | None:
        v = self.clf.ventana_s
        self.buffer.append((ahora, [{"mano": m["mano"], "puntos": m["puntos"]} for m in manos]))
        while self.buffer and self.buffer[0][0] < ahora - v:
            self.buffer.popleft()
        self._n += 1
        if self._n % self.cada or ahora < self._t_bloqueo:
            return None
        # hace falta casi una ventana completa de historia (con alguna mano)
        if not any(m for _, m in self.buffer) or self.buffer[0][0] > ahora - 0.8 * v:
            return None
        p = self.clf.predecir(rasgos_ventana(list(self.buffer), ahora - v, ahora, self.clf.dominante))
        i = int(np.argmax(p))
        clase = self.clf.clases[i]
        self.ultima = (clase, float(p[i]))
        if clase == CLASE_REPOSO or p[i] < self.umbral:
            self._racha = (None, 0)
            return None
        n = self._racha[1] + 1 if self._racha[0] == clase else 1
        self._racha = (clase, n)
        if n < self.confirmaciones:
            return None
        self._racha = (None, 0)
        self._t_bloqueo = ahora + self.pausa
        self.buffer.clear()
        return clase
