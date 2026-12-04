r"""Intérprete en vivo del alfabeto dactilológico (letras estáticas).

Uso:  .\.venv\Scripts\python.exe interprete.py [--sostener 1.0] [--umbral 0.6] [--camara 0]

Mantén una letra ~1 s (la barra se llena) y se escribe. Para repetir la misma letra
(LL, RR, CC…) relaja la mano o pasa por NADA y vuelve a hacerla.
Si después de escribir letras bajas la mano (o haces NADA) ~2 s, se agrega un espacio solo
(pasar lento de una letra a otra con la mano a la vista NO cierra la palabra)
(--espacio-auto 0 lo desactiva). Al cerrar una palabra con espacio, la voz la dice.

Teclas:
  Espacio     espacio (y se dice la palabra)
  Enter       decir todo el texto
  Retroceso   borrar la última letra
  Supr        limpiar todo el texto (y callar)
  V           modo de voz: palabras → letras y palabras → solo letras → apagada
  + / -       más / menos tiempo para escribir
  E           vista espejo sí/no
  Q / Esc     salir

Voz: --voz es_MX-claude-high (por defecto), --velocidad 1.0, --salida <dispositivo>,
     --sin-voz para no cargar Piper.

Fase 2 (si existe modelos\secuencias.pt; --sin-secuencias lo desactiva):
  - Reconoce letras con movimiento (J, Z, Ñ…) y palabras mirando los últimos ~2 s.
  - Si la letra estática que se acababa de escribir era el comienzo del movimiento (p. ej. la I
    antes de la J), se reemplaza por la letra con movimiento.
  - Mientras la mano se mueve rápido no se escriben letras estáticas.
  - Una palabra se escribe completa con espacio y la voz la dice.
Oyente (--escuchar): muestra arriba lo que dice la persona oyente (Whisper). M = micrófono sí/no.
Avatar (--avatar, activa --escuchar): otra ventana con una mano que deletrea lo que dice la persona oyente.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import joblib
import numpy as np

from comun import (ESPEJO_PANTALLA, RAIZ, VERSION_NORMALIZACION, Detector, abrir_camara,
                   dibujar_mano, leer_cuadro, normalizar, poner_texto, tamano_palma, vista_pantalla)

VENTANA = "SenaViva - interprete"
RUTA_MODELO = RAIZ / "modelos" / "clasificador_estatico.joblib"
RUTA_SECUENCIAS = RAIZ / "modelos" / "secuencias.pt"
CLASE_REPOSO = "NADA"

ESPACIO, RETROCESO, ESC, ENTER = 32, 8, 27, 13
MODOS_VOZ = ["palabras", "letras y palabras", "solo letras", "apagada"]
SUPR = 3014656  # tecla Supr con cv2.waitKeyEx en Windows

BLANCO, GRIS, VERDE, AMARILLO, ROJO = (255, 255, 255), (190, 190, 190), (120, 255, 120), (0, 220, 255), (60, 60, 255)


class Escritor:
    """Suaviza las probabilidades en el tiempo y decide cuándo escribir una letra."""

    def __init__(self, clases, sostener=1.0, umbral=0.6, alfa=0.35):
        self.clases = list(clases)
        self.sostener, self.umbral, self.alfa = sostener, umbral, alfa
        self.texto = ""
        self.ema = None          # probabilidades suavizadas (media móvil exponencial)
        self.candidata = None    # letra que se está sosteniendo
        self.t_candidata = 0.0
        self.bloqueada = None    # última letra escrita: no se repite hasta soltarla
        self.ultima_escrita, self.t_ultima_escrita = None, -1e9

    def actualizar(self, proba: np.ndarray | None, ahora: float):
        """proba = probabilidades del cuadro (None si no hay mano).
        Devuelve (candidata, prob_suavizada, progreso 0..1, letra_escrita|None)."""
        if proba is None:
            self.ema = None
        elif self.ema is None:
            self.ema = proba.copy()
        else:
            self.ema = self.alfa * proba + (1 - self.alfa) * self.ema

        cand, p = None, 0.0
        if self.ema is not None:
            i = int(np.argmax(self.ema))
            p = float(self.ema[i])
            if p >= self.umbral and self.clases[i] != CLASE_REPOSO:
                cand = self.clases[i]

        if cand != self.bloqueada:       # se soltó la letra escrita → se puede repetir
            self.bloqueada = None
        if cand != self.candidata:
            self.candidata, self.t_candidata = cand, ahora

        progreso, escrita = 0.0, None
        if cand is not None and cand != self.bloqueada:
            progreso = min(1.0, (ahora - self.t_candidata) / self.sostener)
            if progreso >= 1.0:
                self.texto += cand
                self.bloqueada = escrita = cand
                self.ultima_escrita, self.t_ultima_escrita = cand, ahora
        elif cand is not None:
            progreso = 1.0  # ya escrita, esperando que se suelte
        return cand, p, progreso, escrita

    def en_reposo(self) -> bool:
        """Sin mano a la vista, o la clase más probable es NADA. (Una transición lenta entre
        letras, con la mano a la vista y sin letra clara, NO cuenta como reposo.)"""
        if self.ema is None:
            return True
        return self.clases[int(np.argmax(self.ema))] == CLASE_REPOSO

    def top(self, n=3):
        if self.ema is None:
            return []
        idx = np.argsort(self.ema)[::-1][:n]
        return [(self.clases[i], float(self.ema[i])) for i in idx]


def cargar_modelo(ruta):
    if not ruta.exists():
        raise SystemExit(f"No existe {ruta}. Primero corre entrenar.py.")
    datos = joblib.load(ruta)
    if datos.get("version_normalizacion") != VERSION_NORMALIZACION:
        raise SystemExit("El modelo se entrenó con otra versión de la normalización. "
                         "Vuelve a correr entrenar.py.")
    return datos


def main():
    ap = argparse.ArgumentParser(description="Intérprete en vivo de letras estáticas LSCh.")
    ap.add_argument("--modelo", default=str(RUTA_MODELO))
    ap.add_argument("--sostener", type=float, default=1.0, help="segundos que hay que mantener la letra")
    ap.add_argument("--umbral", type=float, default=0.6, help="probabilidad suavizada mínima")
    ap.add_argument("--alfa", type=float, default=0.35, help="suavizado (más alto = reacciona más rápido)")
    ap.add_argument("--camara", type=int, default=0)
    ap.add_argument("--espacio-auto", type=float, default=2.0,
                    help="segundos sin letra para agregar un espacio solo (0 = desactivado)")
    ap.add_argument("--voz", default=None, help="voz de Piper (por defecto es_MX-claude-high)")
    ap.add_argument("--velocidad", type=float, default=1.0, help="velocidad de la voz")
    ap.add_argument("--salida", default=None, help="dispositivo de audio (ver voz.py --listar)")
    ap.add_argument("--modo-voz", choices=MODOS_VOZ, default="palabras")
    ap.add_argument("--sin-voz", action="store_true")
    ap.add_argument("--secuencias", default=str(RUTA_SECUENCIAS), help="modelo de la Fase 2")
    ap.add_argument("--sin-secuencias", action="store_true")
    ap.add_argument("--umbral-secuencias", type=float, default=0.85)
    ap.add_argument("--vel-max", type=float, default=1.5,
                    help="palmas/s: con la mano más rápida no se escriben letras estáticas")
    ap.add_argument("--escuchar", action="store_true", help="subtítulos de la persona oyente (Whisper)")
    ap.add_argument("--microfono", default=None, help="número o parte del nombre (escuchar.py --listar)")
    ap.add_argument("--whisper", default="large-v3-turbo")
    ap.add_argument("--avatar", action="store_true",
                    help="ventana con un avatar que deletrea lo que dice la persona oyente (activa --escuchar)")
    ap.add_argument("--cerrar-tras", type=float, default=0, help=argparse.SUPPRESS)  # para pruebas
    args = ap.parse_args()

    datos = cargar_modelo(Path(args.modelo))
    modelo, clases = datos["modelo"], datos["etiquetas"]
    print(f"Modelo: {len(clases)} clases ({' '.join(clases)}) · entrenado {datos.get('fecha', '?')}")
    esc = Escritor(clases, args.sostener, args.umbral, args.alfa)

    voz, modo_voz = None, "apagada"
    if not args.sin_voz:
        try:
            from voz import VOZ_POR_DEFECTO, Voz
            print("Cargando voz...")
            voz = Voz(args.voz or VOZ_POR_DEFECTO, args.velocidad, args.salida)
            modo_voz = args.modo_voz
        except Exception as e:  # sin voz el intérprete igual funciona
            print(f"No se pudo cargar la voz ({e}); sigo sin voz.")

    # ---- Fase 2: modelo de secuencias (opcional)
    vigia, dominante, es_palabra = None, "Right", None
    if not args.sin_secuencias and Path(args.secuencias).exists():
        try:
            from secuencias import ClasificadorSecuencias, VigiaSecuencias, es_palabra
            clf_sec = ClasificadorSecuencias(args.secuencias)
            vigia = VigiaSecuencias(clf_sec, umbral=args.umbral_secuencias)
            dominante = clf_sec.dominante
            print(f"Secuencias: {' '.join(c for c in clf_sec.clases if c != CLASE_REPOSO)} "
                  f"({clf_sec.dispositivo})")
        except Exception as e:
            print(f"No se pudo cargar el modelo de secuencias ({e}); sigo solo con letras estáticas.")

    # ---- Oyente → texto (opcional)
    avatar, dibujar_avatar = None, None
    if args.avatar:
        try:
            from avatar import VENTANA as VENTANA_AVATAR, Avatar
            from avatar import dibujar as dibujar_avatar
            avatar = Avatar()
            args.escuchar = True
        except Exception as e:
            print(f"No se pudo crear el avatar ({e}); sigo sin avatar.")

    def oido(texto: str):
        subtitulos.append(texto)
        print(f"» {texto}")
        if avatar:
            avatar.deletrear(texto)

    oyente, subtitulos = None, []
    if args.escuchar:
        try:
            from escuchar import Oyente
            oyente = Oyente(oido, args.whisper, args.microfono,
                            silenciar=(lambda: voz.hablando) if voz else None)
        except Exception as e:
            print(f"No se pudo iniciar el oyente ({e}); sigo sin subtítulos.")

    def cerrar_palabra():
        """Agrega un espacio y, si corresponde, dice la palabra recién terminada."""
        palabras = esc.texto.split()
        if not palabras:
            return
        esc.texto = esc.texto.rstrip(" ") + " "
        if voz and palabras and modo_voz in ("palabras", "letras y palabras"):
            voz.decir(palabras[-1])

    def escribir_secuencia(clase: str, ahora: float):
        """Escribe lo que reconoció el modelo de secuencias."""
        if es_palabra(clase):
            if esc.texto and not esc.texto.endswith(" "):
                cerrar_palabra()
            esc.texto += clase + " "
            if voz and modo_voz != "apagada":
                voz.decir(clase)
        else:
            # la letra estática recién escrita era el comienzo del movimiento → reemplazarla
            if (esc.ultima_escrita and ahora - esc.t_ultima_escrita < 0.9 * vigia.clf.ventana_s
                    and esc.texto.endswith(esc.ultima_escrita)):
                esc.texto = esc.texto[: -len(esc.ultima_escrita)]
            esc.texto += clase
            esc.ultima_escrita, esc.t_ultima_escrita = clase, ahora
            if voz and modo_voz in ("solo letras", "letras y palabras"):
                voz.decir_letra(clase)
        # la forma final del movimiento no debe escribirse además como letra estática
        esc.bloqueada = esc.candidata
        esc.t_candidata = ahora

    espejo = ESPEJO_PANTALLA
    destello, t_destello = "", 0.0
    letras_modelo = " ".join(c for c in clases if c != CLASE_REPOSO)
    if vigia:
        letras_modelo += "  ·  con movimiento: " + " ".join(
            c for c in vigia.clf.clases if c != CLASE_REPOSO)
    muneca_prev, velocidad = None, 0.0
    t_reposo = None   # desde cuándo la mano está en reposo (para el espacio automático)

    cam = abrir_camara(args.camara)
    t_arranque, n_cuadros = time.monotonic(), 0
    with Detector(num_manos=2 if vigia else 1) as det:
        while not (args.cerrar_tras and time.monotonic() - t_arranque > args.cerrar_tras):
            n_cuadros += 1
            ok, cuadro = leer_cuadro(cam)
            if not ok:
                print("No llegan cuadros de la cámara.")
                break
            ahora = time.monotonic()
            alto, ancho = cuadro.shape[:2]
            manos = det.detectar(cuadro)

            proba = None
            if manos:
                m = next((h for h in manos if h["mano"] == dominante), manos[0])
                x = normalizar(m["puntos"], m["mano"])[None]
                proba = modelo.predict_proba(x)[0]
                # velocidad de la muñeca en palmas/s (suavizada)
                muneca = m["puntos"][0, :2] / max(float(tamano_palma(m["puntos"])), 1e-6)
                if muneca_prev is not None and ahora > muneca_prev[1]:
                    v_inst = float(np.linalg.norm(muneca - muneca_prev[0]) / (ahora - muneca_prev[1]))
                    velocidad = 0.7 * velocidad + 0.3 * v_inst
                muneca_prev = (muneca, ahora)
            else:
                muneca_prev, velocidad = None, 0.0
            if vigia and velocidad > args.vel_max:
                esc.t_candidata = ahora   # mano en movimiento: no cuenta tiempo para letra estática
            cand, p, progreso, escrita = esc.actualizar(proba, ahora)
            if escrita:
                destello, t_destello = escrita, ahora
                if voz and modo_voz in ("solo letras", "letras y palabras"):
                    voz.decir_letra(escrita)
            if vigia:
                dinamica = vigia.actualizar(ahora, manos)
                if dinamica:
                    escribir_secuencia(dinamica, ahora)
                    destello, t_destello = dinamica, ahora
            # espacio automático: hubo letras y la mano lleva un rato en reposo (bajada o NADA)
            if not esc.en_reposo():
                t_reposo = None
            elif t_reposo is None:
                t_reposo = ahora
            if (args.espacio_auto > 0 and esc.texto and not esc.texto.endswith(" ")
                    and t_reposo is not None and ahora - t_reposo >= args.espacio_auto):
                cerrar_palabra()

            # ---- dibujo
            vista, manos_vista = vista_pantalla(cuadro, manos, espejo)
            for mv in manos_vista:
                dibujar_mano(vista, mv["puntos"], VERDE if cand else AMARILLO)

            # barra de progreso bajo la letra candidata
            bx, by, bw, bh = 20, 140, 220, 14
            cv2.rectangle(vista, (bx, by), (bx + bw, by + bh), (60, 60, 60), -1)
            if progreso > 0:
                lleno = VERDE if cand == esc.bloqueada else AMARILLO
                cv2.rectangle(vista, (bx, by), (bx + int(bw * progreso), by + bh), lleno, -1)

            # barras del top 3 (derecha)
            top = esc.top(3)
            for i, (c, pc) in enumerate(top):
                y0 = 24 + i * 40
                cv2.rectangle(vista, (ancho - 300, y0), (ancho - 300 + int(200 * pc), y0 + 26),
                              VERDE if i == 0 else (120, 120, 120), -1)

            # franja inferior con el texto (y encima, la de subtítulos del oyente)
            cv2.rectangle(vista, (0, alto - 130), (ancho, alto), (25, 25, 25), -1)
            if oyente:
                cv2.rectangle(vista, (0, alto - 235), (ancho, alto - 130), (45, 30, 20), -1)

            lineas = [
                (cand if cand else ("—" if manos else "sin mano"), (20, 4), 96 if cand else 48,
                 VERDE if cand else GRIS),
                (f"{p:.0%}" if manos else "", (250, 40), 28, GRIS),
                (f"sostener {esc.sostener:.1f} s · umbral {esc.umbral:.0%} · voz: {modo_voz}"
                 + (" · hablando…" if voz and voz.hablando else ""), (20, 164), 20, GRIS),
                (f"Letras del modelo: {letras_modelo}", (20, 192), 18, GRIS),
            ]
            if vigia:
                c_sec, p_sec = vigia.ultima
                lineas.append((f"movimiento: {c_sec or '—'} {p_sec:.0%} · mano {velocidad:.1f} palmas/s",
                               (20, 218), 20, AMARILLO if c_sec and c_sec != CLASE_REPOSO else GRIS))
            if oyente:
                estado = ("micrófono apagado (M)" if not oyente.activo else
                          "transcribiendo…" if oyente.procesando else "escuchando…")
                lineas.append((f"Oyente: {estado} · M: micrófono", (24, alto - 228), 18, GRIS))
                if subtitulos:
                    lineas.append((subtitulos[-1][-60:], (24, alto - 202), 36, AMARILLO))
            for i, (c, pc) in enumerate(top):
                lineas.append((f"{c} {pc:.0%}", (ancho - 90, 22 + i * 40), 22, BLANCO))

            visible = esc.texto[-34:]
            lineas.append(((visible if visible else "") + "▏", (24, alto - 118), 52, BLANCO))
            lineas.append(("Espacio · Enter: decir todo · Retroceso: borrar · Supr: limpiar · "
                           "V: voz · +/-: tiempo · E: espejo · Q/Esc: salir", (24, alto - 40), 20, GRIS))
            if destello and ahora - t_destello < 0.6:
                lineas.append((f"+ {destello}", (ancho // 2 - 60, alto // 2 - 80), 120, VERDE))
            vista = poner_texto(vista, lineas, fondo=False)
            cv2.imshow(VENTANA, vista)
            if avatar:
                cv2.imshow(VENTANA_AVATAR, dibujar_avatar(
                    avatar, ahora, subtitulo=subtitulos[-1] if subtitulos else "Esperando a la persona oyente…",
                    estado=("mic apagado (M)" if oyente and not oyente.activo else "")))

            # ---- teclado
            k = cv2.waitKeyEx(1)
            if k in (ESC, ord("q"), ord("Q")):
                break
            elif k == ESPACIO:
                cerrar_palabra()
            elif k == ENTER:
                if voz and esc.texto.strip():
                    voz.decir(esc.texto, interrumpir=True)
            elif k == RETROCESO:
                esc.texto = esc.texto[:-1]
            elif k == SUPR:
                esc.texto = ""
                if voz:
                    voz.callar()
            elif k in (ord("v"), ord("V")):
                if voz:
                    modo_voz = MODOS_VOZ[(MODOS_VOZ.index(modo_voz) + 1) % len(MODOS_VOZ)]
            elif k in (ord("+"), ord("=")):
                esc.sostener = min(3.0, esc.sostener + 0.1)
            elif k in (ord("-"), ord("_")):
                esc.sostener = max(0.3, esc.sostener - 0.1)
            elif k in (ord("e"), ord("E")):
                espejo = not espejo
            elif k in (ord("m"), ord("M")):
                if oyente:
                    oyente.activo = not oyente.activo
            if cv2.getWindowProperty(VENTANA, cv2.WND_PROP_VISIBLE) < 1:
                break

    cam.release()
    cv2.destroyAllWindows()
    if oyente:
        oyente.cerrar()
    if voz:
        voz.cerrar()
    if args.cerrar_tras:
        print(f"[prueba] {n_cuadros} cuadros en {time.monotonic() - t_arranque:.1f} s")
    if esc.texto:
        print(f"Texto final: {esc.texto}")


if __name__ == "__main__":
    main()
