r"""Captura de tomas para entrenar letras estáticas (Fase 1) o secuencias (Fase 2).

Uso:  .\.venv\Scripts\python.exe capturar.py [--persona p1] [--etiqueta A] [--duracion 2] [--camara 0]
      .\.venv\Scripts\python.exe capturar.py --secuencias      letras con movimiento y palabras

Modo --secuencias: usa etiquetas_secuencias.txt y guarda en datos\secuencias.csv. Se guardan
TODAS las manos de cada cuadro (hasta 2; una fila por mano, mismo número de cuadro), así sirven
palabras de dos manos. Haz el movimiento completo dentro de los 2 s de la toma.

Teclas:
  Flecha izq / der   cambiar etiqueta (también , y .)
  Espacio            grabar una toma (Espacio otra vez la corta antes de tiempo)
  Retroceso          borrar la última toma grabada en esta sesión
  E                  vista espejo sí/no
  Q / Esc            salir

Cada toma guarda en datos\capturas.csv una fila por cuadro con los 21 puntos SIN procesar
(x, y en 0..1 y z tal como los entrega MediaPipe), más el ancho y alto del cuadro para pasar a píxeles.
Solo se guardan cuadros con exactamente una mano a la vista.
"""

from __future__ import annotations

import argparse
import csv
import secrets
import time
import unicodedata
from collections import Counter
from datetime import datetime

import cv2

from comun import (ESPEJO_PANTALLA, RAIZ, Detector, abrir_camara, dibujar_mano, leer_cuadro,
                   leer_etiquetas, poner_texto, vista_pantalla)

VENTANA = "SenaViva - captura"
RUTA_CSV = RAIZ / "datos" / "capturas.csv"
RUTA_CSV_SECUENCIAS = RAIZ / "datos" / "secuencias.csv"
RUTA_ETIQUETAS_SECUENCIAS = RAIZ / "etiquetas_secuencias.txt"
COLUMNAS = (["toma", "persona", "etiqueta", "mano", "score", "cuadro", "t_ms", "ancho", "alto"]
            + [f"{eje}{i}" for i in range(21) for eje in "xyz"])
MIN_CUADROS = 10        # una toma con menos cuadros válidos se descarta
ESPERA_S = 0.6          # pausa tras Espacio para retirar la mano que presionó la tecla

# Teclas de flecha con cv2.waitKeyEx en Windows
IZQ, DER = 2424832, 2555904
RETROCESO, ESPACIO, ESC = 8, 32, 27

NOMBRE_MANO = {"Right": "Derecha", "Left": "Izquierda"}
ROJO, VERDE, AMARILLO, BLANCO, GRIS = (60, 60, 255), (120, 255, 120), (0, 220, 255), (255, 255, 255), (200, 200, 200)


# ---------------------------------------------------------------- CSV

def contar_tomas() -> Counter:
    conteo = Counter()
    if not RUTA_CSV.exists():
        return conteo
    with RUTA_CSV.open(encoding="utf-8", newline="") as f:
        vistas = set()
        for fila in csv.DictReader(f):
            if fila["toma"] not in vistas:
                vistas.add(fila["toma"])
                conteo[fila["etiqueta"]] += 1
    return conteo


def guardar_toma(filas: list[list]) -> None:
    RUTA_CSV.parent.mkdir(parents=True, exist_ok=True)
    nuevo = not RUTA_CSV.exists() or RUTA_CSV.stat().st_size == 0
    with RUTA_CSV.open("a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if nuevo:
            w.writerow(COLUMNAS)
        w.writerows(filas)


def borrar_toma(toma: str) -> int:
    """Reescribe el CSV sin las filas de esa toma. Devuelve cuántas filas quitó."""
    with RUTA_CSV.open(encoding="utf-8", newline="") as f:
        lector = csv.reader(f)
        cabecera = next(lector)
        filas = list(lector)
    quedan = [r for r in filas if r[0] != toma]
    temporal = RUTA_CSV.with_suffix(".tmp")
    with temporal.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(cabecera)
        w.writerows(quedan)
    temporal.replace(RUTA_CSV)
    return len(filas) - len(quedan)


def nuevo_id_toma() -> str:
    return f"{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"


def fila_csv(toma, persona, etiqueta, mano, n_cuadro, t_ms, ancho, alto) -> list:
    return ([toma, persona, etiqueta, mano["mano"], f"{mano['score']:.4f}", n_cuadro, t_ms, ancho, alto]
            + [f"{v:.6f}" for v in mano["crudos"].reshape(-1)])


# ---------------------------------------------------------------- interfaz

def resumen_conteo(etiquetas, conteo, por_linea=14) -> list[str]:
    items = [f"{e}:{conteo.get(e, 0)}" for e in etiquetas]
    return ["  ".join(items[i:i + por_linea]) for i in range(0, len(items), por_linea)]


def main():
    global RUTA_CSV
    ap = argparse.ArgumentParser(description="Captura de tomas.")
    ap.add_argument("--persona", default="p1", help="identificador de quien seña (sin Ñ ni tildes)")
    ap.add_argument("--etiqueta", default=None, help="etiqueta inicial")
    ap.add_argument("--duracion", type=float, default=2.0,
                    help="segundos por toma (en secuencias debe coincidir con secuencias.VENTANA_S)")
    ap.add_argument("--camara", type=int, default=0)
    ap.add_argument("--secuencias", action="store_true",
                    help="letras con movimiento y palabras → datos\\secuencias.csv")
    args = ap.parse_args()

    if args.secuencias:
        RUTA_CSV = RUTA_CSV_SECUENCIAS
        etiquetas = leer_etiquetas(RUTA_ETIQUETAS_SECUENCIAS)
    else:
        etiquetas = leer_etiquetas()
    idx = 0
    if args.etiqueta:
        e = unicodedata.normalize("NFC", args.etiqueta)
        if e not in etiquetas:
            raise SystemExit(f"'{e}' no está en el archivo de etiquetas")
        idx = etiquetas.index(e)
    print(f"Guardando en {RUTA_CSV}")

    conteo = contar_tomas()
    tomas_sesion: list[tuple[str, str]] = []   # (id, etiqueta) para poder deshacer
    estado = "libre"                           # libre | espera | grabando
    t_inicio = t0 = 0.0
    filas: list[list] = []
    n_cuadros = 0                              # cuadros con mano guardados en la toma
    toma = ""
    etiqueta_toma = ""
    descartados = 0
    mensaje, t_mensaje = "", 0.0
    espejo = ESPEJO_PANTALLA

    def avisar(txt):
        nonlocal mensaje, t_mensaje
        mensaje, t_mensaje = txt, time.monotonic()
        print(txt)

    def terminar_toma():
        nonlocal estado
        estado = "libre"
        if n_cuadros >= MIN_CUADROS:
            guardar_toma(filas)
            conteo[etiqueta_toma] += 1
            tomas_sesion.append((toma, etiqueta_toma))
            avisar(f"Toma {toma} guardada: {etiqueta_toma}, {n_cuadros} cuadros"
                   + (f" ({descartados} descartados)" if descartados else ""))
        else:
            avisar(f"Toma descartada: solo {n_cuadros} cuadros con mano (mínimo {MIN_CUADROS})")

    cam = abrir_camara(args.camara)
    with Detector(num_manos=2) as det:
        while True:
            ok, cuadro = leer_cuadro(cam)
            if not ok:
                print("No llegan cuadros de la cámara.")
                break
            ahora = time.monotonic()
            alto, ancho = cuadro.shape[:2]
            manos = det.detectar(cuadro)

            # ---- máquina de estados de la toma
            if estado == "espera" and ahora >= t_inicio:
                estado, t0 = "grabando", ahora
            if estado == "grabando":
                t_ms = int((ahora - t0) * 1000)
                if args.secuencias and manos:
                    for m in manos:
                        filas.append(fila_csv(toma, args.persona, etiqueta_toma, m, n_cuadros,
                                              t_ms, ancho, alto))
                    n_cuadros += 1
                elif not args.secuencias and len(manos) == 1:
                    filas.append(fila_csv(toma, args.persona, etiqueta_toma, manos[0], n_cuadros,
                                          t_ms, ancho, alto))
                    n_cuadros += 1
                else:
                    descartados += 1
                if ahora - t0 >= args.duracion:
                    terminar_toma()

            # ---- dibujo
            vista, manos_vista = vista_pantalla(cuadro, manos, espejo)
            for m in manos_vista:
                dibujar_mano(vista, m["puntos"], ROJO if estado == "grabando" else AMARILLO)
            if estado == "grabando":
                cv2.rectangle(vista, (0, 0), (ancho - 1, alto - 1), ROJO, 10)

            etiqueta = etiquetas[idx]
            lineas = [
                (etiqueta, (20, 10), 96, BLANCO),
                (f"{idx + 1}/{len(etiquetas)} · tomas de «{etiqueta}»: {conteo.get(etiqueta, 0)} · "
                 f"persona: {args.persona}", (20, 130), 24, GRIS),
            ]
            if estado == "libre":
                lineas.append(("Espacio: grabar toma", (20, 168), 28, VERDE))
            elif estado == "espera":
                lineas.append((f"Prepárate… {t_inicio - ahora:0.1f}", (20, 168), 28, AMARILLO))
            else:
                lineas.append((f"● GRABANDO «{etiqueta_toma}»  {n_cuadros} cuadros  "
                               f"{ahora - t0:0.1f}/{args.duracion:0.1f} s", (20, 168), 28, ROJO))
            if args.secuencias:
                lineas.append(("modo secuencias: haz el movimiento completo dentro de la toma",
                               (20, 212), 22, AMARILLO))
            elif len(manos) > 1:
                lineas.append(("Hay 2 manos: deja a la vista solo la que hace la seña",
                               (20, 212), 26, ROJO))
            elif not manos and estado != "libre":
                lineas.append(("No se ve la mano", (20, 212), 26, ROJO))
            for m in manos_vista:
                muneca = m["puntos"][0]
                lineas.append((NOMBRE_MANO.get(m["mano"], m["mano"]),
                               (int(muneca[0]) - 40, int(muneca[1]) + 16), 22, AMARILLO))
            if mensaje and ahora - t_mensaje < 4:
                lineas.append((mensaje, (20, alto - 130), 24, VERDE))
            resumen = resumen_conteo(etiquetas, conteo)
            for i, txt in enumerate(resumen):
                lineas.append((txt, (20, alto - 40 - 26 * (len(resumen) - i)), 18, GRIS))
            lineas.append(("← →: etiqueta · Espacio: grabar · Retroceso: borrar última · "
                           "E: espejo · Q/Esc: salir", (20, alto - 36), 20, BLANCO))
            vista = poner_texto(vista, lineas)
            cv2.imshow(VENTANA, vista)

            # ---- teclado
            k = cv2.waitKeyEx(1)
            if k == -1:
                pass
            elif k in (ESC, ord("q"), ord("Q")):
                if estado == "grabando":
                    terminar_toma()
                break
            elif k == ESPACIO:
                if estado == "libre":
                    toma, etiqueta_toma = nuevo_id_toma(), etiqueta
                    filas, descartados, n_cuadros = [], 0, 0
                    estado, t_inicio = "espera", ahora + ESPERA_S
                elif estado == "espera":
                    estado = "libre"
                    avisar("Toma cancelada")
                else:
                    terminar_toma()
            elif estado == "libre" and k in (IZQ, ord(",")):
                idx = (idx - 1) % len(etiquetas)
            elif estado == "libre" and k in (DER, ord(".")):
                idx = (idx + 1) % len(etiquetas)
            elif estado == "libre" and k == RETROCESO:
                if tomas_sesion:
                    t_id, t_et = tomas_sesion.pop()
                    n = borrar_toma(t_id)
                    conteo[t_et] -= 1
                    avisar(f"Borrada la toma {t_id} ({t_et}, {n} cuadros)")
                else:
                    avisar("No hay tomas de esta sesión para borrar")
            elif k in (ord("e"), ord("E")):
                espejo = not espejo

            if cv2.getWindowProperty(VENTANA, cv2.WND_PROP_VISIBLE) < 1:
                if estado == "grabando":
                    terminar_toma()
                break

    cam.release()
    cv2.destroyAllWindows()
    total = sum(conteo.values())
    print(f"Total de tomas en {RUTA_CSV}: {total}")


if __name__ == "__main__":
    main()
