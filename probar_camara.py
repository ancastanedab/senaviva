r"""Prueba de cámara: muestra los 21 puntos de cada mano.

Uso:  .\.venv\Scripts\python.exe probar_camara.py [--camara 0]
Teclas: N = números de los puntos, E = vista espejo sí/no, Q o Esc = salir.
"""

import argparse
import time

import cv2

from comun import (ESPEJO_PANTALLA, Detector, abrir_camara, dibujar_mano, leer_cuadro,
                   poner_texto, vista_pantalla)

VENTANA = "SenaViva - prueba de camara"
NOMBRE_MANO = {"Right": "Derecha", "Left": "Izquierda"}
COLOR_MANO = {"Right": (0, 220, 255), "Left": (255, 160, 0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camara", type=int, default=0)
    ap.add_argument("--voltear", action=argparse.BooleanOptionalAction, default=None,
                    help="forzar (--voltear) o evitar (--no-voltear) el volteo del cuadro que va a "
                         "MediaPipe; por defecto usa comun.VOLTEAR_CUADRO")
    args = ap.parse_args()

    cam = abrir_camara(args.camara)
    numeros, espejo = False, ESPEJO_PANTALLA
    fps, t_prev = 0.0, time.perf_counter()

    with Detector(num_manos=2) as det:
        while True:
            ok, cuadro = leer_cuadro(cam, args.voltear)
            if not ok:
                print("No llegan cuadros de la cámara.")
                break
            manos = det.detectar(cuadro)
            vista, manos_vista = vista_pantalla(cuadro, manos, espejo)

            for m in manos_vista:
                dibujar_mano(vista, m["puntos"], COLOR_MANO.get(m["mano"], (0, 255, 0)), numeros)

            t = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(t - t_prev, 1e-6))
            t_prev = t

            alto = vista.shape[0]
            lineas = [
                ("SeñaViva — prueba de cámara", (16, 12), 30, (255, 255, 255)),
                (f"{fps:4.1f} FPS · manos: {len(manos)} · espejo: {'sí' if espejo else 'no'}",
                 (16, 56), 22, (180, 255, 180)),
                ("N: números · E: espejo · Q / Esc: salir", (16, alto - 44), 22, (220, 220, 220)),
            ]
            for m in manos_vista:
                muneca = m["puntos"][0]
                lineas.append((f"{NOMBRE_MANO.get(m['mano'], m['mano'])} {m['score']:.2f}",
                               (int(muneca[0]) - 40, int(muneca[1]) + 16), 22,
                               COLOR_MANO.get(m["mano"], (0, 255, 0))))
            vista = poner_texto(vista, lineas)

            cv2.imshow(VENTANA, vista)
            tecla = cv2.waitKey(1) & 0xFF
            if tecla in (ord("q"), ord("Q"), 27):
                break
            if tecla in (ord("n"), ord("N")):
                numeros = not numeros
            if tecla in (ord("e"), ord("E")):
                espejo = not espejo
            if cv2.getWindowProperty(VENTANA, cv2.WND_PROP_VISIBLE) < 1:
                break

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
