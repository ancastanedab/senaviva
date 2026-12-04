r"""Fase 2: entrena el modelo de secuencias (letras con movimiento y palabras) en la GPU.

Uso:  .\.venv\Scripts\python.exe entrenar_secuencias.py [--epocas 120] [--zurdo]

- Lee datos\secuencias.csv (etiquetas activas de etiquetas_secuencias.txt).
- Agrega las tomas estáticas de datos\capturas.csv como NADA ("no hay seña con movimiento"),
  así el modelo aprende que una letra quieta no es una J o una Z (--sin-estaticas lo evita).
- Cada toma es UNA muestra: la validación cruzada separa por toma (y por persona si hay 2+).
- Aumento en cada época: desplazamiento y estiramiento de la ventana en el tiempo, rotación,
  amplitud del movimiento, ruido y pasos perdidos.
- Informa exactitud, letras que más se confunden, y la exactitud con la ventana corrida ±0,4 s
  (en vivo la seña no cae justo centrada en la ventana).
- Guarda modelos\secuencias.pt y resultados\matriz_secuencias.png.
"""

from __future__ import annotations

import argparse
import csv
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from torch import nn

from comun import RAIZ, a_pixeles, leer_etiquetas
from entrenar import guardar_matriz, reportar_confusiones
from secuencias import (CLASE_REPOSO, PASOS, RASGOS_POR_PASO, VENTANA_S, VERSION_RASGOS,
                        ModeloSecuencias, aumentar_rasgos, rasgos_ventana)

RUTA_SECUENCIAS = RAIZ / "datos" / "secuencias.csv"
RUTA_ESTATICAS = RAIZ / "datos" / "capturas.csv"
RUTA_ETIQUETAS = RAIZ / "etiquetas_secuencias.txt"
RUTA_MODELO = RAIZ / "modelos" / "secuencias.pt"
DIR_RESULTADOS = RAIZ / "resultados"
COLS_PUNTOS = [f"{eje}{i}" for i in range(21) for eje in "xyz"]
HIPER = {"oculto": 128, "abandono": 0.3}


# ---------------------------------------------------------------- datos

def cargar_tomas(ruta: Path, activas: set[str] | None, etiqueta_fija: str | None = None) -> list[dict]:
    """Agrupa el CSV en tomas: {'toma','etiqueta','persona','cuadros': [(t_s, [mano...]), ...]}."""
    if not ruta.exists():
        return []
    tomas: dict[str, dict] = {}
    por_cuadro: dict[str, dict[int, list]] = defaultdict(lambda: defaultdict(list))
    tiempos: dict[str, dict[int, float]] = defaultdict(dict)
    with ruta.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            e = etiqueta_fija or unicodedata.normalize("NFC", r["etiqueta"])
            if activas is not None and e not in activas:
                continue
            t = r["toma"]
            tomas.setdefault(t, {"toma": t, "etiqueta": e, "persona": r["persona"]})
            crudos = np.array([float(r[c]) for c in COLS_PUNTOS]).reshape(21, 3)
            k = int(r["cuadro"])
            por_cuadro[t][k].append({"mano": r["mano"],
                                     "puntos": a_pixeles(crudos, float(r["ancho"]), float(r["alto"]))})
            tiempos[t][k] = int(r["t_ms"]) / 1000.0
    for t, info in tomas.items():
        info["cuadros"] = [(tiempos[t][k], por_cuadro[t][k]) for k in sorted(por_cuadro[t])]
    return list(tomas.values())


def ventana_aleatoria(rng: np.random.Generator) -> tuple[float, float]:
    largo = VENTANA_S * rng.uniform(0.85, 1.1)
    ini = rng.uniform(-0.35, VENTANA_S - largo + 0.35)
    return ini, ini + largo


def congelar(x: np.ndarray, rng: np.random.Generator) -> np.ndarray | None:
    """Negativo difícil: la misma forma de mano de una seña con movimiento, pero quieta
    (un paso repetido en toda la ventana, posición en el centro y un leve temblor)."""
    presentes = np.flatnonzero(x[:, 65] > 0)
    if len(presentes) == 0:
        return None
    k = presentes[rng.integers(len(presentes))]
    q = np.repeat(x[k:k + 1], PASOS, axis=0)
    q[:, 63:65] = rng.normal(0, 0.03, (PASOS, 2))
    return q


def rasgos_fijos(tomas, dominante, corrimiento=0.0) -> np.ndarray:
    return np.stack([rasgos_ventana(t["cuadros"], corrimiento, VENTANA_S + corrimiento, dominante)
                     for t in tomas])


# ---------------------------------------------------------------- entrenamiento

def entrenar_modelo(tomas, y, n_clases, args, dispositivo, semilla, idx_reposo=None):
    rng = np.random.default_rng(semilla)
    torch.manual_seed(semilla)
    base = rasgos_fijos(tomas, args.dominante)
    media = base.reshape(-1, RASGOS_POR_PASO).mean(axis=0)
    desv = np.maximum(base.reshape(-1, RASGOS_POR_PASO).std(axis=0), 1e-2)
    media_t = torch.tensor(media, dtype=torch.float32, device=dispositivo)
    desv_t = torch.tensor(desv, dtype=torch.float32, device=dispositivo)

    # Pesos ∝ 1/√(tomas de la clase): compensa que NADA tenga muchas más tomas sin empujar al modelo
    # a ver letras con movimiento donde no las hay (en vivo un falso positivo escribe una letra falsa).
    conteo = np.bincount(y, minlength=n_clases).astype(np.float64)
    pesos = 1.0 / np.sqrt(np.maximum(conteo, 1))
    pesos *= n_clases / pesos.sum()
    criterio = nn.CrossEntropyLoss(weight=torch.tensor(pesos, dtype=torch.float32, device=dispositivo),
                                   label_smoothing=0.05)
    modelo = ModeloSecuencias(RASGOS_POR_PASO, n_clases, **HIPER).to(dispositivo)
    opt = torch.optim.AdamW(modelo.parameters(), lr=args.lr, weight_decay=1e-2)
    con_movimiento = [i for i in range(len(tomas)) if idx_reposo is None or y[i] != idx_reposo]
    n_congeladas = int(len(con_movimiento) * args.congeladas) if idx_reposo is not None else 0
    n_por_epoca = len(tomas) + n_congeladas
    pasos_por_epoca = max(1, int(np.ceil(n_por_epoca / args.lote)))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epocas * pasos_por_epoca)

    modelo.train()
    for _ in range(args.epocas):
        X = [aumentar_rasgos(rasgos_ventana(t["cuadros"], *ventana_aleatoria(rng), args.dominante), rng)
             for t in tomas]
        ys = list(y)
        for i in rng.choice(con_movimiento, size=n_congeladas, replace=True) if n_congeladas else []:
            q = congelar(rasgos_ventana(tomas[i]["cuadros"], 0.0, VENTANA_S, args.dominante), rng)
            if q is not None:
                X.append(aumentar_rasgos(q, rng, escala_mov=(1.0, 1.0)))
                ys.append(idx_reposo)
        Xt = (torch.tensor(np.stack(X), device=dispositivo) - media_t) / desv_t
        yt = torch.tensor(ys, dtype=torch.long, device=dispositivo)
        orden = torch.randperm(len(ys), device=dispositivo)
        for i in range(0, len(ys), args.lote):
            sel = orden[i:i + args.lote]
            perdida = criterio(modelo(Xt[sel]), yt[sel])
            opt.zero_grad(set_to_none=True)
            perdida.backward()
            nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            opt.step()
            sched.step()
    modelo.eval()
    return modelo, media_t, desv_t


@torch.no_grad()
def predecir(modelo, media_t, desv_t, X, dispositivo) -> np.ndarray:
    Xt = (torch.tensor(X, device=dispositivo) - media_t) / desv_t
    return torch.softmax(modelo(Xt), dim=1).cpu().numpy()


def validar(tomas, y, grupos, splitter, n_clases, args, dispositivo):
    """Devuelve predicciones fuera de pliegue con la ventana centrada y corrida ±0,4 s."""
    pred = {c: np.zeros(len(y), dtype=int) for c in (0.0, -0.4, 0.4)}
    for i, (tr, te) in enumerate(splitter.split(np.zeros(len(y)), y, grupos)):
        m, mu, sd = entrenar_modelo([tomas[j] for j in tr], y[tr], n_clases, args, dispositivo,
                                    args.semilla + i, args.idx_reposo)
        prueba = [tomas[j] for j in te]
        for c in pred:
            pred[c][te] = predecir(m, mu, sd, rasgos_fijos(prueba, args.dominante, c), dispositivo).argmax(1)
    return pred


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="Entrena el modelo de secuencias (Fase 2).")
    ap.add_argument("--csv", type=Path, default=RUTA_SECUENCIAS)
    ap.add_argument("--estaticas", type=Path, default=RUTA_ESTATICAS)
    ap.add_argument("--sin-estaticas", action="store_true")
    ap.add_argument("--modelo", type=Path, default=RUTA_MODELO)
    ap.add_argument("--resultados", type=Path, default=DIR_RESULTADOS)
    ap.add_argument("--epocas", type=int, default=120)
    ap.add_argument("--lote", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--pliegues", type=int, default=5)
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--zurdo", action="store_true", help="la mano dominante es la izquierda")
    ap.add_argument("--congeladas", type=float, default=1.0,
                    help="negativos 'congelados' por época, como fracción de las tomas con movimiento")
    ap.add_argument("--sin-evaluar", action="store_true", help="solo entrenar el modelo final")
    args = ap.parse_args()
    args.dominante = "Left" if args.zurdo else "Right"
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Dispositivo: {dispositivo}" + (f" ({torch.cuda.get_device_name(0)})" if dispositivo == "cuda" else ""))

    activas = set(leer_etiquetas(RUTA_ETIQUETAS))
    tomas = cargar_tomas(args.csv, activas)
    if not tomas:
        raise SystemExit(f"No hay tomas de secuencias en {args.csv}. Graba con: capturar.py --secuencias")
    n_sec = len(tomas)
    if not args.sin_estaticas and CLASE_REPOSO in activas:
        tomas += cargar_tomas(args.estaticas, None, etiqueta_fija=CLASE_REPOSO)
    print(f"{n_sec} tomas de secuencias + {len(tomas) - n_sec} estáticas como {CLASE_REPOSO}")

    conteo = Counter(t["etiqueta"] for t in tomas)
    orden = leer_etiquetas(RUTA_ETIQUETAS)
    clases = [e for e in orden if conteo[e] > 0]
    sin_datos = [e for e in orden if conteo[e] == 0]
    print("Tomas por clase: " + "  ".join(f"{e}:{conteo[e]}" for e in clases))
    if sin_datos:
        print(f"⚠ Sin datos (no entran al modelo): {' '.join(sin_datos)}")
    if len(clases) < 2:
        raise SystemExit("Hacen falta al menos 2 clases con datos.")
    indice = {c: i for i, c in enumerate(clases)}
    args.idx_reposo = indice.get(CLASE_REPOSO)
    y = np.array([indice[t["etiqueta"]] for t in tomas])
    personas = np.array([t["persona"] for t in tomas])
    metricas = {}

    if not args.sin_evaluar:
        evaluables = [c for c in clases if conteo[c] >= 2]
        fuera = [c for c in clases if conteo[c] < 2]
        if fuera:
            print(f"⚠ Con 1 sola toma (entran al modelo pero NO a la evaluación): {' '.join(fuera)}")
        sel = np.isin(y, [indice[c] for c in evaluables])
        te_tomas = [t for t, s in zip(tomas, sel) if s]
        ye = y[sel]
        k = min(args.pliegues, min(conteo[c] for c in evaluables))
        print(f"\nValidación cruzada separando por toma ({k} pliegues, {args.epocas} épocas)...")
        t0 = time.perf_counter()
        pred = validar(te_tomas, ye, None, StratifiedKFold(k, shuffle=True, random_state=args.semilla),
                       len(clases), args, dispositivo)
        nombres = np.array(clases, dtype=object)
        exact = accuracy_score(ye, pred[0.0])
        print(f"  exactitud: {exact:.2%} · F1 macro: {f1_score(ye, pred[0.0], average='macro'):.2%} · "
              f"ventana corrida -0,4 s: {accuracy_score(ye, pred[-0.4]):.2%} · "
              f"+0,4 s: {accuracy_score(ye, pred[0.4]):.2%}   [{time.perf_counter() - t0:.0f} s]")
        print("\n" + classification_report(nombres[ye], nombres[pred[0.0]], labels=evaluables,
                                           digits=3, zero_division=0))
        cm = reportar_confusiones(nombres[ye], nombres[pred[0.0]], evaluables, unidad="tomas")
        ruta_png = args.resultados / "matriz_secuencias.png"
        guardar_matriz(cm, evaluables, ruta_png, f"Secuencias, separando por toma · exactitud {exact:.1%}")
        print(f"\nMatriz de confusión: {ruta_png}")
        metricas = {"exactitud": exact, "exactitud_corrida_menos": accuracy_score(ye, pred[-0.4]),
                    "exactitud_corrida_mas": accuracy_score(ye, pred[0.4]), "pliegues": k}

        if len(set(personas[sel])) >= 2:
            print("\nDejando una persona fuera:")
            pp = validar(te_tomas, ye, personas[sel], LeaveOneGroupOut(), len(clases), args, dispositivo)
            for p in sorted(set(personas[sel])):
                s = personas[sel] == p
                print(f"  probando con {p} (entrenado sin {p}): {accuracy_score(ye[s], pp[0.0][s]):.2%}")

    print("\nEntrenando modelo final con todos los datos...")
    t0 = time.perf_counter()
    modelo, media_t, desv_t = entrenar_modelo(tomas, y, len(clases), args, dispositivo, args.semilla,
                                              args.idx_reposo)
    args.modelo.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "estado": {k: v.cpu() for k, v in modelo.state_dict().items()},
        "clases": clases,
        "media": media_t.cpu(), "desv": desv_t.cpu(),
        "hiper": HIPER,
        "version_rasgos": VERSION_RASGOS,
        "ventana_s": VENTANA_S, "pasos": PASOS,
        "dominante": args.dominante,
        "metricas": metricas,
        "fecha": datetime.now().isoformat(timespec="seconds"),
    }, args.modelo)
    print(f"Modelo guardado en {args.modelo}  [{time.perf_counter() - t0:.0f} s]")


if __name__ == "__main__":
    main()
