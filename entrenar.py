r"""Entrena el clasificador de letras estáticas (MLP de scikit-learn).

Uso:  .\.venv\Scripts\python.exe entrenar.py [--aumentos 4] [--rot 15] [--ruido 0.02]

- Lee datos\capturas.csv y usa solo las etiquetas activas de etiquetas.txt.
- Normaliza con comun.normalizar_lote (la misma que usa el intérprete).
- Evalúa con validación cruzada SEPARANDO POR TOMA (StratifiedGroupKFold): los cuadros de una
  misma toma nunca quedan a la vez en entrenamiento y prueba. Si hay 2+ personas, además
  evalúa dejando una persona fuera.
- El aumento (rotación en el plano de la imagen + ruido) se aplica solo al entrenamiento.
- Muestra las letras que más se confunden y guarda la matriz en resultados\matriz_confusion.png.
- Entrena el modelo final con todo y lo guarda en modelos\clasificador_estatico.joblib.
"""

from __future__ import annotations

import argparse
import csv
import time
import unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from comun import RAIZ, VERSION_NORMALIZACION, leer_etiquetas, normalizar_lote

RUTA_CSV = RAIZ / "datos" / "capturas.csv"
RUTA_MODELO = RAIZ / "modelos" / "clasificador_estatico.joblib"
DIR_RESULTADOS = RAIZ / "resultados"
COLS_PUNTOS = [f"{eje}{i}" for i in range(21) for eje in "xyz"]


# ---------------------------------------------------------------- datos

def cargar(ruta: Path, etiquetas: list[str]):
    activas = set(etiquetas)
    filas, ignoradas = [], Counter()
    with ruta.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            e = unicodedata.normalize("NFC", r["etiqueta"])
            if e in activas:
                r["etiqueta"] = e
                filas.append(r)
            else:
                ignoradas[e] += 1
    if ignoradas:
        print(f"Ignoradas (no activas en etiquetas.txt): {dict(ignoradas)}")
    if not filas:
        raise SystemExit("No hay cuadros de etiquetas activas en el CSV.")

    crudos = np.array([[float(r[c]) for c in COLS_PUNTOS] for r in filas]).reshape(-1, 21, 3)
    ancho = np.array([float(r["ancho"]) for r in filas])
    alto = np.array([float(r["alto"]) for r in filas])
    px = crudos * np.stack([ancho, alto, ancho], axis=1)[:, None, :]
    izquierda = np.array([r["mano"] == "Left" for r in filas])

    X = normalizar_lote(px, izquierda)
    y = np.array([r["etiqueta"] for r in filas], dtype=object)
    tomas = np.array([r["toma"] for r in filas], dtype=object)
    personas = np.array([r["persona"] for r in filas], dtype=object)
    manos = np.where(izquierda, "Left", "Right")
    return X, y, tomas, personas, manos


def aumentar(X, y, n, rot_grados, ruido, rng):
    """Agrega n copias de cada muestra con rotación aleatoria en el plano x-y
    (±rot_grados alrededor de la muñeca) y ruido gaussiano (en unidades de palma)."""
    if n <= 0:
        return X, y
    P = X.reshape(-1, 21, 3)
    xs, ys = [X], [y]
    for _ in range(n):
        th = np.deg2rad(rng.uniform(-rot_grados, rot_grados, len(P)))[:, None]
        c, s = np.cos(th), np.sin(th)
        Q = P.copy()
        Q[:, :, 0] = c * P[:, :, 0] - s * P[:, :, 1]
        Q[:, :, 1] = s * P[:, :, 0] + c * P[:, :, 1]
        Q += rng.normal(0.0, ruido, Q.shape)
        Q[:, 0, :] = 0.0  # la muñeca sigue siendo el origen
        xs.append(Q.reshape(len(Q), -1))
        ys.append(y)
    return np.vstack(xs), np.concatenate(ys)


def crear_modelo(semilla: int):
    return make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-3, max_iter=400,
                      early_stopping=True, n_iter_no_change=15, random_state=semilla),
    )


# ---------------------------------------------------------------- evaluación

def validar(X, y, grupos_split, splitter, args, rng, y_estrat=None):
    pred = np.empty(len(y), dtype=object)
    for i, (tr, te) in enumerate(splitter.split(X, y if y_estrat is None else y_estrat, grupos_split)):
        Xa, ya = aumentar(X[tr], y[tr], args.aumentos, args.rot, args.ruido, rng)
        m = crear_modelo(args.semilla + i)
        m.fit(Xa, ya)
        pred[te] = m.predict(X[te])
    return pred


def voto_por_toma(y, pred, tomas):
    """Exactitud si cada toma se decide por mayoría de sus cuadros (parecido al suavizado en vivo)."""
    aciertos, total = 0, 0
    for t in np.unique(tomas):
        sel = tomas == t
        mayoria = Counter(pred[sel]).most_common(1)[0][0]
        aciertos += mayoria == y[sel][0]
        total += 1
    return aciertos / total


def reportar_confusiones(y, pred, clases, top=10, unidad="cuadros"):
    cm = confusion_matrix(y, pred, labels=clases)
    pares = []
    for i, real in enumerate(clases):
        tot = cm[i].sum()
        for j, predicha in enumerate(clases):
            if i != j and cm[i, j]:
                pares.append((cm[i, j] / tot, cm[i, j], real, predicha))
    pares.sort(reverse=True)
    print(f"\nLetras que más se confunden (real → predicha):")
    if not pares:
        print("  ninguna 🎉")
    for frac, n, real, predicha in pares[:top]:
        print(f"  {real:>4} → {predicha:<4}  {n:5d} {unidad}  ({frac:6.1%} de los {unidad} de {real})")
    return cm


def guardar_matriz(cm, clases, ruta: Path, titulo: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    lado = max(6, 0.42 * len(clases))
    fig, ax = plt.subplots(figsize=(lado + 1.5, lado))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(clases)), clases, rotation=90)
    ax.set_yticks(range(len(clases)), clases)
    ax.set_xlabel("Predicha")
    ax.set_ylabel("Real")
    ax.set_title(titulo)
    for i in range(len(clases)):
        for j in range(len(clases)):
            if cmn[i, j] >= 0.05:
                ax.text(j, i, f"{cmn[i, j]:.0%}".replace("%", ""), ha="center", va="center",
                        fontsize=7, color="white" if cmn[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="Entrena el clasificador de letras estáticas.")
    ap.add_argument("--csv", type=Path, default=RUTA_CSV)
    ap.add_argument("--modelo", type=Path, default=RUTA_MODELO)
    ap.add_argument("--resultados", type=Path, default=DIR_RESULTADOS)
    ap.add_argument("--aumentos", type=int, default=4, help="copias aumentadas por cuadro (0 = sin aumento)")
    ap.add_argument("--rot", type=float, default=15.0, help="rotación máxima del aumento, en grados")
    ap.add_argument("--ruido", type=float, default=0.02, help="desv. estándar del ruido (unidades de palma)")
    ap.add_argument("--pliegues", type=int, default=5)
    ap.add_argument("--semilla", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.semilla)

    etiquetas = leer_etiquetas()
    if not args.csv.exists():
        raise SystemExit(f"No existe {args.csv}. Primero graba tomas con capturar.py.")
    X, y, tomas, personas, manos = cargar(args.csv, etiquetas)

    # ---- resumen de datos
    tomas_por_clase = {e: len(np.unique(tomas[y == e])) for e in etiquetas}
    sin_datos = [e for e, n in tomas_por_clase.items() if n == 0]
    clases = [e for e in etiquetas if tomas_por_clase[e] > 0]
    print(f"{len(y)} cuadros · {len(np.unique(tomas))} tomas · {len(clases)} clases · "
          f"personas: {sorted(set(personas))} · manos: {dict(Counter(manos.tolist()))}")
    print("Tomas por clase: " + "  ".join(f"{e}:{tomas_por_clase[e]}" for e in clases))
    if sin_datos:
        print(f"⚠ Sin datos (no entran al modelo): {' '.join(sin_datos)}")
    pocas = [e for e in clases if tomas_por_clase[e] < 5]
    if pocas:
        print(f"⚠ Menos de 5 tomas (evaluación poco fiable): {' '.join(pocas)}")

    # Separando por toma, una clase con 1 sola toma no se puede evaluar (no hay otra toma para probarla).
    # Se evalúa con las clases de 2+ tomas; el modelo final igual se entrena con todas.
    clases_eval = [e for e in clases if tomas_por_clase[e] >= 2]
    fuera = [e for e in clases if tomas_por_clase[e] < 2]
    if fuera:
        print(f"⚠ Con 1 sola toma (entran al modelo pero NO a la evaluación): {' '.join(fuera)}")
    if len(clases_eval) < 2:
        raise SystemExit("Para evaluar hacen falta al menos 2 clases con 2+ tomas cada una.")
    sel = np.isin(y, clases_eval)
    Xe, ye, te_ = X[sel], y[sel], tomas[sel]
    k = min(args.pliegues, min(tomas_por_clase[e] for e in clases_eval))

    # ---- evaluación separando por toma
    print(f"\nValidación cruzada separando por toma ({k} pliegues, aumento x{args.aumentos}, "
          f"{len(clases_eval)} clases)...")
    t = time.perf_counter()
    pred = validar(Xe, ye, te_, StratifiedGroupKFold(n_splits=k, shuffle=True,
                                                     random_state=args.semilla), args, rng)
    exact = accuracy_score(ye, pred)
    f1 = f1_score(ye, pred, average="macro")
    exact_toma = voto_por_toma(ye, pred, te_)
    print(f"  exactitud por cuadro: {exact:.2%} · F1 macro: {f1:.2%} · "
          f"exactitud por toma (mayoría): {exact_toma:.2%}   [{time.perf_counter() - t:.0f} s]")
    print("\n" + classification_report(ye, pred, labels=clases_eval, digits=3, zero_division=0))
    cm = reportar_confusiones(ye, pred, clases_eval)
    ruta_png = args.resultados / "matriz_confusion.png"
    guardar_matriz(cm, clases_eval, ruta_png, f"Separando por toma · exactitud {exact:.1%}")
    print(f"\nMatriz de confusión: {ruta_png}")

    metricas = {"exactitud_cuadro": exact, "f1_macro": f1, "exactitud_toma": exact_toma,
                "pliegues": k, "clases_evaluadas": clases_eval}

    # ---- evaluación dejando una persona fuera (si hay más de una)
    if len(set(personas)) >= 2:
        print("\nDejando una persona fuera (¿generaliza a alguien que no vio?):")
        pred_p = validar(X, y, personas, LeaveOneGroupOut(), args, rng)
        for p in sorted(set(personas)):
            sel = personas == p
            print(f"  probando con {p} (entrenado sin {p}): exactitud "
                  f"{accuracy_score(y[sel], pred_p[sel]):.2%} ({sel.sum()} cuadros)")
        metricas["exactitud_persona_fuera"] = accuracy_score(y, pred_p)

    # ---- modelo final con todos los datos
    print("\nEntrenando modelo final con todos los datos...")
    Xa, ya = aumentar(X, y, args.aumentos, args.rot, args.ruido, rng)
    modelo = crear_modelo(args.semilla)
    modelo.fit(Xa, ya)
    args.modelo.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "modelo": modelo,
        "etiquetas": [str(c) for c in modelo.classes_],
        "version_normalizacion": VERSION_NORMALIZACION,
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "metricas": metricas,
        "parametros": {k_: (str(v) if isinstance(v, Path) else v) for k_, v in vars(args).items()},
        "n_cuadros": int(len(y)),
        "n_tomas": int(len(np.unique(tomas))),
    }, args.modelo)
    print(f"Modelo guardado en {args.modelo}")


if __name__ == "__main__":
    main()
