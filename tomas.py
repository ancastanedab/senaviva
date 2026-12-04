r"""Revisar y borrar tomas de datos\capturas.csv.

  .\.venv\Scripts\python.exe tomas.py                  resumen por etiqueta
  .\.venv\Scripts\python.exe tomas.py --etiqueta E     lista las tomas de E (id, hora, cuadros, mano, persona)
  .\.venv\Scripts\python.exe tomas.py --borrar ID ...  borra esas tomas (antes copia el CSV a capturas.bak.csv)
  .\.venv\Scripts\python.exe tomas.py --etiquetar W ID ...  cambia la etiqueta de esas tomas (también respalda)

El id empieza con la fecha y hora de la toma (AAAAMMDD-HHMMSS), así se reconoce cuál salió mal.
"""

import argparse
import csv
import shutil
import unicodedata
from collections import Counter, defaultdict

import capturar

RUTA_CSV = capturar.RUTA_CSV


def leer():
    if not RUTA_CSV.exists():
        raise SystemExit(f"No existe {RUTA_CSV}.")
    with RUTA_CSV.open(encoding="utf-8", newline="") as f:
        lector = csv.reader(f)
        cabecera = next(lector)
        return cabecera, list(lector)


def main():
    global RUTA_CSV
    ap = argparse.ArgumentParser(description="Revisar y borrar tomas.")
    ap.add_argument("--secuencias", action="store_true", help="trabajar sobre datos\\secuencias.csv")
    ap.add_argument("--etiqueta")
    grupo = ap.add_mutually_exclusive_group()
    grupo.add_argument("--borrar", nargs="+", metavar="ID")
    grupo.add_argument("--etiquetar", nargs="+", metavar=("ETIQUETA", "ID"),
                       help="cambia la etiqueta de esas tomas: --etiquetar W ID1 ID2 ...")
    args = ap.parse_args()
    if args.secuencias:
        RUTA_CSV = capturar.RUTA_CSV_SECUENCIAS

    cabecera, filas = leer()
    i_toma, i_pers, i_et, i_mano = (cabecera.index(c) for c in ("toma", "persona", "etiqueta", "mano"))

    if args.borrar or args.etiquetar:
        ids = set(args.borrar or args.etiquetar[1:])
        if not ids:
            raise SystemExit("Faltan los id de las tomas.")
        existentes = {r[i_toma] for r in filas}
        faltan = ids - existentes
        if faltan:
            print(f"No existen: {' '.join(sorted(faltan))}")
        ids &= existentes
        if not ids:
            return
        respaldo = RUTA_CSV.with_name(RUTA_CSV.stem + ".bak.csv")
        shutil.copy2(RUTA_CSV, respaldo)
        if args.borrar:
            quedan = [r for r in filas if r[i_toma] not in ids]
            resumen = f"Borradas {len(ids)} tomas ({len(filas) - len(quedan)} cuadros)"
        else:
            nueva = unicodedata.normalize("NFC", args.etiquetar[0])
            quedan = filas
            for r in quedan:
                if r[i_toma] in ids:
                    r[i_et] = nueva
            resumen = f"{len(ids)} tomas ahora tienen la etiqueta {nueva}"
        temporal = RUTA_CSV.with_suffix(".tmp")
        with temporal.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(cabecera)
            w.writerows(quedan)
        temporal.replace(RUTA_CSV)
        print(f"{resumen}. Respaldo: {respaldo}")
        return

    tomas = defaultdict(lambda: {"n": 0})
    for r in filas:
        t = tomas[r[i_toma]]
        t["n"] += 1
        t.update(etiqueta=r[i_et], mano=r[i_mano], persona=r[i_pers])

    if args.etiqueta:
        e = unicodedata.normalize("NFC", args.etiqueta)
        sel = sorted((tid, t) for tid, t in tomas.items() if t["etiqueta"] == e)
        if not sel:
            print(f"No hay tomas de {e}.")
        for tid, t in sel:
            hora = f"{tid[9:11]}:{tid[11:13]}:{tid[13:15]}"
            print(f"  {tid}   {tid[6:8]}/{tid[4:6]} {hora}   {t['n']:3d} cuadros   "
                  f"{t['mano']:<5}  {t['persona']}")
        return

    conteo = Counter(t["etiqueta"] for t in tomas.values())
    print(f"{len(tomas)} tomas · {len(filas)} cuadros")
    for e, n in sorted(conteo.items()):
        print(f"  {e:>5}: {n}")


if __name__ == "__main__":
    main()
