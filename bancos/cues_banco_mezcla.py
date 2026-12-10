"""Cues del worker para el banco de mezcla «Piso 2» (dj-connect #1064, paso 3).

El banco de mezcla del Mezclador (dj-connect `tools/mezcla-banco`, rama `test/mezcla-banco-fase0`)
renderiza los 31 cruces de la lista con los `cue_points` que trae de la base. Para medir un cambio
de cues ANTES de desplegarlo (p. ej. #69, cue B en la entrada del bajo), este guion recalcula los
cues de cada fila con el worker de una copia del repo y deja una caché paralela que el banco lee
con `MEZCLA_BANCO_CACHE`. El audio no se copia: `audio/` es un enlace a la caché original.

Solo cambian los cues. La rejilla es la que ya tiene la fila, la misma que usa la app
(`resolveGrid` de dj-connect): BPM = `bpm + bpm_fine`; ancla = `first_beat_offset_ms` y, si no hay,
`first_beat_detected_ms`. Los cues se calculan como en `analyze()`: `detect_cues` o el plan B,
y `cuantizar_cues`. Se conservan los cues que `worker-result` no pisa (`decidirCues`):
`manual`, `plan_generacion`, `heredada` y `mixedinkey`, y un respaldo no reemplaza cues mejores.

Solo lee la caché de entrada: no escribe en la base ni sube nada.

Uso (de día, después de `npm run mezcla:banco:bajar` en dj-connect):
  python bancos/cues_banco_mezcla.py --entrada ~/.cache/dj-connect/mezcla-banco/<lista> \\
      --salida <base nueva> [--worker <otra copia del repo de workers>]
  MEZCLA_BANCO_CACHE=<base nueva> npm run mezcla:banco -- --salida /tmp/banco-<version>

Antes y después de #69: una corrida con `main` (lo que hay en producción) y otra con la rama
de #69 (`--worker`), cada una a su base, y el banco una vez por base.
"""
import argparse
import importlib.util
import inspect
import json
import os
import subprocess
import sys

os.environ.setdefault("WORKER_API_URL", "http://banco.invalid")
os.environ.setdefault("WORKER_SECRET", "banco")
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Espejo de dj-connect `supabase/functions/_shared/cuesOrigen.ts`.
INTOCABLES = {"manual", "plan_generacion", "heredada", "mixedinkey"}
RESPALDO = {"tiempo_v1", "grilla_v1"}
RANGO = {"tiempo_v1": 0, "grilla_v1": 1, "computed_v3": 2, "structure_v1": 3}


def cargar_worker(carpeta):
    """El módulo `worker` de esa copia del repo (con sus vecinos, p. ej. grid_detect)."""
    carpeta = os.path.abspath(carpeta)
    ruta = os.path.join(carpeta, "worker.py")
    if not os.path.exists(ruta):
        raise SystemExit(f"no hay worker.py en {carpeta}")
    sys.path.insert(0, carpeta)
    spec = importlib.util.spec_from_file_location("worker", ruta)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["worker"] = mod
    spec.loader.exec_module(mod)
    return mod


def rejilla_de_fila(fila):
    """(bpm de motor, ancla en ms) como `resolveGrid`, o (None, None) si no hay BPM o ancla."""
    try:
        bpm = float(fila.get("bpm")) + float(fila.get("bpm_fine") or 0)
    except (TypeError, ValueError):
        return None, None
    if not 40 < bpm < 240:
        return None, None
    for col in ("first_beat_offset_ms", "first_beat_detected_ms"):
        if fila.get(col) is not None:
            return bpm, float(fila[col])
    return None, None


def origen_de_cues(cues):
    """`origenDeCues` sin el respaldo de texto: el banco solo necesita el rango."""
    if cues and all(c.get("origen") == "tiempo" for c in cues):
        return "tiempo_v1"
    if cues and all(c.get("origen") == "grilla" for c in cues):
        return "grilla_v1"
    if cues and all(c.get("energy") is not None and c.get("confidence") is not None for c in cues):
        return "structure_v1"
    return "computed_v3"


def decidir_cues(nuevos, fila):
    """(cues, origen) que guardaría `worker-result`, o None si se conservan los de la fila."""
    previo = fila.get("cue_source")
    if previo in INTOCABLES or not nuevos:
        return None
    origen = origen_de_cues(nuevos)
    if origen in RESPALDO and fila.get("cue_points") and previo:
        if RANGO.get(previo, float("inf")) > RANGO[origen]:
            return None
    return nuevos, origen


def cues_del_worker(worker, y, sr, bpm, fb):
    """El tramo de `analyze()` que decide los cues, con la rejilla dada."""
    cues = worker.detect_cues(y, sr, bpm, fb) or worker.cues_respaldo(y, sr, bpm, fb)
    if not cues:
        return []
    dur_ms = len(y) / sr * 1000.0
    extra = {}
    # 7.6.25 (#68) suma el primer sonido para el cue A; 7.6.24 no lo recibe.
    if "inicio_ms" in inspect.signature(worker.cuantizar_cues).parameters:
        extra["inicio_ms"] = worker.inicio_audible_ms(y, dur_ms)
    return worker.cuantizar_cues(cues, bpm, fb, dur_ms, **extra)


def cargar_audio(worker, ruta):
    import librosa
    y, sr = librosa.load(ruta, sr=worker.SR, mono=True, duration=worker.MAX_DURATION)
    return y, sr


def preparar(entrada, salida, worker, cargar=cargar_audio, log=print, etiqueta="?"):
    """Escribe <salida>/<lista>/{filas,pares}.json con los cues recalculados y enlaza el audio.

    Devuelve un resumen por tema: id corto, si cambió y por qué no."""
    entrada = os.path.abspath(entrada.rstrip("/"))
    lista = os.path.basename(entrada)
    destino = os.path.join(os.path.abspath(salida), lista)
    if os.path.commonpath([destino, entrada]) in (destino, entrada):
        raise SystemExit("la salida no puede ser la misma caché ni contenerla: el banco leería cues mezclados")
    with open(os.path.join(entrada, "filas.json")) as f:
        filas = json.load(f)
    os.makedirs(destino, exist_ok=True)
    resumen = []
    for fila in filas:
        corto = str(fila["id"])[:8]
        bpm, fb = rejilla_de_fila(fila)
        ruta = os.path.join(entrada, "audio", f"{fila['id']}.mp3")
        if fila.get("cue_source") in INTOCABLES:
            motivo = f"intocable ({fila['cue_source']})"
        elif bpm is None:
            motivo = "sin rejilla"
        elif not os.path.exists(ruta):
            motivo = "sin audio"
        else:
            y, sr = cargar(worker, ruta)
            cambio = decidir_cues(cues_del_worker(worker, y, sr, bpm, fb), fila)
            if cambio is None:
                motivo = "worker-result los conserva"
            else:
                fila["cue_points"], fila["cue_source"] = cambio
                motivo = None
        resumen.append({"id": corto, "recalculado": motivo is None, "motivo": motivo})
        log(f"[cues] {corto}: {'recalculado' if motivo is None else motivo}")
    with open(os.path.join(destino, "filas.json"), "w") as f:
        json.dump(filas, f)
    with open(os.path.join(entrada, "pares.json")) as f, open(os.path.join(destino, "pares.json"), "w") as g:
        g.write(f.read())
    enlace = os.path.join(destino, "audio")
    if not os.path.lexists(enlace):
        os.symlink(os.path.join(entrada, "audio"), enlace)
    hechos = sum(r["recalculado"] for r in resumen)
    log(f"[cues] {hechos} de {len(resumen)} temas con cues del worker {etiqueta} → {destino}")
    return resumen


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--entrada", required=True, help="caché del banco de una lista (con filas.json, pares.json y audio/)")
    p.add_argument("--salida", required=True, help="base nueva para MEZCLA_BANCO_CACHE")
    p.add_argument("--worker", default=RAIZ, help="copia del repo de workers cuyo worker.py se usa (por defecto, esta)")
    a = p.parse_args(argv)
    r = subprocess.run(["git", "-C", a.worker, "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    preparar(a.entrada, a.salida, cargar_worker(a.worker), etiqueta=r.stdout.strip() or a.worker)


if __name__ == "__main__":
    main()
