"""Cues del worker para el banco de mezcla «Piso 2» (bancos/cues_banco_mezcla.py, dj-connect #1064).

El guion arma la caché con la que el banco del Mezclador mide un cambio de cues antes de
desplegarlo. Si toma otra rejilla que la app, o pisa cues que `worker-result` conserva, el banco
mide un cruce que nunca va a sonar así. Sin red, sin ffmpeg y sin audio de Germán: un tema
sintético de bombo y bajo, entregado por un cargador falso.
"""
import importlib.util
import json
import os
import sys

import numpy as np
import pytest

os.environ.setdefault("WORKER_API_URL", "http://prueba.invalid")
os.environ.setdefault("WORKER_SECRET", "prueba")
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
import worker  # noqa: E402

_spec = importlib.util.spec_from_file_location("cues_banco_mezcla", os.path.join(RAIZ, "bancos", "cues_banco_mezcla.py"))
cbm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cbm)

BPM = 124.0
ANCLA_MS = 250.0


def tema_sintetico(dur_s=96.0, sr=worker.SR):
    """Bombo en cada beat desde el ancla; bajo sostenido desde el compás 16."""
    y = np.zeros(int(dur_s * sr))
    beat = 60.0 / BPM
    t = np.arange(int(0.12 * sr)) / sr
    golpe = np.sin(2 * np.pi * 55 * t) * np.exp(-t * 30)
    k = 0
    while (ANCLA_MS / 1000 + k * beat) * sr + golpe.size < y.size:
        i = int((ANCLA_MS / 1000 + k * beat) * sr)
        y[i:i + golpe.size] += 0.8 * golpe
        k += 1
    desde = int((ANCLA_MS / 1000 + 16 * 4 * beat) * sr)
    tt = np.arange(y.size - desde) / sr
    y[desde:] += 0.3 * np.sin(2 * np.pi * 45 * tt)
    return y.astype(np.float32), sr


def cargador(llamadas):
    def cargar(_worker, ruta):
        llamadas.append(os.path.basename(ruta))
        return tema_sintetico()
    return cargar


def fila(id_, **kw):
    base = {"id": id_, "position": 0, "bpm": 124, "bpm_fine": 0.0, "first_beat_offset_ms": ANCLA_MS,
            "cue_source": "structure_v1", "cue_points": [{"number": 0, "positionMs": 0}]}
    base.update(kw)
    return base


def cache(tmp_path, filas, con_audio=True):
    d = tmp_path / "entrada" / "0a8b6bfd-8250-4dbc-88da-07c553b66f80"
    (d / "audio").mkdir(parents=True)
    (d / "filas.json").write_text(json.dumps(filas))
    (d / "pares.json").write_text(json.dumps([[filas[i]["id"], filas[i + 1]["id"]] for i in range(len(filas) - 1)]))
    if con_audio:
        for f in filas:
            (d / "audio" / f"{f['id']}.mp3").write_bytes(b"no se decodifica: lo entrega el cargador falso")
    return d


# ── Rejilla: la misma que resolveGrid de la app ──────────────────────────────

def test_rejilla_suma_bpm_fine():
    assert cbm.rejilla_de_fila(fila("a", bpm=124, bpm_fine=-0.25)) == (123.75, ANCLA_MS)


def test_rejilla_prefiere_offset_sobre_detectado():
    f = fila("a", first_beat_offset_ms=300, first_beat_detected_ms=40)
    assert cbm.rejilla_de_fila(f) == (124.0, 300.0)


def test_rejilla_usa_detectado_si_no_hay_offset():
    f = fila("a", first_beat_offset_ms=None, first_beat_detected_ms=40)
    assert cbm.rejilla_de_fila(f) == (124.0, 40.0)


@pytest.mark.parametrize("cambios", [
    {"bpm": None}, {"bpm": "x"}, {"bpm": 20}, {"bpm": 260},
    {"first_beat_offset_ms": None, "first_beat_detected_ms": None},
])
def test_rejilla_sin_bpm_o_sin_ancla(cambios):
    assert cbm.rejilla_de_fila(fila("a", **cambios)) == (None, None)


def test_ancla_en_cero_es_valida():
    assert cbm.rejilla_de_fila(fila("a", first_beat_offset_ms=0)) == (124.0, 0.0)


# ── decidir_cues: espejo de decidirCues de worker-result ─────────────────────

ESTRUCTURA = [{"number": 0, "positionMs": 0, "energy": 5, "confidence": 0.9}]
GRILLA = [{"number": 0, "positionMs": 0, "origen": "grilla"}]
TIEMPO = [{"number": 0, "positionMs": 0, "origen": "tiempo"}]


@pytest.mark.parametrize("origen", sorted(cbm.INTOCABLES))
def test_intocables_se_conservan(origen):
    assert cbm.decidir_cues(ESTRUCTURA, fila("a", cue_source=origen)) is None


def test_sin_cues_nuevos_se_conservan():
    assert cbm.decidir_cues([], fila("a")) is None


def test_estructura_reemplaza():
    assert cbm.decidir_cues(ESTRUCTURA, fila("a", cue_source="grilla_v1")) == (ESTRUCTURA, "structure_v1")


def test_respaldo_no_pisa_estructura():
    assert cbm.decidir_cues(GRILLA, fila("a", cue_source="structure_v1")) is None
    assert cbm.decidir_cues(TIEMPO, fila("a", cue_source="grilla_v1")) is None


def test_respaldo_pisa_respaldo_peor_o_igual():
    assert cbm.decidir_cues(GRILLA, fila("a", cue_source="tiempo_v1")) == (GRILLA, "grilla_v1")
    assert cbm.decidir_cues(GRILLA, fila("a", cue_source="grilla_v1")) == (GRILLA, "grilla_v1")


def test_respaldo_no_pisa_origen_desconocido():
    # Rango infinito, como `RANGO[origenPrevio] ?? Infinity` en TS.
    assert cbm.decidir_cues(GRILLA, fila("a", cue_source="rekordbox")) is None


def test_respaldo_entra_si_no_habia_cues():
    assert cbm.decidir_cues(GRILLA, fila("a", cue_source="structure_v1", cue_points=[])) == (GRILLA, "grilla_v1")
    assert cbm.decidir_cues(GRILLA, fila("a", cue_source=None)) == (GRILLA, "grilla_v1")


def test_sin_energia_es_computed_v3():
    assert cbm.origen_de_cues([{"number": 0, "positionMs": 0}]) == "computed_v3"


# ── preparar: la caché que lee el banco ──────────────────────────────────────

def test_preparar_recalcula_en_la_rejilla_de_la_fila(tmp_path):
    filas = [fila("aaaaaaaa-1", position=1), fila("bbbbbbbb-2", position=2, bpm_fine=0.5)]
    entrada = cache(tmp_path, filas)
    llamadas = []
    resumen = cbm.preparar(str(entrada), str(tmp_path / "salida"), worker, cargar=cargador(llamadas), log=lambda s: None)
    assert [r["recalculado"] for r in resumen] == [True, True]
    assert llamadas == ["aaaaaaaa-1.mp3", "bbbbbbbb-2.mp3"]

    destino = tmp_path / "salida" / entrada.name
    nuevas = json.loads((destino / "filas.json").read_text())
    esperados = cbm.cues_del_worker(worker, *tema_sintetico(), BPM, ANCLA_MS)
    assert nuevas[0]["cue_points"] == esperados
    assert nuevas[0]["cue_source"] == cbm.origen_de_cues(esperados)
    # Cada cue en la rejilla de la fila (beat de 124 + 0 desde el ancla de 250 ms).
    beat = 60000.0 / BPM
    for c in esperados:
        assert abs((c["positionMs"] - ANCLA_MS) / beat - round((c["positionMs"] - ANCLA_MS) / beat)) < 0.02
    # El resto de la fila (rejilla, rutas, orden) no se toca.
    for antes, despues in zip(filas, nuevas):
        assert {k: v for k, v in antes.items() if k not in ("cue_points", "cue_source")} == \
               {k: v for k, v in despues.items() if k not in ("cue_points", "cue_source")}


def test_preparar_copia_pares_y_enlaza_audio(tmp_path):
    entrada = cache(tmp_path, [fila("aaaaaaaa-1"), fila("bbbbbbbb-2")])
    cbm.preparar(str(entrada), str(tmp_path / "salida"), worker, cargar=cargador([]), log=lambda s: None)
    destino = tmp_path / "salida" / entrada.name
    assert (destino / "pares.json").read_text() == (entrada / "pares.json").read_text()
    assert os.path.islink(destino / "audio")
    assert os.path.realpath(destino / "audio") == os.path.realpath(entrada / "audio")
    # Se puede volver a correr sobre la misma salida (otra versión del worker, misma base no).
    cbm.preparar(str(entrada), str(tmp_path / "salida"), worker, cargar=cargador([]), log=lambda s: None)


def test_preparar_no_carga_audio_si_no_hace_falta(tmp_path):
    filas = [
        fila("aaaaaaaa-1", cue_source="mixedinkey", cue_points=[{"number": 0, "positionMs": 7}]),
        fila("bbbbbbbb-2", bpm=None),
        fila("cccccccc-3"),
    ]
    entrada = cache(tmp_path, filas, con_audio=False)
    llamadas = []
    resumen = cbm.preparar(str(entrada), str(tmp_path / "salida"), worker, cargar=cargador(llamadas), log=lambda s: None)
    assert llamadas == []
    assert [r["motivo"] for r in resumen] == ["intocable (mixedinkey)", "sin rejilla", "sin audio"]
    nuevas = json.loads((tmp_path / "salida" / entrada.name / "filas.json").read_text())
    assert nuevas == filas


def test_preparar_conserva_lo_que_worker_result_no_pisa(tmp_path, monkeypatch):
    previos = [{"number": 0, "positionMs": 0, "energy": 5, "confidence": 0.9}]
    entrada = cache(tmp_path, [fila("aaaaaaaa-1", cue_points=previos)])
    monkeypatch.setattr(worker, "detect_cues", lambda *a: None)
    monkeypatch.setattr(worker, "cues_respaldo", lambda *a: [{"number": 0, "positionMs": 0, "origen": "grilla"}])
    resumen = cbm.preparar(str(entrada), str(tmp_path / "salida"), worker, cargar=cargador([]), log=lambda s: None)
    assert resumen[0]["motivo"] == "worker-result los conserva"
    nuevas = json.loads((tmp_path / "salida" / entrada.name / "filas.json").read_text())
    assert nuevas[0]["cue_points"] == previos


@pytest.mark.parametrize("donde", ["misma", "dentro"])
def test_preparar_no_escribe_sobre_la_cache_original(tmp_path, donde):
    entrada = cache(tmp_path, [fila("aaaaaaaa-1")])
    salida = entrada.parent if donde == "misma" else entrada / "otra"
    original = (entrada / "filas.json").read_text()
    with pytest.raises(SystemExit):
        cbm.preparar(str(entrada), str(salida), worker, cargar=cargador([]), log=lambda s: None)
    assert (entrada / "filas.json").read_text() == original


# ── cues_del_worker con la firma de 7.6.24 y con la de 7.6.25+ ───────────────

def test_cuantizar_sin_inicio_ms_como_7_6_24(monkeypatch):
    vistos = {}

    def cuantizar_viejo(cues, bpm_grid, fb, dur_ms, mix=None):
        vistos["args"] = (bpm_grid, fb)
        return cues

    monkeypatch.setattr(worker, "cuantizar_cues", cuantizar_viejo)
    y, sr = tema_sintetico()
    cbm.cues_del_worker(worker, y, sr, BPM, ANCLA_MS)
    assert vistos["args"] == (BPM, ANCLA_MS)


def test_cuantizar_con_inicio_ms_como_7_6_25(monkeypatch):
    vistos = {}

    def cuantizar_nuevo(cues, bpm_grid, fb, dur_ms, mix=None, inicio_ms=None):
        vistos["inicio"] = inicio_ms
        return cues

    monkeypatch.setattr(worker, "cuantizar_cues", cuantizar_nuevo)
    monkeypatch.setattr(worker, "inicio_audible_ms", lambda y, dur: 123.0, raising=False)
    y, sr = tema_sintetico()
    cbm.cues_del_worker(worker, y, sr, BPM, ANCLA_MS)
    assert vistos["inicio"] == 123.0


def test_sin_cues_ni_respaldo_devuelve_lista_vacia(monkeypatch):
    monkeypatch.setattr(worker, "detect_cues", lambda *a: None)
    monkeypatch.setattr(worker, "cues_respaldo", lambda *a: [])
    assert cbm.cues_del_worker(worker, *tema_sintetico(), BPM, ANCLA_MS) == []


def test_cargar_worker_falla_claro_sin_worker_py(tmp_path):
    with pytest.raises(SystemExit, match="no hay worker.py"):
        cbm.cargar_worker(str(tmp_path))
