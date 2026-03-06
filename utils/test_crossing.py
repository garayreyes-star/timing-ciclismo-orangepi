"""Tests unitarios para DetectorCruce."""

import time
from utils.db_manager import DBManager
from utils.crossing import DetectorCruce, LINEA_META_Y, TOLERANCIA, COOLDOWN_NS

DB_PATH = "/tmp/test_crossing.db"


def _detector():
    db = DBManager(DB_PATH)
    return DetectorCruce(db), db


def test_cruce_normal():
    """NORTE → BANDA → SUR dispara exactamente 1 cruce."""
    det, db = _detector()

    assert not det.detectar_cruce(1, LINEA_META_Y - 20, True)   # NORTE
    assert not det.detectar_cruce(1, LINEA_META_Y - 20, True)   # NORTE (sigue)
    assert     det.detectar_cruce(1, LINEA_META_Y,      True)   # BANDA → dispara
    assert not det.detectar_cruce(1, LINEA_META_Y + 1,  True)   # BANDA (cooldown)
    assert not det.detectar_cruce(1, LINEA_META_Y + 20, True)   # SUR    (cooldown)

    assert db.total_cruces() == 1
    db.close()
    print("PASS: cruce_normal")


def test_sin_cruce_sur_norte():
    """Dirección inversa SUR → NORTE no debe registrar cruce."""
    det, db = _detector()

    assert not det.detectar_cruce(2, LINEA_META_Y + 30, True)   # SUR
    assert not det.detectar_cruce(2, LINEA_META_Y,      True)   # BANDA desde SUR
    assert not det.detectar_cruce(2, LINEA_META_Y - 30, True)   # NORTE — no es meta

    assert db.total_cruces() == 0
    db.close()
    print("PASS: sin_cruce_sur_norte")


def test_jitter_no_duplica():
    """Jitter en la banda (N→B→N→B→S) solo debe producir 1 cruce."""
    det, db = _detector()

    det.detectar_cruce(3, LINEA_META_Y - 10, True)   # NORTE
    det.detectar_cruce(3, LINEA_META_Y,      True)   # BANDA → dispara (1)
    det.detectar_cruce(3, LINEA_META_Y - 2,  True)   # NORTE (jitter)
    det.detectar_cruce(3, LINEA_META_Y + 1,  True)   # BANDA  → cooldown activo
    det.detectar_cruce(3, LINEA_META_Y + 10, True)   # SUR    → cooldown activo

    assert db.total_cruces() == 1
    db.close()
    print("PASS: jitter_no_duplica")


def test_tracks_independientes():
    """Dos corredores distintos se registran de forma independiente."""
    det, db = _detector()

    # Track 4 cruza
    det.detectar_cruce(4, LINEA_META_Y - 10, True,  dorsal="10")
    det.detectar_cruce(4, LINEA_META_Y,      True,  dorsal="10")

    # Track 5 cruza
    det.detectar_cruce(5, LINEA_META_Y - 10, False, dorsal="22")
    det.detectar_cruce(5, LINEA_META_Y,      False, dorsal="22")

    assert db.total_cruces() == 2
    assert db.sin_casco() == 1
    db.close()
    print("PASS: tracks_independientes")


def test_cooldown_ns():
    """Tras el cooldown el mismo track puede registrar un segundo cruce."""
    det, db = _detector()

    det.detectar_cruce(6, LINEA_META_Y - 10, True)
    det.detectar_cruce(6, LINEA_META_Y,      True)   # cruce 1

    # Forzar expiración de cooldown manipulando el estado interno
    from utils.crossing import Zona
    estado = det._tracks[6]
    estado.ultimo_cruce_ns -= COOLDOWN_NS + 1
    estado.zona_previa      = Zona.NORTE   # el corredor vuelve a estar al norte
    estado.en_banda         = False        # sale de la banda antes del segundo cruce

    det.detectar_cruce(6, LINEA_META_Y - 10, True)   # NORTE — fuera de banda
    det.detectar_cruce(6, LINEA_META_Y,      True)   # cruce 2 (cooldown expirado)

    assert db.total_cruces() == 2
    db.close()
    print("PASS: cooldown_ns")


def test_precision_timestamp_ms():
    """El timestamp registrado tiene resolución de milisegundos."""
    det, db = _detector()

    det.detectar_cruce(7, LINEA_META_Y - 10, True, dorsal="99")
    det.detectar_cruce(7, LINEA_META_Y,     True, dorsal="99")

    rows = db.obtener_cruces()
    assert len(rows) == 1
    ts: str = rows[0]["tiempo_cruce"]                   # "2025-06-01T10:23:45.123"
    partes = ts.split(".")
    assert len(partes) == 2 and len(partes[1]) == 3,    f"Formato inesperado: {ts}"
    db.close()
    print(f"PASS: precision_timestamp_ms  ts={ts}")


if __name__ == "__main__":
    import os, pathlib
    pathlib.Path(DB_PATH).unlink(missing_ok=True)

    test_cruce_normal();           pathlib.Path(DB_PATH).unlink(missing_ok=True)
    test_sin_cruce_sur_norte();    pathlib.Path(DB_PATH).unlink(missing_ok=True)
    test_jitter_no_duplica();      pathlib.Path(DB_PATH).unlink(missing_ok=True)
    test_tracks_independientes();  pathlib.Path(DB_PATH).unlink(missing_ok=True)
    test_cooldown_ns();            pathlib.Path(DB_PATH).unlink(missing_ok=True)
    test_precision_timestamp_ms(); pathlib.Path(DB_PATH).unlink(missing_ok=True)

    print("\nTodos los tests pasaron.")
