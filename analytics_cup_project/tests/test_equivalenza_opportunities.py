"""Equivalenza: exit_opportunities della submission dà la tabella della tesi (plans/02, modulo 3).

Confronta, su tutte le 20 partite, step_out_or_hold.opportunities.exit_opportunities con
reports/situazioni_rilascio.csv (113.220 coppie difensore × passaggio), colonna per colonna.
Richiede le partite nella cache della submission (la prima volta circa 2 GB).

Uso: pytest tests/test_equivalenza_opportunities.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "submission" / "src"))
from step_out_or_hold.data import load_match, match_ids  # noqa: E402
from step_out_or_hold.opportunities import exit_opportunities  # noqa: E402

NOMI = {"difensore": "defender_id", "squadra_difesa": "defending_team_id", "osservato": "detected",
        "bx": "target_x", "by": "target_y", "px": "passer_x", "py": "passer_y", "rx": "receiver_x",
        "ry": "receiver_y", "rvx": "receiver_vx", "rvy": "receiver_vy", "r_osservato": "receiver_detected",
        "volo": "flight_time", "direct": "first_time", "esce": "exits", "rilascio": "release_frame",
        "ricezione": "reception_frame", "fine_possesso": "possession_end_frame",
        "uscita_inizio": "exit_start_frame", "uscita_tipo": "exit_type", "tau": "arrival_time",
        "dist_bersaglio": "distance_to_target", "esce_volo": "exits_in_flight"}
CHIAVE = ["match_id", "event_id", "defender_id"]


@pytest.fixture(scope="module")
def coppie():
    nuovo = pd.concat([exit_opportunities(load_match(m)) for m in match_ids()], ignore_index=True)
    vecchio = pd.read_csv(ROOT / "reports" / "situazioni_rilascio.csv").rename(columns=NOMI)
    return nuovo.sort_values(CHIAVE).reset_index(drop=True), vecchio.sort_values(CHIAVE).reset_index(drop=True)


def test_stesse_coppie(coppie):
    nuovo, vecchio = coppie
    assert len(nuovo) == len(vecchio) == 113_220
    pd.testing.assert_frame_equal(nuovo[CHIAVE], vecchio[CHIAVE], check_dtype=False)


@pytest.mark.parametrize("col", [c for c in NOMI.values() if c not in ("defender_id",)] + ["x", "y", "vx", "vy"])
def test_stessa_colonna(coppie, col):
    nuovo, vecchio = coppie
    a, b = nuovo[col], vecchio[col]
    if a.dtype == object or b.dtype == object:
        assert (a.fillna("-").astype(str) == b.fillna("-").astype(str)).all(), col
    else:
        np.testing.assert_allclose(a.astype(float), b.astype(float), rtol=0, atol=1e-9, equal_nan=True, err_msg=col)


# --- tabella per situazione -----------------------------------------------------------

from step_out_or_hold.opportunities import calibrate_threshold, situations  # noqa: E402

NOMI_S = {"squadra_difesa": "defending_team_id", "squadra_attacco": "attacking_team_id", "nuova_sotto": "new_below",
          "altra_uscita": "other_exit", "nuova_sopra": "new_above", "tau_min": "fastest_arrival_time",
          "n_sotto": "n_could", "bx": "target_x", "by": "target_y", "px": "passer_x", "py": "passer_y",
          "rx": "receiver_x", "ry": "receiver_y", "rvx": "receiver_vx", "rvy": "receiver_vy",
          "ricevitore_osservato": "receiver_detected", "volo": "flight_time",
          "difensori_osservati": "share_defenders_detected", "sotto_tutti_osservati": "candidates_all_detected",
          "gruppo": "group", "profondita": "depth", "distanza_dal_centro": "distance_from_centre",
          "lunghezza_passaggio": "pass_length", "ric_velocita": "receiver_speed",
          "ric_verso_la_palla": "receiver_towards_ball", "ric_verso_la_porta": "receiver_towards_goal",
          "ric_distanza_dal_punto": "receiver_distance_to_target", "fase": "phase",
          "stato_difesa": "defending_game_state", "tipo_ricevitore": "receiver_type", "tipo_corridoio": "corridor",
          "tipo_fase": "build_up"}
VALORI = {"group": {"esce": "step out", "tiene": "hold", "mista": "mixed", "fuori": "excluded"},
          "defending_game_state": {"svantaggio": "behind", "vantaggio": "ahead", "pari": "level"},
          "receiver_type": {"arretra": "retreating", "fermo": "static", "avanza": "advancing"},
          "corridor": {"fascia": "wide", "dentro": "central"},
          "build_up": {"costruzione bassa": True, "altre fasi": False},
          "phase": {"altra": "other", "create": "create", "finish": "finish", "build_up": "build_up"}}


@pytest.fixture(scope="module")
def tabelle(coppie):
    nuovo, _ = coppie
    vecchio = pd.read_csv(ROOT / "reports" / "tabella_situazioni.csv").rename(columns=NOMI_S)
    for c, m in VALORI.items():
        vecchio[c] = vecchio[c].map(m)
    return situations(nuovo).sort_values(["match_id", "event_id"]).reset_index(drop=True), \
        vecchio.sort_values(["match_id", "event_id"]).reset_index(drop=True)


def test_stessa_soglia(coppie):
    sys.path.insert(0, str(ROOT / "scripts"))
    import tabella_situazioni as ts
    vecchia = ts.soglia_tau(pd.read_csv(ts.SITUAZIONI))
    assert calibrate_threshold(coppie[0]) == pytest.approx(vecchia, abs=1e-12)
    assert round(vecchia, 2) == 2.18


def test_stessi_gruppi(tabelle):
    nuovo, vecchio = tabelle
    assert nuovo.group.value_counts().to_dict() == {"hold": 3490, "excluded": 3000, "step out": 1893, "mixed": 192}
    pd.testing.assert_frame_equal(nuovo[["match_id", "event_id", "group"]], vecchio[["match_id", "event_id", "group"]],
                                  check_dtype=False)


@pytest.mark.parametrize("col", [c for c in NOMI_S.values() if c != "group"] +
                         ["attacking_side", "channel_start", "third_start", "pass_direction_received",
                          "team_in_possession_phase_type", "game_state", "minute_start"])
def test_stessa_colonna_situazioni(tabelle, col):
    nuovo, vecchio = tabelle
    a, b = nuovo[col], vecchio[col]
    if a.dtype == object or b.dtype == object:
        assert (a.fillna("-").astype(str) == b.fillna("-").astype(str)).all(), col
    else:
        np.testing.assert_allclose(a.astype(float), b.astype(float), rtol=0, atol=1e-9, equal_nan=True, err_msg=col)
