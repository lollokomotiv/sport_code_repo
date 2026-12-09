"""Equivalenza: outcomes della submission dà gli esiti della tesi (plans/02, modulo 4).

Confronta step_out_or_hold.outcomes con reports/esiti_situazioni.csv su tutti i passaggi
di reports/situazioni_rilascio.csv (11.322), colonna per colonna.

Uso: pytest tests/test_equivalenza_outcomes.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "submission" / "src"))
from step_out_or_hold.data import load_match  # noqa: E402
from step_out_or_hold.outcomes import outcomes  # noqa: E402

NOMI = {"esito": "outcome", "avanzamento": "metres_gained", "fine_misura": "measure_end",
        "secondi_misurati": "seconds_measured", "gioco_fermo_entro_5s": "stoppage_within_5s",
        "perdita_entro_5s": "loss_within_5s", "palla_osservata_fine": "ball_detected_at_end"}
VALORI = {"outcome": {"perde palla": "loses ball", "gioca indietro o di lato": "back or sideways",
                      "gioca in avanti": "forward", "fallo subito": "foul won", "escluso": "excluded"},
          "measure_end": {"5 s": "5 s", "gioco fermo": "stoppage", "perdita": "loss"}}
CHIAVE = ["match_id", "event_id"]


@pytest.fixture(scope="module")
def esiti():
    sit = pd.read_csv(ROOT / "reports" / "situazioni_rilascio.csv", usecols=CHIAVE).drop_duplicates()
    nuovo = pd.concat([outcomes(load_match(m), g.event_id.tolist()) for m, g in sit.groupby("match_id")],
                      ignore_index=True)
    vecchio = pd.read_csv(ROOT / "reports" / "esiti_situazioni.csv").rename(columns=NOMI)
    for c, m in VALORI.items():
        vecchio[c] = vecchio[c].map(m)
    return nuovo.sort_values(CHIAVE).reset_index(drop=True), vecchio.sort_values(CHIAVE).reset_index(drop=True)


def test_stessi_passaggi(esiti):
    nuovo, vecchio = esiti
    assert len(nuovo) == len(vecchio) == 11_322
    pd.testing.assert_frame_equal(nuovo[CHIAVE], vecchio[CHIAVE], check_dtype=False)


@pytest.mark.parametrize("col", list(NOMI.values()) + ["end_type", "pass_outcome", "pass_direction"])
def test_stessa_colonna(esiti, col):
    nuovo, vecchio = esiti
    a, b = nuovo[col], vecchio[col]
    if a.dtype == object or b.dtype == object:
        assert (a.fillna("-").astype(str) == b.fillna("-").astype(str)).all(), col
    else:
        np.testing.assert_allclose(a.astype(float), b.astype(float), rtol=0, atol=1e-9, equal_nan=True, err_msg=col)
