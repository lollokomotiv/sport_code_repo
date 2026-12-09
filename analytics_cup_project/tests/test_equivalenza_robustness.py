"""Equivalenza: robustness della submission dà le varianti della tesi (plans/02, modulo 6).

Parte dalle coppie calcolate dal pacchetto sulle 20 partite (equivalenti a quelle della
tesi, modulo 3) e dagli esiti della tesi rinominati in inglese (modulo 4), e confronta robustness con
reports/robustezza.csv (base, A-E, seme 20261203) e robustezza_soglia_relativa.csv
(G, seme 20261208): stime, intervalli bootstrap, numero di situazioni esce e tiene.

Uso: pytest tests/test_equivalenza_robustness.py  (qualche minuto: 2.000 repliche a variante)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "submission" / "src"))
sys.path.insert(0, str(Path(__file__).parent))
from step_out_or_hold.data import load_match, match_ids  # noqa: E402
from step_out_or_hold.opportunities import exit_opportunities  # noqa: E402
from step_out_or_hold.robustness import robustness  # noqa: E402
from test_equivalenza_estimate import ESITI, _gruppo, _inglese  # noqa: E402
from test_equivalenza_outcomes import NOMI as NOMI_E, VALORI as VALORI_E  # noqa: E402

VARIANTI = {"base": "base", "A soglia in metri": "A threshold in metres",
            "B già in corso come uscita": "B running exits count", "C miste in esce": "C mixed as step out",
            "D tutti i tipi di uscita": "D all exit types", "E osservate": "E detected",
            "E stimate": "E extrapolated", "E osservate - stimate": "E detected - extrapolated",
            "G soglia relativa al pallone": "G threshold relative to the ball (post hoc)"}
COLONNE = {"stima": "estimate", "ic_basso": "ci_low", "ic_alto": "ci_high", "n_esce": "n_step_out",
           "n_tiene": "n_hold"}
CHIAVE = ["variant", "outcome", "group"]


@pytest.fixture(scope="module")
def varianti():
    P = pd.concat([exit_opportunities(load_match(m)) for m in match_ids()], ignore_index=True)
    E = _inglese(pd.read_csv(ROOT / "reports" / "esiti_situazioni.csv"), NOMI_E, VALORI_E)
    nuovo = robustness(P, E, n_boot=2000)
    V = pd.concat([pd.read_csv(ROOT / "reports" / f) for f in ["robustezza.csv", "robustezza_soglia_relativa.csv"]])
    V = V.assign(variant=V.variante.map(VARIANTI), outcome=V.esito.map(ESITI), group=V.gruppo.map(_gruppo))
    return nuovo, V.rename(columns=COLONNE)


def test_stesse_righe(varianti):
    nuovo, V = varianti
    assert set(map(tuple, nuovo[CHIAVE].to_numpy())) == set(map(tuple, V[CHIAVE].to_numpy()))
    assert len(nuovo) == len(V)


@pytest.mark.parametrize("col", list(COLONNE.values()))
def test_stessa_colonna(varianti, col):
    nuovo, V = varianti
    M = nuovo.merge(V, on=CHIAVE, suffixes=("", "_tesi"))
    np.testing.assert_allclose(M[col].astype(float), M[f"{col}_tesi"].astype(float), rtol=0, atol=1e-9)
