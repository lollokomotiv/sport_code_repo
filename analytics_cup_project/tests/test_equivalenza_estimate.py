"""Equivalenza: estimate della submission dà i risultati della tesi (plans/02, modulo 5).

Parte dalle tabelle della tesi (reports/tabella_situazioni.csv, esiti_situazioni.csv),
rinominate in inglese con le mappe dei test dei moduli 3 e 4 (che ne hanno già provato
l'equivalenza), e confronta estimate_effects con reports/risultati.csv e
risultati_extra.csv: stime, intervalli bootstrap (2.000 repliche, stesso seed), una
partita tolta alla volta, controllo per partita. L'EPV non è nella submission.

Uso: pytest tests/test_equivalenza_estimate.py  (qualche minuto: il bootstrap è intero)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "submission" / "src"))
sys.path.insert(0, str(Path(__file__).parent))
from step_out_or_hold.estimate import comparison_table, estimate_effects  # noqa: E402
from test_equivalenza_opportunities import NOMI_S, VALORI as VALORI_S  # noqa: E402
from test_equivalenza_outcomes import NOMI as NOMI_E, VALORI as VALORI_E  # noqa: E402

ESITI = {"perde palla": "loses ball", "gioca in avanti": "forward", "metri": "metres"}
TIPI = {"totale": "all", "arretra": "retreating", "fermo": "static", "avanza": "advancing",
        "fascia": "wide", "dentro": "central", "costruzione bassa": "build-up"}
COLONNE = {"stima": "estimate", "ic_basso": "ci_low", "ic_alto": "ci_high", "loo_min": "loo_min",
           "loo_max": "loo_max", "per_partita": "per_match"}


def _inglese(df, nomi, valori):
    df = df.rename(columns=nomi)
    for c, m in valori.items():
        df[c] = df[c].map(m)
    return df


def _gruppo(g):
    return " - ".join(TIPI[p] for p in g.split(" - "))


@pytest.fixture(scope="module")
def risultati():
    S = _inglese(pd.read_csv(ROOT / "reports" / "tabella_situazioni.csv"), NOMI_S, VALORI_S)
    E = _inglese(pd.read_csv(ROOT / "reports" / "esiti_situazioni.csv"), NOMI_E, VALORI_E)
    nuovo = estimate_effects(comparison_table(S, E), n_boot=2000, seed=20261202)
    R = pd.read_csv(ROOT / "reports" / "risultati.csv").query("esito != 'EPV'")
    R = R.assign(outcome=R.esito.map(ESITI), group=R.gruppo.map(_gruppo)).rename(columns=COLONNE)
    X = pd.read_csv(ROOT / "reports" / "risultati_extra.csv").query("esito != 'EPV'")
    return nuovo, R.reset_index(drop=True), X.assign(outcome=X.esito.map(ESITI)).reset_index(drop=True)


def test_stesse_righe(risultati):
    nuovo, R, _ = risultati
    assert list(zip(nuovo.effects.outcome, nuovo.effects.group)) == list(zip(R.outcome, R.group))


@pytest.mark.parametrize("col", list(COLONNE.values()))
def test_stessa_colonna(risultati, col):
    nuovo, R, _ = risultati
    np.testing.assert_allclose(nuovo.effects[col], R[col], rtol=0, atol=1e-9)


def test_stesse_situazioni_e_confronto_grezzo(risultati):
    nuovo, _, X = risultati
    s = nuovo.summary
    assert list(s.outcome) == list(X.outcome)
    assert (s.n.to_numpy() == X.n.to_numpy()).all()
    assert (s.outside_overlap.to_numpy() == X.fuori.to_numpy()).all()
    np.testing.assert_allclose(s.unadjusted, X.senza_correzione, rtol=0, atol=1e-12)
