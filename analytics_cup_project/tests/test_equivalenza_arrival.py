"""Equivalenza: il tempo di arrivo della submission dà gli stessi τ_p della tesi (plans/02, modulo 2).

Confronta step_out_or_hold.arrival con la colonna `tau` di reports/situazioni_rilascio.csv
(113.220 coppie difensore × passaggio) e con lib.pressione.velocita.

Uso: pytest tests/test_equivalenza_arrival.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "submission" / "src"))
from step_out_or_hold.arrival import arrival_time, velocity  # noqa: E402

from lib.pressione import velocita  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from situazioni_rilascio import tempi_vett  # noqa: E402


def test_tau_identico_su_tutte_le_coppie():
    """Identico al solver del workbench; rispetto al CSV fino all'ultima cifra che il CSV conserva (1e-15)."""
    R = pd.read_csv(ROOT / "reports" / "situazioni_rilascio.csv", usecols=["x", "y", "vx", "vy", "bx", "by", "tau"])
    P, V, B = R[["x", "y"]].to_numpy(), R[["vx", "vy"]].to_numpy(), R[["bx", "by"]].to_numpy()
    tau = arrival_time(P, V, B)
    assert len(tau) == len(R) == 113_220
    vecchio = np.concatenate([tempi_vett(P[a:a + 20_000], V[a:a + 20_000], B[a:a + 20_000])
                              for a in range(0, len(P), 20_000)])
    np.testing.assert_array_equal(tau, vecchio)
    np.testing.assert_allclose(tau, R.tau.to_numpy(), rtol=0, atol=1e-12)


def test_velocita_identica():
    rng = np.random.default_rng(0)
    x, y = np.cumsum(rng.normal(size=200)), np.cumsum(rng.normal(size=200))
    x[50] = np.nan
    for a, b in zip(velocity(x, y), velocita(x, y)):
        np.testing.assert_array_equal(a, b)
