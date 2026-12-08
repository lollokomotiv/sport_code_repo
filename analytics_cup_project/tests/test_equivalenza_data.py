"""Equivalenza: il loader della submission dà gli stessi dati del workbench (plans/02, modulo 1).

Confronta step_out_or_hold.data.load_match con lib.data sul clone locale, che è allo
stesso commit (4340d27). La prima volta scarica la partita (circa 95 MB) nella cache
della submission.

Uso: pytest tests/test_equivalenza_data.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "submission" / "src"))
from step_out_or_hold import data as nuovo  # noqa: E402

from lib import data as vecchio  # noqa: E402

PARTITA = 1886347


@pytest.fixture(scope="module")
def m():
    return nuovo.load_match(PARTITA)


def test_stesso_commit_del_clone_locale():
    head = (vecchio.OPENDATA / ".git" / "HEAD").read_text().strip()
    rif = vecchio.OPENDATA / ".git" / head.split(" ", 1)[1] if head.startswith("ref:") else None
    sha = rif.read_text().strip() if rif else head
    assert sha == nuovo.DATA_COMMIT


def test_giocatori_identici(m):
    v = vecchio.tracking_long(PARTITA)
    assert len(m.players) == len(v)
    for c in ["frame", "player_id", "x", "y", "is_detected"]:
        np.testing.assert_array_equal(m.players[c].to_numpy(), v[c].to_numpy(), err_msg=c)
    np.testing.assert_array_equal(m.players.period.fillna(0).to_numpy(int), v.period.fillna(0).to_numpy(int))


def test_pallone_identico(m):
    righe = [(f["frame"], (f.get("ball_data") or {}).get("x"), (f.get("ball_data") or {}).get("is_detected"))
             for f in vecchio.iter_tracking(PARTITA)]
    v = pd.DataFrame(righe, columns=["frame", "x", "is_detected"])
    np.testing.assert_array_equal(m.ball.frame.to_numpy(), v.frame.to_numpy())
    np.testing.assert_array_equal(m.ball.x.to_numpy(), v.x.astype(float).to_numpy())
    np.testing.assert_array_equal(m.ball.is_detected.eq(True).fillna(False).to_numpy(bool), v.is_detected.eq(True).to_numpy())


def test_eventi_e_metadati_identici(m):
    pd.testing.assert_frame_equal(m.events, vecchio.load_dynamic_events(PARTITA))
    assert m.meta == vecchio.load_match_meta(PARTITA)
