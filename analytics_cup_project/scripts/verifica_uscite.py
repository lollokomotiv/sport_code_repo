"""Profili di avvicinamento al bersaglio dei difensori sotto soglia (notebook 17).

Verifica col tracking dell'etichetta "esce nel volo", che viene dagli eventi SkillCorner.
Una riga per coppia difensore × passaggio con τ_p sotto la soglia principale (2,18 s).

Velocità di avvicinamento = componente della velocità del difensore verso il bersaglio,
in m/s, positiva se si avvicina. Bersaglio = punto di ricezione fino al frame della
ricezione compreso, poi la posizione del ricevitore. Velocità per derivata centrale, come τ_p.

Colonne:
- a_r{k}: velocità di avvicinamento k frame dopo il rilascio, k da -10 a +30;
- a_u{k}: velocità di avvicinamento k frame dopo l'inizio dell'uscita (frame_start
  SkillCorner), k da -15 a +15, solo per chi ha un ingaggio di uscita sul possesso;
- d_ricezione: distanza dal punto di ricezione al frame della ricezione;
- oss_ricezione: difensore osservato (is_detected) alla ricezione;
- uscita_fisico: frame_physical_start del primo ingaggio di uscita, se c'è.

Uso: python scripts/verifica_uscite.py  ->  reports/verifica_uscite.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from lib import data  # noqa: E402
import calcola_tau  # noqa: E402
import tabella_situazioni as ts  # noqa: E402
from situazioni_rilascio import USCITA  # noqa: E402

OUT = ROOT / "reports" / "verifica_uscite.csv"
OFF_R = np.arange(-10, 31)
OFF_U = np.arange(-15, 16)


def avvicinamento(frames, j, jr, ricezione, bx, by, f0, X, Y, VX, VY, periodo):
    """Velocità di avvicinamento al bersaglio, una riga per coppia, una colonna per frame."""
    n = len(X)
    i = frames - f0
    ok = np.isfinite(i) & (i >= 0) & (i < n)
    i = np.where(ok, i, 0).astype(int)
    per0 = periodo[np.clip((ricezione - f0).astype(int), 0, n - 1)][:, None]
    ok &= periodo[i] == per0
    J, JR = np.broadcast_to(j[:, None], i.shape), np.broadcast_to(jr[:, None], i.shape)
    dopo = frames > ricezione[:, None]
    tx = np.where(dopo, X[i, JR], bx[:, None])
    ty = np.where(dopo, Y[i, JR], by[:, None])
    dx, dy = tx - X[i, J], ty - Y[i, J]
    d = np.hypot(dx, dy)
    a = (VX[i, J] * dx + VY[i, J] * dy) / np.where(d > 0, d, np.nan)
    return np.where(ok, a, np.nan)


def partita(match_id, P):
    f0, col, X, Y, D, periodo = calcola_tau.carica_tracking(match_id)
    VX, VY = calcola_tau.velocita_per_periodo(X, Y, periodo)
    de = data.load_dynamic_events(match_id)
    ricevitore = de[de.event_type == "player_possession"].set_index("event_id").player_id
    obe = de[(de.event_type == "on_ball_engagement") & de.event_subtype.isin(USCITA)]
    fisico = (obe.sort_values("frame_start")
              .groupby(["associated_player_possession_event_id", "player_id"]).frame_physical_start.first())

    P = P.reset_index(drop=True)
    j = P.difensore.map(col).to_numpy()
    jr = P.event_id.map(ricevitore).map(col).to_numpy()
    tieni = np.isfinite(j.astype(float)) & np.isfinite(jr.astype(float))
    P, j, jr = P[tieni].reset_index(drop=True), j[tieni].astype(int), jr[tieni].astype(int)
    ric, bx, by = P.ricezione.to_numpy(float), P.bx.to_numpy(), P.by.to_numpy()
    arg = (j, jr, ric, bx, by, f0, X, Y, VX, VY, periodo)

    A_r = avvicinamento(P.rilascio.to_numpy(float)[:, None] + OFF_R, *arg)
    A_u = avvicinamento(P.uscita_inizio.to_numpy(float)[:, None] + OFF_U, *arg)
    ig = (ric - f0).astype(int)
    out = P[["match_id", "event_id", "difensore"]].copy()
    out[[f"a_r{k}" for k in OFF_R]] = A_r
    out[[f"a_u{k}" for k in OFF_U]] = A_u
    out["d_ricezione"] = np.hypot(X[ig, j] - bx, Y[ig, j] - by)
    out["oss_ricezione"] = D[ig, j]
    out["uscita_fisico"] = [fisico.get((e, d), np.nan) for e, d in zip(P.event_id, P.difensore)]
    return out


def main():
    R = pd.read_csv(ts.SITUAZIONI)
    S = R[R.tau < ts.soglia_tau(R)]
    parti = []
    for k, (m, P) in enumerate(S.groupby("match_id"), 1):
        parti.append(partita(m, P))
        print(f"{k:2d}/{S.match_id.nunique()} partita {m}: {len(parti[-1])} coppie", flush=True)
    V = pd.concat(parti, ignore_index=True)
    V.to_csv(OUT, index=False)
    print(f"scritto {OUT.relative_to(ROOT)}: {len(V)} coppie su {len(S)} sotto soglia")


if __name__ == "__main__":
    main()
