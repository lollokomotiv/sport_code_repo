"""Situazioni di scelta della pista esce o tiene: una riga per difensore × passaggio riuscito.

Stessa costruzione del notebook 06 (§2), con tre colonne in più:
- dist_bersaglio: distanza al rilascio fra il difensore e il punto in cui il ricevitore riceve
  (il bersaglio di τ_p, ma senza le velocità);
- dist_passatore: distanza al rilascio fra il difensore e il passatore (dove sta il pallone);
- esce_volo: il primo ingaggio di uscita del difensore su quel possesso parte entro la ricezione.
Dal 02/12/2026 anche posizione e velocità del ricevitore al rilascio (rx, ry, rvx, rvy),
per il confondente "movimento del ricevitore" (plans/01, punto 4).

Uso: python scripts/situazioni_rilascio.py  ->  reports/situazioni_rilascio.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from lib import data  # noqa: E402
from lib.pressione import ALPHA, V_MAX  # noqa: E402
import calcola_tau  # noqa: E402

OUT = ROOT / "reports" / "situazioni_rilascio.csv"
USCITA = {"pressure", "pressing", "counter_press", "recovery_press"}


def tempi_vett(pos, vel, bers, t_max=6.0, dt=0.01):
    """Copia di explorations/06 §0: lib.pressione.tempo_arrivo su molte righe insieme."""
    t = np.arange(0, t_max + dt / 2, dt)
    g = (1 - np.exp(-ALPHA * t)) / ALPHA
    cx = pos[:, :1] + g * vel[:, :1]
    cy = pos[:, 1:] + g * vel[:, 1:]
    f = V_MAX * (t - g) - np.hypot(bers[:, :1] - cx, bers[:, 1:] - cy)
    ok = f >= 0
    k = ok.argmax(1)
    tau = np.full(len(pos), np.inf)
    tau[ok.any(1) & (k == 0)] = 0.0
    r = np.flatnonzero(ok.any(1) & (k > 0))
    f0, f1 = f[r, k[r] - 1], f[r, k[r]]
    tau[r] = t[k[r] - 1] - f0 / (f1 - f0) * dt
    tau[~(np.isfinite(pos).all(1) & np.isfinite(vel).all(1) & np.isfinite(bers).all(1))] = np.nan
    return tau


def situazioni(match_id):
    meta = data.load_match_meta(match_id)
    squadra = {p["id"]: p["team_id"] for p in meta["players"]}
    portieri = {p["id"] for p in meta["players"] if p["player_role"]["acronym"] == "GK"}
    de = data.load_dynamic_events(match_id)
    f0, col, X, Y, D, periodo = calcola_tau.carica_tracking(match_id)
    VX, VY = calcola_tau.velocita_per_periodo(X, Y, periodo)

    obe = de[de.event_type == "on_ball_engagement"]
    tipi = obe.groupby(["associated_player_possession_event_id", "player_id"]).event_subtype.agg(set)
    usc = (obe[obe.event_subtype.isin(USCITA)].sort_values("frame_start")
           .groupby(["associated_player_possession_event_id", "player_id"])
           [["frame_start", "event_subtype"]].first())
    prima_uscita = dict(zip(usc.index, usc.itertuples(index=False)))
    pp = de[de.event_type == "player_possession"].sort_values(["period", "frame_start"]).reset_index(drop=True)

    righe = []
    for k in range(len(pp) - 1):
        p, q = pp.iloc[k], pp.iloc[k + 1]
        # perimetro del notebook 06: passaggio riuscito a un compagno, gioco in corso, ricevitore non portiere
        if p.end_type != "pass" or pd.notna(p.game_interruption_before) or q.period != p.period:
            continue
        if not (q.team_id == p.team_id and p.pass_outcome == "successful") or q.player_position == "GK":
            continue
        ir, ig = int(p.frame_end) - f0, int(q.frame_start) - f0
        jb, jp = col.get(q.player_id), col.get(p.player_id)
        if jb is None or not np.isfinite(X[ig, jb]):
            continue
        px, py = (X[ir, jp], Y[ir, jp]) if jp is not None else (np.nan, np.nan)
        ricevitore = dict(rx=X[ir, jb], ry=Y[ir, jb], rvx=VX[ir, jb], rvy=VY[ir, jb], r_osservato=bool(D[ir, jb]))
        for d, t in squadra.items():
            if t == q.team_id or d in portieri or d not in col or not np.isfinite(X[ir, col[d]]):
                continue
            j = col[d]
            s = tipi.get((q.event_id, d), set())
            u = prima_uscita.get((q.event_id, d))
            righe.append(dict(
                match_id=match_id, event_id=q.event_id, difensore=d, squadra_difesa=t,
                x=X[ir, j], y=Y[ir, j], vx=VX[ir, j], vy=VY[ir, j],
                osservato=bool(D[ir, j]), bx=X[ig, jb], by=Y[ig, jb], px=px, py=py, **ricevitore,
                volo=(q.frame_start - p.frame_end) / 10, direct=q.frame_start == q.frame_end,
                esce=bool(s & USCITA), pressione=bool(s & {"pressure", "pressing"}), other="other" in s,
                sottotipi=",".join(sorted(s)),
                rilascio=int(p.frame_end), ricezione=int(q.frame_start), fine_possesso=int(q.frame_end),
                uscita_inizio=u.frame_start if u else np.nan,
                uscita_tipo=u.event_subtype if u else None))
    return pd.DataFrame(righe)


def main():
    ids = [m["id"] for m in json.load(open(data.DATA / "matches.json"))]
    parti = []
    for i, m in enumerate(ids, 1):
        parti.append(situazioni(m))
        print(f"{i:2d}/{len(ids)} partita {m}: {len(parti[-1])} coppie", flush=True)
    R = pd.concat(parti, ignore_index=True)

    R["tau"] = np.concatenate([
        tempi_vett(R[["x", "y"]].to_numpy()[a:a + 20_000], R[["vx", "vy"]].to_numpy()[a:a + 20_000],
                   R[["bx", "by"]].to_numpy()[a:a + 20_000])
        for a in range(0, len(R), 20_000)])
    R["dist_bersaglio"] = np.hypot(R.x - R.bx, R.y - R.by)
    R["dist_passatore"] = np.hypot(R.x - R.px, R.y - R.py)
    R["esce_volo"] = R.esce & (R.uscita_inizio <= R.ricezione)

    R.to_csv(OUT, index=False)
    print(f"scritto {OUT.relative_to(ROOT)}: {len(R)} righe")


if __name__ == "__main__":
    main()
