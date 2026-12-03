"""Intercetti della pista esce o tiene (plans/01, protocollo fissato il 02/12/2026).

Una riga per passaggio, riuscito o intercettato, con "poteva uscire" calcolato su un
sostituto del punto di ricezione: la posizione del destinatario al rilascio. Per un
intercetto il punto vero non esiste; sui riusciti il sostituto si confronta con la
classificazione vera di reports/tabella_situazioni.csv.

Perimetro:
- riuscito: come scripts/situazioni_rilascio.py (passaggio riuscito a un compagno, gioco
  in corso, ricevitore non portiere);
- intercettato: passaggio non riuscito, gioco in corso prima e dopo, possesso successivo
  della squadra senza palla e non del suo portiere.
In tutti e due il destinatario deve essere noto, non portiere, visibile al rilascio.

Uso: python scripts/intercetti.py -> reports/intercetti.csv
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
import calcola_tau  # noqa: E402
import tabella_situazioni as ts  # noqa: E402
from situazioni_rilascio import tempi_vett  # noqa: E402

OUT = ROOT / "reports" / "intercetti.csv"


def passaggi(match_id, soglia):
    meta = data.load_match_meta(match_id)
    squadra = {p["id"]: p["team_id"] for p in meta["players"]}
    portieri = {p["id"] for p in meta["players"] if p["player_role"]["acronym"] == "GK"}
    de = data.load_dynamic_events(match_id)
    f0, col, X, Y, D, periodo = calcola_tau.carica_tracking(match_id)
    VX, VY = calcola_tau.velocita_per_periodo(X, Y, periodo)
    pp = de[de.event_type == "player_possession"].sort_values(["period", "frame_start"]).reset_index(drop=True)

    righe = []
    for k in range(len(pp) - 1):
        p, q = pp.iloc[k], pp.iloc[k + 1]
        if p.end_type != "pass" or pd.notna(p.game_interruption_before) or q.period != p.period:
            continue
        if p.pass_outcome == "successful" and q.team_id == p.team_id and q.player_position != "GK":
            esito = "riuscito"
        elif (p.pass_outcome == "unsuccessful" and q.team_id != p.team_id
              and pd.isna(p.game_interruption_after) and q.player_position != "GK"):
            esito = "intercettato"
        else:
            continue
        if pd.isna(p.player_targeted_id):
            continue
        dest = int(p.player_targeted_id)
        ir = int(p.frame_end) - f0
        if dest in portieri or dest not in col or not np.isfinite(X[ir, col[dest]]):
            continue
        jd = col[dest]
        dif = [d for d, t in squadra.items()
               if t != p.team_id and d not in portieri and d in col and np.isfinite(X[ir, col[d]])]
        j = [col[d] for d in dif]
        tau = tempi_vett(np.column_stack([X[ir, j], Y[ir, j]]), np.column_stack([VX[ir, j], VY[ir, j]]),
                         np.tile([X[ir, jd], Y[ir, jd]], (len(j), 1)))
        sotto = tau < soglia
        chi = int(q.player_id) if esito == "intercettato" else None
        i_chi = dif.index(chi) if chi in dif else None
        righe.append(dict(
            match_id=match_id, evento_passaggio=p.event_id, evento_dopo=q.event_id, esito_passaggio=esito,
            destinatario=dest, ricevitore=int(q.player_id) if esito == "riuscito" else np.nan,
            squadra_attacco=p.team_id, tx=X[ir, jd], ty=Y[ir, jd], dest_osservato=bool(D[ir, jd]),
            n_difensori=len(dif), tau_min=np.nanmin(tau) if len(tau) else np.nan, n_sotto=int(sotto.sum()),
            canale=p.player_targeted_channel_pass,
            canale_vero=q.channel_start if esito == "riuscito" else None,
            intercettore=chi,
            intercettore_tau=tau[i_chi] if i_chi is not None else np.nan,
            intercettore_sotto=bool(sotto[i_chi]) if i_chi is not None else False,
            intercettore_dist=(np.hypot(X[ir, col[chi]] - X[ir, jd], Y[ir, col[chi]] - Y[ir, jd])
                               if i_chi is not None else np.nan),
            rilascio=int(p.frame_end), volo=(q.frame_start - p.frame_end) / 10))
    return pd.DataFrame(righe)


def main():
    R = pd.read_csv(ts.SITUAZIONI, usecols=["match_id", "event_id", "esce_volo", "uscita_tipo", "tau"])
    soglia = ts.soglia_tau(R)
    T = pd.read_csv(ts.OUT, usecols=["match_id", "event_id", "gruppo", "tipo_corridoio"])
    ids = [m["id"] for m in json.load(open(data.DATA / "matches.json"))]
    parti = []
    for i, m in enumerate(ids, 1):
        parti.append(passaggi(m, soglia))
        print(f"{i:2d}/{len(ids)} partita {m}: {len(parti[-1])} passaggi", flush=True)
    P = pd.concat(parti, ignore_index=True)
    P["sotto_sostituto"] = P.n_sotto > 0
    P["tipo_corridoio"] = np.where(P.canale.fillna("").str.startswith("wide"), "fascia", "dentro")

    # classificazione vera, solo per i riusciti che stanno nelle situazioni costruite
    noti = R[["match_id", "event_id"]].drop_duplicates().assign(noto=True)
    vere = T.rename(columns={"tipo_corridoio": "tipo_corridoio_vero"}).assign(sotto_vero=True)
    P = (P.merge(noti, how="left", left_on=["match_id", "evento_dopo"], right_on=["match_id", "event_id"])
          .drop(columns="event_id")
          .merge(vere, how="left", left_on=["match_id", "evento_dopo"], right_on=["match_id", "event_id"])
          .drop(columns="event_id"))
    rius = P.esito_passaggio == "riuscito"
    P["noto"] = rius & P.noto.eq(True)
    P["sotto_vero"] = np.where(P.noto, P.sotto_vero.eq(True), None)
    P.to_csv(OUT, index=False)
    print(f"soglia {soglia:.4f} s | scritto {OUT.relative_to(ROOT)}: {len(P)} righe")


if __name__ == "__main__":
    main()
