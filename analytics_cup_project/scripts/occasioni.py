"""Occasioni di uscita: la metrica per possesso e il primo controllo per squadra (plans/01, 03/12/2026).

Per ogni player_possession che parte da una ricezione (perimetro di situazioni_rilascio):
- occasione: almeno un difensore poteva arrivare sul ricevitore (τ_p sotto soglia);
- scelta: esce, tiene, mista, altro (le "fuori" del confronto);
- tipo di situazione (dentro, fascia) e, accanto, il valore medio dell'uscita in quel
  tipo dai risultati (palle perse e giocate in avanti, esce - tiene).
Per squadra in difesa: occasioni per partita, quota di uscite esce / (esce + tiene)
dentro e in fascia, selettività = dentro - fascia. Intervalli dal bootstrap sulle partite
della squadra. Una descrizione, non un voto: dipende anche dagli avversari incontrati.

Uso: python scripts/occasioni.py -> reports/occasioni_possessi.csv, reports/occasioni_squadre.csv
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
import tabella_situazioni as ts  # noqa: E402

N_BOOT = 2000
SCELTA = {"esce": "esce", "tiene": "tiene", "mista": "mista", "fuori": "altro"}


def possessi():
    R = pd.read_csv(ts.SITUAZIONI, usecols=["match_id", "event_id", "squadra_difesa"]).drop_duplicates(
        ["match_id", "event_id"])
    T = pd.read_csv(ts.OUT, usecols=["match_id", "event_id", "gruppo", "tipo_corridoio", "n_sotto", "tau_min",
                                     "squadra_attacco", "minute_start"])
    P = R.merge(T, how="left")
    P["occasione"] = P.gruppo.notna()
    P["scelta"] = P.gruppo.map(SCELTA)
    V = pd.read_csv(ROOT / "reports" / "risultati.csv").query("gruppo in ['dentro', 'fascia']")
    for esito, nome in [("perde palla", "valore_palle_perse"), ("gioca in avanti", "valore_giocate_avanti")]:
        P[nome] = P.tipo_corridoio.map(V[V.esito == esito].set_index("gruppo").stima * 100)
    return P.drop(columns="gruppo")


def per_squadra(P, partite):
    """Misure di una squadra sulle righe P (una o più partite, anche ripetute)."""
    o = P[P.occasione]
    c = o[o.scelta.isin(["esce", "tiene"])]
    quota = lambda d: (d.scelta == "esce").mean() if len(d) else np.nan
    q_d, q_f = quota(c[c.tipo_corridoio == "dentro"]), quota(c[c.tipo_corridoio == "fascia"])
    return dict(occasioni_per_partita=len(o) / partite, quota_occasioni=P.occasione.mean(),
                quota_esce=quota(c), quota_esce_dentro=q_d, quota_esce_fascia=q_f, selettivita=q_d - q_f)


def main():
    P = possessi()
    P.to_csv(ROOT / "reports" / "occasioni_possessi.csv", index=False)
    nomi = {}
    for m in json.load(open(data.DATA / "matches.json")):
        meta = data.load_match_meta(m["id"])
        for lato in ["home_team", "away_team"]:
            nomi[meta[lato]["id"]] = meta[lato]["short_name"]

    rng = np.random.default_rng(20261207)
    righe = []
    for squadra, S in P.groupby("squadra_difesa"):
        partite = S.match_id.unique()
        base = per_squadra(S, len(partite))
        per_m = {m: S[S.match_id == m] for m in partite}
        boot = pd.DataFrame([per_squadra(pd.concat([per_m[m] for m in rng.choice(partite, len(partite))]),
                                         len(partite)) for _ in range(N_BOOT)]) if len(partite) > 1 else None
        r = dict(squadra=nomi.get(squadra, squadra), partite=len(partite),
                 occasioni=int(S.occasione.sum()), **base)
        for k in base:
            r[k + "_ic"] = (np.nanpercentile(boot[k], [2.5, 97.5]).round(3).tolist() if boot is not None else None)
            r[k + "_var_boot"] = boot[k].var() if boot is not None else np.nan
        righe.append(r)
    Q = pd.DataFrame(righe).sort_values("selettivita", ascending=False)
    Q.to_csv(ROOT / "reports" / "occasioni_squadre.csv", index=False)

    lega = per_squadra(P, P.match_id.nunique() * 2)
    print("lega:", {k: round(v, 3) for k, v in lega.items()})
    piu = Q[Q.partite > 1]
    for k in ["quota_esce", "quota_esce_dentro", "quota_esce_fascia", "selettivita"]:
        tot, caso = piu[k].var(), piu[k + "_var_boot"].mean()
        print(f"{k:18s} dev. std fra squadre {np.sqrt(tot):.3f} | dovuta al caso {np.sqrt(caso):.3f} | "
              f"vera (stima) {np.sqrt(max(0, tot - caso)):.3f}")
    print("scritti reports/occasioni_possessi.csv, reports/occasioni_squadre.csv")


if __name__ == "__main__":
    main()
