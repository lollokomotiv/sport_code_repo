"""Risultati della pista esce o tiene: il confronto vero, con il protocollo di plans/01.

Per ogni esito, la differenza fra "in tutte le situazioni qualcuno esce" e "in tutte
nessuno esce", a parità di confondenti (AIPW, lib/confronto.py), sul totale e in ogni
tipo di situazione. Esiti:
- perde palla, gioca in avanti: quote (esito principale, explorations/08);
- metri: avanzamento dell'attacco fino al primo fra 5 s, gioco fermo e perdita;
- EPV, solo di controllo: EPV della squadra in attacco alla fine del possesso del
  ricevitore meno quello alla fine del possesso del passatore (al rilascio).

Incertezza: bootstrap per partita (2.000 repliche, tutto rifatto) e una partita tolta
alla volta. Controllo: la partita al posto delle due squadre nei modelli.

Uso: python scripts/risultati.py -> reports/risultati.csv, reports/risultati_loo.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lib import confronto as cf  # noqa: E402
from lib import data  # noqa: E402

N_BOOT = 2000
ESITI = {"perde palla": True, "gioca in avanti": True, "metri": False, "EPV": False}
CONFRONTI = [("arretra", "avanza"), ("arretra", "fermo"), ("fascia", "dentro")]


def epv_al_rilascio(C):
    """EPV per l'attacco alla fine del possesso del passatore, per ogni situazione."""
    ril = pd.read_csv(ROOT / "reports" / "situazioni_rilascio.csv", usecols=["match_id", "event_id", "rilascio"]
                      ).drop_duplicates(["match_id", "event_id"])
    parti = []
    for m in C.match_id.unique():
        pp = data.load_dynamic_events(m).query("event_type == 'player_possession'")
        parti.append(pp[["match_id", "frame_end", "team_id", "possession_epv_for_end"]]
                     .rename(columns={"frame_end": "rilascio", "team_id": "squadra_passatore",
                                      "possession_epv_for_end": "epv_rilascio"}))
    P = pd.concat(parti).drop_duplicates(["match_id", "rilascio", "squadra_passatore"])
    out = C[["match_id", "event_id", "squadra_attacco"]].merge(ril, how="left").merge(
        P, how="left", left_on=["match_id", "rilascio", "squadra_attacco"],
        right_on=["match_id", "rilascio", "squadra_passatore"])
    return out.epv_rilascio.to_numpy()


def prepara():
    C = cf.situazioni_confronto(pd.read_csv(ROOT / "reports" / "tabella_situazioni.csv"))
    E = pd.read_csv(ROOT / "reports" / "esiti_situazioni.csv")
    C = C.merge(E[["match_id", "event_id", "esito", "avanzamento"]], how="left")
    pp = pd.concat([data.load_dynamic_events(m).query("event_type == 'player_possession'")
                    [["match_id", "event_id", "possession_epv_for_end"]] for m in C.match_id.unique()])
    C = C.merge(pp, how="left")
    ok = C.esito != "escluso"
    Y = {"perde palla": np.where(ok, (C.esito == "perde palla").astype(float), np.nan),
         "gioca in avanti": np.where(ok, (C.esito == "gioca in avanti").astype(float), np.nan),
         "metri": C.avanzamento.to_numpy(float),
         "EPV": 100 * (C.possession_epv_for_end.to_numpy(float) - epv_al_rilascio(C))}  # in punti percentuali
    tipi = {"arretra": C.tipo_ricevitore == "arretra", "fermo": C.tipo_ricevitore == "fermo",
            "avanza": C.tipo_ricevitore == "avanza", "fascia": C.tipo_corridoio == "fascia",
            "dentro": C.tipo_corridoio == "dentro", "costruzione bassa": C.tipo_fase == "costruzione bassa"}
    return C, Y, {k: v.to_numpy() for k, v in tipi.items()}


def stima(X, t, Y, partita, tipi, righe):
    """Tutte le stime su un insieme di righe (indici, anche ripetuti)."""
    out = {}
    Xr, tr, pr = X[righe], t[righe], partita[righe]
    for nome, binario in ESITI.items():
        y = Y[nome][righe]
        ok = np.isfinite(y)
        Xo, to, yo, po = Xr[ok], tr[ok], y[ok], pr[ok]
        e = cf.propensione(Xo, to)
        psi, dentro = cf.punteggi(Xo, to, yo, e, binario)
        out[(nome, "totale")] = psi.mean()
        g = {k: v[righe][ok][dentro] for k, v in tipi.items()}
        for k, m in g.items():
            out[(nome, k)] = psi[m].mean()
        for a, b in CONFRONTI:
            out[(nome, f"{a} - {b}")] = psi[g[a]].mean() - psi[g[b]].mean()
        out[(nome, "_fuori")] = int((~dentro).sum())
        out[(nome, "_n")] = int(dentro.sum())
        if righe is _TUTTE:
            out[(nome, "_errore_analitico")] = cf.media_e_errore(psi, po[dentro])[1]
            out[(nome, "_senza_correzione")] = yo[to == 1].mean() - yo[to == 0].mean()
    return out


_TUTTE = None


def main():
    global _TUTTE
    C, Y, tipi = prepara()
    t, partita = C.t.to_numpy(), C.match_id.to_numpy()
    for nome, y in Y.items():
        print(f"{nome}: {np.isfinite(y).sum()} situazioni con l'esito")
    X = cf.matrice(C)
    _TUTTE = np.arange(len(C))
    base = stima(X, t, Y, partita, tipi, _TUTTE)
    Xp = cf.matrice(C, per_partita=True)
    per_partita = stima(Xp, t, Y, partita, tipi, np.arange(len(C)))

    rng = np.random.default_rng(20261202)
    boot = [stima(X, t, Y, partita, tipi, cf.ricampiona_partite(partita, rng)) for _ in range(N_BOOT)]
    B = pd.DataFrame(boot)
    loo = pd.DataFrame([dict(stima(X, t, Y, partita, tipi, np.flatnonzero(partita != m)), partita_tolta=m)
                        for m in np.unique(partita)])

    righe = []
    for (nome, gruppo), v in base.items():
        if gruppo.startswith("_"):
            continue
        lo, hi = np.percentile(B[(nome, gruppo)], [2.5, 97.5])
        col = loo[(nome, gruppo)]
        righe.append(dict(esito=nome, gruppo=gruppo, stima=v, ic_basso=lo, ic_alto=hi,
                          loo_min=col.min(), loo_max=col.max(), per_partita=per_partita[(nome, gruppo)]))
    R = pd.DataFrame(righe)
    extra = pd.DataFrame([dict(esito=n, fuori=base[(n, "_fuori")], n=base[(n, "_n")],
                               errore_analitico=base[(n, "_errore_analitico")],
                               senza_correzione=base[(n, "_senza_correzione")]) for n in ESITI])
    R.to_csv(ROOT / "reports" / "risultati.csv", index=False)
    extra.to_csv(ROOT / "reports" / "risultati_extra.csv", index=False)
    loo.columns = [" | ".join(c) if isinstance(c, tuple) else c for c in loo.columns]
    loo.to_csv(ROOT / "reports" / "risultati_loo.csv", index=False)
    print("scritti reports/risultati.csv, risultati_extra.csv, risultati_loo.csv")


if __name__ == "__main__":
    main()
