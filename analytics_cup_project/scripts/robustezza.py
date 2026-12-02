"""Robustezza della pista esce o tiene (plans/01, punto 6; varianti fissate il 02/12/2026).

Ogni variante cambia una regola sola rispetto al confronto principale e rifà tutto:
gruppi, confondenti, stimatore AIPW, bootstrap per partita (2.000 repliche).
- base: il confronto principale, per riferimento;
- A: "poteva uscire" = entro 15,8 m dal punto di ricezione;
- B: le uscite già in corso contano come uscita;
- C: le 192 miste nel gruppo esce;
- D: contano anche recovery_press e counter_press;
- E: osservato contro stimato: stima separata sulle situazioni con ricevitore e
  difensori sotto soglia tutti osservati al rilascio e sulle altre, più la differenza.

Uso: python scripts/robustezza.py -> reports/robustezza.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from lib import confronto as cf  # noqa: E402
import tabella_situazioni as ts  # noqa: E402

N_BOOT = 2000
ESITI = {"perde palla": True, "gioca in avanti": True, "metri": False}
GRUPPI = ["totale", "dentro", "fascia", "arretra", "fermo", "avanza"]
ES = pd.read_csv(ROOT / "reports" / "esiti_situazioni.csv", usecols=["match_id", "event_id", "esito", "avanzamento"])


def prepara(T):
    C = cf.situazioni_confronto(T).merge(ES, how="left")
    ok = C.esito != "escluso"
    Y = {"perde palla": np.where(ok, (C.esito == "perde palla").astype(float), np.nan),
         "gioca in avanti": np.where(ok, (C.esito == "gioca in avanti").astype(float), np.nan),
         "metri": C.avanzamento.to_numpy(float)}
    tipi = {"dentro": C.tipo_corridoio == "dentro", "fascia": C.tipo_corridoio == "fascia",
            "arretra": C.tipo_ricevitore == "arretra", "fermo": C.tipo_ricevitore == "fermo",
            "avanza": C.tipo_ricevitore == "avanza"}
    return C, cf.matrice(C), Y, {k: v.to_numpy() for k, v in tipi.items()}


def stime(X, t, Y, tipi, righe):
    out = {}
    for nome, binario in ESITI.items():
        y = Y[nome][righe]
        ok = np.isfinite(y)
        Xo, to, yo = X[righe][ok], t[righe][ok], y[ok]
        psi, dentro = cf.punteggi(Xo, to, yo, cf.propensione(Xo, to), binario)
        out[(nome, "totale")] = psi.mean()
        g = {k: v[righe][ok][dentro] for k, v in tipi.items()}
        for k, m in g.items():
            out[(nome, k)] = psi[m].mean()
        out[(nome, "fascia - dentro")] = out[(nome, "fascia")] - out[(nome, "dentro")]
    return out


def riassunto(variante, base, boot, n_esce, n_tiene):
    B = pd.DataFrame(boot)
    righe = []
    for (esito, gruppo), v in base.items():
        lo, hi = np.percentile(B[(esito, gruppo)].dropna(), [2.5, 97.5])
        righe.append(dict(variante=variante, esito=esito, gruppo=gruppo, stima=v, ic_basso=lo, ic_alto=hi,
                          n_esce=n_esce, n_tiene=n_tiene))
    return righe


def variante(nome, T, rng):
    C, X, Y, tipi = prepara(T)
    t, partita = C.t.to_numpy(), C.match_id.to_numpy()
    base = stime(X, t, Y, tipi, np.arange(len(C)))
    boot = [stime(X, t, Y, tipi, cf.ricampiona_partite(partita, rng)) for _ in range(N_BOOT)]
    print(f"{nome}: {int(t.sum())} esce, {int((1 - t).sum())} tiene", flush=True)
    return riassunto(nome, base, boot, int(t.sum()), int((1 - t).sum()))


def osservato_contro_stimato(T, rng):
    C, X, Y, tipi = prepara(T)
    t, partita = C.t.to_numpy(), C.match_id.to_numpy()
    oss = (C.ricevitore_osservato & C.sotto_tutti_osservati).to_numpy()

    def tre(righe):
        a = stime(X, t, Y, tipi, righe[oss[righe]])
        b = stime(X, t, Y, tipi, righe[~oss[righe]])
        return a, b, {k: a[k] - b[k] for k in a}

    base = tre(np.arange(len(C)))
    boot = [tre(cf.ricampiona_partite(partita, rng)) for _ in range(N_BOOT)]
    righe = []
    for i, nome in enumerate(["E osservate", "E stimate", "E osservate - stimate"]):
        m = oss if i == 0 else ~oss if i == 1 else np.ones(len(C), bool)
        righe += riassunto(nome, base[i], [b[i] for b in boot], int(t[m].sum()), int((1 - t[m]).sum()))
    print(f"E: {oss.mean():.3f} delle situazioni osservate", flush=True)
    return righe


def main():
    R = pd.read_csv(ts.SITUAZIONI)
    soglia = ts.soglia_tau(R)
    rng = np.random.default_rng(20261203)
    T0 = ts.costruisci(R, soglia)
    TC = T0.assign(gruppo=T0.gruppo.replace({"mista": "esce"}))
    righe = []
    righe += variante("base", T0, rng)
    righe += variante("A soglia in metri", ts.costruisci(R, soglia, in_metri=True), rng)
    righe += variante("B già in corso come uscita", ts.costruisci(R, soglia, gia_conta=True), rng)
    righe += variante("C miste in esce", TC, rng)
    righe += variante("D tutti i tipi di uscita",
                      ts.costruisci(R, soglia, tipi=("pressure", "pressing", "recovery_press", "counter_press")), rng)
    righe += osservato_contro_stimato(T0, rng)
    pd.DataFrame(righe).to_csv(ROOT / "reports" / "robustezza.csv", index=False)
    print("scritto reports/robustezza.csv")


if __name__ == "__main__":
    main()
