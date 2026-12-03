"""Quanto pesano gli intercetti sul confronto esce o tiene (plans/01, protocollo del 02/12/2026).

Il confronto principale conta solo i passaggi arrivati. Qui si aggiungono gli intercetti
come palle perse senza giocata in avanti. Chi esce negli intercetti non si vede, quindi
si fa variare k = r0 / r1, quante volte più spesso si intercetta quando nessuno esce
(r0) rispetto a quando qualcuno esce (r1), tenendo fissa la quota osservata
r = π r1 + (1 - π) r0 (π = quota di "esce" fra i riusciti):

    palle perse     = r1 - r0 + (1 - r1) μ1 - (1 - r0) μ0
    giocate avanti  = (1 - r1) q1 - (1 - r0) q0

μ e q sono le stime AIPW "tutti escono" / "nessuno esce" sui passaggi arrivati. La quota
r viene da reports/intercetti.csv (sostituto del punto di ricezione, corridoio del
destinatario al passaggio). Bootstrap per partita: riusciti e intercetti insieme.

Uso: python scripts/intercetti_sensibilita.py -> reports/intercetti_sensibilita.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from lib import confronto as cf  # noqa: E402
import robustezza as rb  # noqa: E402

N_BOOT = 2000
K = np.exp(np.linspace(np.log(0.25), np.log(4), 41))   # K[20] = 1
ESITI = {"perde palla": True, "gioca in avanti": True}
GRUPPI = ["totale", "dentro", "fascia"]


def conteggi_intercetti():
    """Per partita e corridoio: riusciti e intercettati con un difensore sotto soglia (sostituto)."""
    P = pd.read_csv(ROOT / "reports" / "intercetti.csv").query("sotto_sostituto")
    n = P.groupby(["match_id", "tipo_corridoio", "esito_passaggio"]).size().unstack(fill_value=0)
    return n.reindex(columns=["riuscito", "intercettato"], fill_value=0)


def quota(n, partite):
    """r per gruppo sulle partite estratte (con ripetizione)."""
    peso = pd.Series(partite).value_counts()
    m = n.reset_index().assign(w=lambda d: d.match_id.map(peso).fillna(0))
    out = {}
    for g in GRUPPI:
        s = m if g == "totale" else m[m.tipo_corridoio == g]
        i, r = (s.intercettato * s.w).sum(), (s.riuscito * s.w).sum()
        out[g] = i / (i + r)
    return out


def estese(X, t, Y, tipi, righe, r):
    out = {}
    for nome, binario in ESITI.items():
        y = Y[nome][righe]
        ok = np.isfinite(y)
        Xo, to, yo = X[righe][ok], t[righe][ok], y[ok]
        psi1, psi0, dentro = cf.punteggi_separati(Xo, to, yo, cf.propensione(Xo, to), binario)
        td = to[dentro]
        for g in GRUPPI:
            m = np.ones(len(td), bool) if g == "totale" else tipi[g][righe][ok][dentro]
            mu1, mu0, pi = psi1[m].mean(), psi0[m].mean(), td[m].mean()
            r1 = r[g] / (pi + (1 - pi) * K)
            r0 = K * r1
            if nome == "perde palla":
                out[(nome, g)] = r1 - r0 + (1 - r1) * mu1 - (1 - r0) * mu0
            else:
                out[(nome, g)] = (1 - r1) * mu1 - (1 - r0) * mu0
        out[(nome, "fascia - dentro")] = out[(nome, "fascia")] - out[(nome, "dentro")]
    return out


def main():
    C, X, Y, tipi = rb.prepara(pd.read_csv(ROOT / "reports" / "tabella_situazioni.csv"))
    t, partita = C.t.to_numpy(), C.match_id.to_numpy()
    n = conteggi_intercetti()
    uniche = np.unique(partita)
    r_base = quota(n, uniche)
    base = estese(X, t, Y, tipi, np.arange(len(C)), r_base)

    rng = np.random.default_rng(20261204)
    boot = []
    for _ in range(N_BOOT):
        scelte = rng.choice(uniche, len(uniche), replace=True)
        righe = np.concatenate([np.flatnonzero(partita == m) for m in scelte])
        boot.append(estese(X, t, Y, tipi, righe, quota(n, scelte)))

    righe = []
    for chiave, v in base.items():
        B = np.vstack([b[chiave] for b in boot])
        lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
        for j, k in enumerate(K):
            righe.append(dict(esito=chiave[0], gruppo=chiave[1], k=k, stima=100 * v[j],
                              ic_basso=100 * lo[j], ic_alto=100 * hi[j]))
    out = pd.DataFrame(righe)
    out.to_csv(ROOT / "reports" / "intercetti_sensibilita.csv", index=False)
    print("quota di intercetti r:", {g: round(v, 3) for g, v in r_base.items()})
    print("scritto reports/intercetti_sensibilita.csv")


if __name__ == "__main__":
    main()
