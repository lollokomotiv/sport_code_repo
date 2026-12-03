"""Perché in fascia uscire non serve: analisi esplorativa (plans/01, ipotesi del 03/12/2026).

A posteriori: il risultato da spiegare è già noto. Le misure possono suggerire una
spiegazione, non dimostrarla.
- H1: nel gruppo esce, distanza fra chi esce e il ricevitore alla ricezione e momento in
  cui parte l'uscita; dentro contro fascia, medie con bootstrap per partita;
- H2-H5: differenza esce - tiene (AIPW, lib/confronto.py) dentro, in fascia e fascia -
  dentro su: gioca indietro o di lato, gioco di prima, durata del possesso, opzioni di
  passaggio alla ricezione, passaggio successivo verso il centro.

Uso: python scripts/fascia.py -> reports/fascia.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from lib import confronto as cf  # noqa: E402
from lib import data  # noqa: E402
import calcola_tau  # noqa: E402
import robustezza as rb  # noqa: E402
import tabella_situazioni as ts  # noqa: E402

N_BOOT = 2000
MISURE = {  # nome: (binaria, ipotesi)
    "gioca indietro o di lato": (True, "H2"),
    "gioco di prima": (True, "H3"),
    "durata del possesso (s)": (False, "H3"),
    "opzioni di passaggio alla ricezione": (False, "H4"),
    "passaggio successivo verso il centro": (True, "H5"),
}


def uscite_alla_ricezione(C):
    """H1: per ogni situazione esce, chi esce più vicino al ricevitore alla ricezione e quando è partito."""
    R = pd.read_csv(ts.SITUAZIONI)
    soglia = ts.soglia_tau(R)
    U = R[R.esce_volo & R.uscita_tipo.isin(ts.USCITE_PRINCIPALI) & (R.uscita_inizio - R.rilascio > 2)
          & (R.tau < soglia)]
    U = U.merge(C.loc[C.t == 1, ["match_id", "event_id", "tipo_corridoio"]])
    parti = []
    for m, g in U.groupby("match_id"):
        f0, col, X, Y, _, _ = calcola_tau.carica_tracking(m)
        i = g.ricezione.astype(int).to_numpy() - f0
        j = g.difensore.map(col).to_numpy()
        parti.append(g.assign(dist_ricezione=np.hypot(X[i, j] - g.bx, Y[i, j] - g.by),
                              partenza=(g.uscita_inizio - g.rilascio) / 10,
                              quota_volo=(g.uscita_inizio - g.rilascio) / (g.ricezione - g.rilascio)))
    U = pd.concat(parti)
    return (U.sort_values("dist_ricezione").groupby(["match_id", "event_id"], as_index=False).first()
            [["match_id", "event_id", "tipo_corridoio", "dist_ricezione", "partenza", "quota_volo"]])


def medie(H, righe_partite):
    out = {}
    for col in ["dist_ricezione", "partenza", "quota_volo"]:
        d = H.loc[righe_partite]
        a, b = d.loc[d.tipo_corridoio == "dentro", col].mean(), d.loc[d.tipo_corridoio == "fascia", col].mean()
        out.update({(col, "dentro"): a, (col, "fascia"): b, (col, "fascia - dentro"): b - a})
    return out


def misure(C):
    pp = pd.concat([data.load_dynamic_events(m).query("event_type == 'player_possession'")
                    [["match_id", "event_id", "one_touch", "duration", "n_passing_options_at_start", "end_type",
                      "player_targeted_channel_pass"]] for m in C.match_id.unique()])
    D = C.merge(pp, how="left")
    ok = (D.esito != "escluso").to_numpy()
    passaggio = (D.end_type == "pass") & D.player_targeted_channel_pass.notna()
    return {
        "gioca indietro o di lato": np.where(ok, (D.esito == "gioca indietro o di lato").astype(float), np.nan),
        "gioco di prima": D.one_touch.astype(float).to_numpy(),
        "durata del possesso (s)": D.duration.to_numpy(float),
        "opzioni di passaggio alla ricezione": D.n_passing_options_at_start.to_numpy(float),
        "passaggio successivo verso il centro": np.where(
            passaggio, (~D.player_targeted_channel_pass.fillna("").str.startswith("wide")).astype(float), np.nan),
    }


def stime(X, t, Y, tipi, righe):
    out = {}
    for nome, (binaria, _) in MISURE.items():
        y = Y[nome][righe]
        ok = np.isfinite(y)
        Xo, to, yo = X[righe][ok], t[righe][ok], y[ok]
        psi, dentro = cf.punteggi(Xo, to, yo, cf.propensione(Xo, to), binaria)
        for g in ["dentro", "fascia"]:
            out[(nome, g)] = psi[tipi[g][righe][ok][dentro]].mean()
        out[(nome, "fascia - dentro")] = out[(nome, "fascia")] - out[(nome, "dentro")]
    return out


def main():
    C, X, Y0, tipi = rb.prepara(pd.read_csv(ts.OUT))
    t, partita = C.t.to_numpy(), C.match_id.to_numpy()
    Y = misure(C)
    H = uscite_alla_ricezione(C).reset_index(drop=True)
    uniche = np.unique(partita)
    idx_c = {m: np.flatnonzero(partita == m) for m in uniche}
    idx_h = {m: np.flatnonzero(H.match_id.to_numpy() == m) for m in uniche}

    base = {**medie(H, H.index), **stime(X, t, Y, tipi, np.arange(len(C)))}
    rng = np.random.default_rng(20261206)
    boot = []
    for _ in range(N_BOOT):
        s = rng.choice(uniche, len(uniche))
        boot.append({**medie(H, np.concatenate([idx_h[m] for m in s])),
                     **stime(X, t, Y, tipi, np.concatenate([idx_c[m] for m in s]))})
    B = pd.DataFrame(boot)
    righe = []
    for (misura, gruppo), v in base.items():
        lo, hi = np.percentile(B[(misura, gruppo)].dropna(), [2.5, 97.5])
        righe.append(dict(misura=misura, gruppo=gruppo, stima=v, ic_basso=lo, ic_alto=hi))
    pd.DataFrame(righe).to_csv(ROOT / "reports" / "fascia.csv", index=False)
    H.to_csv(ROOT / "reports" / "fascia_uscite.csv", index=False)
    print(f"uscite valutate: {len(H)} | scritto reports/fascia.csv")


if __name__ == "__main__":
    main()
