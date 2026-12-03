"""Stima di k dal tracking (plans/01, protocollo fissato il 03/12/2026).

k = r0 / r1: quante volte più spesso si intercetta quando nessuno esce. Regola (decisa
con l'utente): chi si muove verso il pallone e lo prende è uscito; chi se lo trova
addosso restando sulla linea ha tenuto. Stessa regola su riusciti e intercetti:
- fine del volo: primo frame oltre 2 dal rilascio con il pallone entro 1,5 m da chi lo
  prende; se non c'è, l'inizio del suo possesso;
- punto d'arrivo: il pallone a fine volo;
- difensori valutati: sotto soglia secondo il sostituto (scripts/intercetti.py), più
  sempre chi intercetta;
- velocità di avvicinamento: riduzione della distanza dal punto d'arrivo fra 2 frame
  dopo il rilascio e la fine del volo, diviso il tempo; punteggio = il massimo;
- soglia tarata sui riusciti del confronto (esce contro tiene di SkillCorner) con
  sensibilità + specificità - 1 massima. Stop se l'AUC è sotto 0,80.
Varianti: (a) chi intercetta non aggiunto se non era sotto soglia; (b) fine del volo
all'inizio del possesso.

Uso: python scripts/stima_k.py -> reports/stima_k_passaggi.csv, reports/stima_k.csv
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

RAGGIO = 1.5        # m: pallone "toccato" da chi lo prende
FINESTRA_MIN = 2    # frame: finestre più corte escluse
N_BOOT = 2000
GRUPPI = ["totale", "dentro", "fascia"]


def carica_palla(match_id, f0, n):
    BX, BY = np.full(n, np.nan), np.full(n, np.nan)
    for fr in data.iter_tracking(match_id):
        b = fr.get("ball_data") or {}
        if b.get("x") is not None:
            BX[fr["frame"] - f0], BY[fr["frame"] - f0] = b["x"], b["y"]
    return BX, BY


def avvicinamento(j, a, c, ex, ey, X, Y):
    """Velocità con cui il difensore in colonna j riduce la distanza da (ex, ey) fra i frame a e c."""
    d0 = np.hypot(X[a, j] - ex, Y[a, j] - ey)
    d1 = np.hypot(X[c, j] - ex, Y[c, j] - ey)
    return (d0 - d1) / ((c - a) / 10)


def partita(match_id, P, soglia):
    meta = data.load_match_meta(match_id)
    squadra = {p["id"]: p["team_id"] for p in meta["players"]}
    portieri = {p["id"] for p in meta["players"] if p["player_role"]["acronym"] == "GK"}
    inizio = data.load_dynamic_events(match_id).set_index("event_id").frame_start
    f0, col, X, Y, _, periodo = calcola_tau.carica_tracking(match_id)
    VX, VY = calcola_tau.velocita_per_periodo(X, Y, periodo)
    BX, BY = carica_palla(match_id, f0, len(periodo))

    righe = []
    for r in P.itertuples():
        ir, a = int(r.rilascio) - f0, int(r.rilascio) - f0 + 2
        fp = int(inizio[r.evento_dopo]) - f0                    # inizio del possesso di chi prende
        chi = int(r.ricevitore) if r.esito_passaggio == "riuscito" else int(r.intercettore)
        jc, jd = col[chi], col[int(r.destinatario)]
        dif = [d for d, t in squadra.items()
               if t != r.squadra_attacco and d not in portieri and d in col and np.isfinite(X[ir, col[d]])]
        j = [col[d] for d in dif]
        tau = tempi_vett(np.column_stack([X[ir, j], Y[ir, j]]), np.column_stack([VX[ir, j], VY[ir, j]]),
                         np.tile([X[ir, jd], Y[ir, jd]], (len(j), 1)))
        sotto = {d for d, s in zip(dif, tau < soglia) if s}
        out = dict(match_id=match_id, evento_dopo=r.evento_dopo, esito_passaggio=r.esito_passaggio,
                   tipo_corridoio=r.tipo_corridoio, intercettore_sotto=chi in sotto)

        valutati = sotto | ({chi} if r.esito_passaggio == "intercettato" and chi in dif else set())

        def velocita(c):
            """Avvicinamento di ogni difensore valutato, con fine del volo al frame c."""
            if c - a < FINESTRA_MIN:
                return {}
            ex, ey = (BX[c], BY[c]) if np.isfinite(BX[c]) else (X[c, jc], Y[c, jc])
            v = {d: avvicinamento(col[d], a, c, ex, ey, X, Y) for d in valutati}
            return {d: s for d, s in v.items() if np.isfinite(s)}

        fr = np.arange(a + 1, fp + 1)
        vicino = np.flatnonzero(np.hypot(BX[fr] - X[fr, jc], BY[fr] - Y[fr, jc]) < RAGGIO)
        c = int(fr[vicino[0]]) if len(vicino) else fp
        v, vb = velocita(c), velocita(fp)
        solo_sotto = [s for d, s in v.items() if d in sotto]
        out.update(contatto_da_palla=bool(len(vicino)), finestra=(c - a) / 10, finestra_b=(fp - a) / 10,
                   punteggio=max(v.values()) if v else np.nan,
                   punteggio_a=max(solo_sotto) if solo_sotto else np.nan,
                   punteggio_b=max(vb.values()) if vb else np.nan,
                   vel_intercettore=v.get(chi, np.nan) if r.esito_passaggio == "intercettato" else np.nan)
        righe.append(out)
    return pd.DataFrame(righe)


def auc(s, y):
    rk = pd.Series(s).rank().to_numpy()
    n1, n0 = y.sum(), (~y).sum()
    return (rk[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def soglia_youden(s, y):
    o = np.argsort(-s)
    s, y = s[o], y[o]
    tpr, fpr = np.cumsum(y) / y.sum(), np.cumsum(~y) / (~y).sum()
    ultimo = np.r_[s[1:] != s[:-1], True]            # una soglia per valore distinto
    i = np.argmax(np.where(ultimo, tpr - fpr, -np.inf))
    return s[i], tpr[i], 1 - fpr[i]


def stima(D, col):
    """Taratura sui riusciti del confronto, poi k per gruppo. D: righe (anche ripetute)."""
    ok = D[col].notna().to_numpy()
    cal = ok & D.t.notna().to_numpy()
    s, y = D[col].to_numpy()[cal], D.t.to_numpy()[cal].astype(bool)
    v, sens, spec = soglia_youden(s, y)
    esce = D[col].to_numpy() >= v
    inter = (D.esito_passaggio == "intercettato").to_numpy()
    out = dict(auc=auc(s, y), soglia=v, sensibilita=sens, specificita=spec,
               esclusi=int((~ok).sum()))
    for g in GRUPPI:
        m = ok & (np.ones(len(D), bool) if g == "totale" else (D.tipo_corridoio == g).to_numpy())
        r1 = (inter & esce & m).sum() / (esce & m).sum()
        r0 = (inter & ~esce & m).sum() / (~esce & m).sum()
        out.update({f"r1_{g}": r1, f"r0_{g}": r0, f"k_{g}": r0 / r1,
                    f"inter_esce_{g}": int((inter & esce & m).sum()),
                    f"inter_tiene_{g}": int((inter & ~esce & m).sum())})
    return out


def main():
    R = pd.read_csv(ts.SITUAZIONI, usecols=["match_id", "event_id", "esce_volo", "uscita_tipo", "tau"])
    soglia = ts.soglia_tau(R)
    P = pd.read_csv(ROOT / "reports" / "intercetti.csv").query("sotto_sostituto")
    ids = [m["id"] for m in json.load(open(data.DATA / "matches.json"))]
    parti = []
    for i, m in enumerate(ids, 1):
        parti.append(partita(m, P[P.match_id == m], soglia))
        print(f"{i:2d}/{len(ids)} partita {m}", flush=True)
    D = pd.concat(parti, ignore_index=True)
    T = pd.read_csv(ts.OUT, usecols=["match_id", "event_id", "gruppo"])
    T = T[T.gruppo.isin(["esce", "tiene"])].assign(t=lambda d: (d.gruppo == "esce").astype(float))
    D = D.merge(T[["match_id", "event_id", "t"]], how="left", left_on=["match_id", "evento_dopo"],
                right_on=["match_id", "event_id"]).drop(columns="event_id")
    D.loc[D.esito_passaggio == "intercettato", "t"] = np.nan
    D.to_csv(ROOT / "reports" / "stima_k_passaggi.csv", index=False)

    partite = D.match_id.to_numpy()
    uniche = np.unique(partite)
    indici = {m: np.flatnonzero(partite == m) for m in uniche}
    rng = np.random.default_rng(20261205)
    righe = []
    for variante, col in [("base", "punteggio"), ("a: intercettore solo se sotto", "punteggio_a"),
                          ("b: fine all'inizio del possesso", "punteggio_b")]:
        base = stima(D, col)
        boot = pd.DataFrame([stima(D.iloc[np.concatenate([indici[m] for m in rng.choice(uniche, len(uniche))])], col)
                             for _ in range(N_BOOT)])
        for chiave, v in base.items():
            lo, hi = np.percentile(boot[chiave], [2.5, 97.5])
            righe.append(dict(variante=variante, misura=chiave, stima=v, ic_basso=lo, ic_alto=hi))
        print(f"{variante}: AUC {base['auc']:.3f}, soglia {base['soglia']:.2f} m/s, k totale {base['k_totale']:.2f}",
              flush=True)
    pd.DataFrame(righe).to_csv(ROOT / "reports" / "stima_k.csv", index=False)
    print("scritti reports/stima_k_passaggi.csv, reports/stima_k.csv")


if __name__ == "__main__":
    main()
