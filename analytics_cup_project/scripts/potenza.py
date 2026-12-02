"""Simulazione di potenza della pista esce o tiene (plans/01, punto 7), prima dei risultati.

Le situazioni, i confondenti e chi esce sono quelli veri; gli esiti sono inventati, con un
effetto noto. Si conta quante volte lo stimatore di lib/confronto.py lo trova.

Dagli esiti veri si prendono solo grandezze di tutte le situazioni insieme, mai divise fra
esce e tiene: la quota di palle perse, la variabilità fra partite, la distribuzione dei metri.

Come si inventano gli esiti:
- palle perse: p0 = expit(a + 0,5·s + 0,3·(q² - 1) + u), p1 = p0 + Δ. s è la probabilità di
  uscita in logit, standardizzata: rende distorto il confronto senza correzione, come ci si
  aspetta nei dati veri. q è la profondità standardizzata: q² è un pezzo che il modello
  dell'esito, lineare, non vede. u ~ N(0, σ) è uguale per tutta la partita, σ stimato dai dati;
- metri: y = 1,5·s + Δ·t + u + ε, con ε estratto dalla distribuzione vera dei metri, centrata.

Scenari:
A. stesso effetto ovunque: Δ da 0 a 8 punti (palle perse) e da 0 a 3 m (metri). Potenza sul
   totale e in ogni tipo, distorsione, copertura;
B. effetto solo quando il ricevitore arretra, h da 0 a 12 punti: potenza della differenza
   arretra - avanza;
C. copertura degli intervalli del bootstrap per partita (quelli dei risultati veri) contro
   l'errore analitico per partita, con Δ = 0 e 4 punti.
A e B usano l'errore analitico, che è veloce; C dice quanto ci si può fidare di A e B.

Uso: python scripts/potenza.py -> reports/potenza.csv, reports/potenza_bootstrap.csv
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lib import confronto as cf  # noqa: E402

N_SIM = 500
N_SIM_BOOT, N_BOOT = 200, 500
Z = 1.96

C = cf.situazioni_confronto(pd.read_csv(ROOT / "reports" / "tabella_situazioni.csv"))
X = cf.matrice(C)
T = C.t.to_numpy()
PARTITA = C.match_id.to_numpy()
E = cf.propensione(X, T)                      # non dipende dagli esiti: uguale in ogni simulazione
TIPI = {"arretra": C.tipo_ricevitore == "arretra", "fermo": C.tipo_ricevitore == "fermo",
        "avanza": C.tipo_ricevitore == "avanza", "fascia": C.tipo_corridoio == "fascia",
        "dentro": C.tipo_corridoio == "dentro", "costruzione bassa": C.tipo_fase == "costruzione bassa"}
TIPI = {k: v.to_numpy() for k, v in TIPI.items()}
LOGIT_E = np.log(E / (1 - E))
S = (LOGIT_E - LOGIT_E.mean()) / LOGIT_E.std()
Q = ((C.profondita - C.profondita.mean()) / C.profondita.std()).to_numpy()


def parametri_dai_dati():
    """Grandezze di tutte le situazioni insieme: niente è diviso fra esce e tiene."""
    es = pd.read_csv(ROOT / "reports" / "esiti_situazioni.csv", usecols=["match_id", "event_id", "esito", "avanzamento"])
    M = C[["match_id", "event_id"]].merge(es, how="left")
    ok = M.esito != "escluso"
    perde = (M.esito[ok] == "perde palla").astype(float)
    r = perde.groupby(M.match_id[ok]).agg(["mean", "size"])
    base = perde.mean()
    var_tra = max(r["mean"].var() - (base * (1 - base) / r["size"]).mean(), 0)
    sigma_logit = np.sqrt(var_tra) / (base * (1 - base))
    g = M.groupby("match_id").avanzamento.agg(["mean", "var", "size"])
    sigma_metri = np.sqrt(max(g["mean"].var() - (g["var"] / g["size"]).mean(), 0))
    rumore = (M.avanzamento - M.avanzamento.mean()).to_numpy()
    return base, sigma_logit, sigma_metri, rumore


BASE, SIGMA_LOGIT, SIGMA_METRI, RUMORE = parametri_dai_dati()
# intercetta che riporta la quota media di palle perse al valore vero
_griglia = np.linspace(-3, 0, 3001)
A = _griglia[np.argmin([abs((1 / (1 + np.exp(-(a + 0.5 * S + 0.3 * (Q ** 2 - 1))))).mean() - BASE)
                        for a in _griglia])]


def esiti_binari(delta_riga, rng):
    u = dict(zip(np.unique(PARTITA), rng.normal(0, SIGMA_LOGIT, len(np.unique(PARTITA)))))
    p0 = 1 / (1 + np.exp(-(A + 0.5 * S + 0.3 * (Q ** 2 - 1) + np.vectorize(u.get)(PARTITA))))
    p1 = np.clip(p0 + delta_riga, 0, 1)
    return rng.binomial(1, np.where(T == 1, p1, p0)).astype(float), p1 - p0


def esiti_metri(delta, rng):
    u = dict(zip(np.unique(PARTITA), rng.normal(0, SIGMA_METRI, len(np.unique(PARTITA)))))
    y = 1.5 * S + delta * T + np.vectorize(u.get)(PARTITA) + rng.choice(RUMORE, len(T))
    return y, np.full(len(T), float(delta))


def una_simulazione(y, vero, binario):
    psi, dentro = cf.punteggi(X, T, y, E, binario)
    part, v = PARTITA[dentro], vero[dentro]
    righe = []
    for nome, m in [("totale", None)] + [(k, g[dentro]) for k, g in TIPI.items()]:
        d, se = cf.media_e_errore(psi, part, m)
        vero_m = v.mean() if m is None else v[m].mean()
        righe.append(dict(gruppo=nome, stima=d, vero=vero_m, trovato=abs(d) > Z * se,
                          coperto=abs(d - vero_m) <= Z * se, ampiezza=2 * Z * se))
    d, se = cf.differenza_e_errore(psi, part, TIPI["arretra"][dentro], TIPI["avanza"][dentro])
    vero_d = v[TIPI["arretra"][dentro]].mean() - v[TIPI["avanza"][dentro]].mean()
    righe.append(dict(gruppo="arretra - avanza", stima=d, vero=vero_d, trovato=abs(d) > Z * se,
                      coperto=abs(d - vero_d) <= Z * se, ampiezza=2 * Z * se))
    ingenua = y[T == 1].mean() - y[T == 0].mean()
    return [dict(r, ingenua=ingenua if r["gruppo"] == "totale" else np.nan) for r in righe]


def scenario(nome, esito, valori, genera, binario, seme):
    righe = []
    for i, val in enumerate(valori):
        rng = np.random.default_rng([seme, i])
        for k in range(N_SIM):
            y, vero = genera(val, rng)
            righe += [dict(r, scenario=nome, esito=esito, effetto=val, sim=k) for r in una_simulazione(y, vero, binario)]
    return righe


def _boot_una(arg):
    delta, k = arg
    rng = np.random.default_rng([7, int(delta * 100), k])
    y, vero = esiti_binari(np.full(len(T), delta), rng)
    psi, dentro = cf.punteggi(X, T, y, E, True)
    d, se = cf.media_e_errore(psi, PARTITA[dentro])
    v = vero[dentro].mean()
    reps = []
    for _ in range(N_BOOT):
        idx = cf.ricampiona_partite(PARTITA, rng)
        Xb, tb = X[idx], T[idx]
        pb, _ = cf.punteggi(Xb, tb, y[idx], cf.propensione(Xb, tb), True)
        reps.append(pb.mean())
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return dict(effetto=delta, sim=k, vero=v, stima=d,
                boot_coperto=lo <= v <= hi, boot_trovato=not (lo <= 0 <= hi), boot_ampiezza=hi - lo,
                an_coperto=abs(d - v) <= Z * se, an_trovato=abs(d) > Z * se, an_ampiezza=2 * Z * se)


def main():
    print(f"{len(C)} situazioni, {len(np.unique(PARTITA))} partite | palle perse {BASE:.3f} | "
          f"σ fra partite: {SIGMA_LOGIT:.3f} in logit, {SIGMA_METRI:.2f} m | intercetta {A:.3f}")
    righe = []
    righe += scenario("A", "palle perse", [0, .02, .04, .06, .08],
                      lambda d, rng: esiti_binari(np.full(len(T), d), rng), True, 1)
    righe += scenario("A", "metri", [0, .5, 1, 1.5, 2, 3], esiti_metri, False, 2)
    righe += scenario("B", "palle perse", [0, .04, .08, .12],
                      lambda h, rng: esiti_binari(h * TIPI["arretra"], rng), True, 3)
    R = pd.DataFrame(righe)
    R.to_csv(ROOT / "reports" / "potenza.csv", index=False)
    print("scritto reports/potenza.csv:", len(R), "righe")

    lavori = [(d, k) for d in (0.0, 0.04) for k in range(N_SIM_BOOT)]
    with ProcessPoolExecutor() as ex:
        B = pd.DataFrame(list(ex.map(_boot_una, lavori, chunksize=10)))
    B.to_csv(ROOT / "reports" / "potenza_bootstrap.csv", index=False)
    print("scritto reports/potenza_bootstrap.csv:", len(B), "righe")


if __name__ == "__main__":
    main()
