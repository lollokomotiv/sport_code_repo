"""Confronto esce o tiene: stimatore AIPW e intervalli per partita.

Protocollo in plans/01, punti 4-5 (deciso il 02/12/2026). Per ogni esito y si stima

    Δ = E[y | in tutte le situazioni qualcuno esce] - E[y | in tutte nessuno esce]

a parità di confondenti, con lo stimatore doubly robust (AIPW). Per la situazione i:

    ψ_i = μ1(x_i) - μ0(x_i) + t_i (y_i - μ1(x_i)) / e(x_i) - (1 - t_i) (y_i - μ0(x_i)) / (1 - e(x_i))

e(x) è la probabilità che qualcuno esca (modello della scelta), μ1 e μ0 l'esito atteso
con e senza uscita (modello dell'esito, stimato a parte sui due gruppi). Δ è la media
delle ψ_i; la media dentro un tipo di situazione è la Δ di quel tipo. Basta che uno
dei due modelli sia giusto perché la stima sia corretta.

Le regressioni hanno una penalità ridge leggera (LAMBDA sulle colonne standardizzate).
Nel bootstrap per partita una squadra può mancare dal campione: la sua colonna resta
a zero invece di far divergere la stima.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CONTINUI = ["profondita", "distanza_dal_centro", "tau_min", "n_sotto", "lunghezza_passaggio", "volo",
            "ric_verso_la_porta", "ric_verso_la_palla", "ric_velocita"]
CATEGORICHE = ["pass_direction_received", "fase", "stato_difesa", "squadra_difesa", "squadra_attacco",
               "tipo_ricevitore", "tipo_corridoio"]
LIMITI = (0.05, 0.95)   # sovrapposizione: fuori le situazioni con e(x) oltre questi limiti
LAMBDA = 1.0


def situazioni_confronto(T: pd.DataFrame) -> pd.DataFrame:
    """Le situazioni esce + tiene con tutti i confondenti continui (ne cadono 20 su 5.383)."""
    C = T[T.gruppo.isin(["esce", "tiene"])].dropna(subset=CONTINUI).reset_index(drop=True)
    return C.assign(t=(C.gruppo == "esce").astype(float))


def matrice(C: pd.DataFrame, per_partita: bool = False) -> np.ndarray:
    """Intercetta, continui standardizzati, categoriche in dummy.

    per_partita=True è il controllo del protocollo: la partita al posto delle due squadre.
    """
    cat = [c for c in CATEGORICHE if not c.startswith("squadra")] + ["match_id"] if per_partita else CATEGORICHE
    Xc = C[CONTINUI].astype(float)
    Xc = (Xc - Xc.mean()) / Xc.std()
    Xd = pd.get_dummies(C[cat].astype(str), drop_first=True, dtype=float)
    return np.column_stack([np.ones(len(C)), Xc.to_numpy(), Xd.to_numpy()])


def _expit(z):
    return 1 / (1 + np.exp(-z))


def logistica(X, y, iterazioni=50):
    """Regressione logistica ridge (Newton). Coefficienti, intercetta non penalizzata."""
    pen = np.full(X.shape[1], LAMBDA)
    pen[0] = 0
    b = np.zeros(X.shape[1])
    b[0] = np.log(y.mean() / (1 - y.mean()))
    for _ in range(iterazioni):
        p = _expit(X @ b)
        passo = np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + np.diag(pen), X.T @ (y - p) - pen * b)
        b += passo
        if np.abs(passo).max() < 1e-8:
            break
    return b


def lineare(X, y):
    pen = np.full(X.shape[1], LAMBDA)
    pen[0] = 0
    return np.linalg.solve(X.T @ X + np.diag(pen), X.T @ y)


def propensione(X, t):
    """Probabilità che qualcuno esca, dati i confondenti."""
    return _expit(X @ logistica(X, t))


def punteggi_separati(X, t, y, e, binario):
    """Le due metà di ψ_i: esito atteso se esce (ψ1) e se non esce nessuno (ψ0).

    La media di ψ1 è l'esito stimato "in tutte le situazioni qualcuno esce", quella di ψ0
    "in tutte nessuno esce". Solo situazioni dentro i LIMITI di e. Restituisce (ψ1, ψ0, maschera).
    """
    dentro = (e >= LIMITI[0]) & (e <= LIMITI[1])
    X, t, y, e = X[dentro], t[dentro], y[dentro], e[dentro]
    if binario:
        m1, m0 = _expit(X @ logistica(X[t == 1], y[t == 1])), _expit(X @ logistica(X[t == 0], y[t == 0]))
    else:
        m1, m0 = X @ lineare(X[t == 1], y[t == 1]), X @ lineare(X[t == 0], y[t == 0])
    return m1 + t * (y - m1) / e, m0 + (1 - t) * (y - m0) / (1 - e), dentro


def punteggi(X, t, y, e, binario):
    """ψ_i dell'AIPW sulle sole situazioni dentro i LIMITI di e. Restituisce (ψ, maschera)."""
    psi1, psi0, dentro = punteggi_separati(X, t, y, e, binario)
    return psi1 - psi0, dentro


def errore_per_partita(contributi, partita):
    """Errore standard robusto per partita: i contributi si sommano dentro ogni partita.

    contributi = (ψ_i - Δ) / n per la media; per una differenza fra tipi, la differenza
    dei contributi dei due tipi. Con poche partite tende a stringere: si usa solo dove il
    bootstrap costerebbe troppo (la simulazione di potenza), e lì si controlla.
    """
    s = pd.Series(contributi).groupby(np.asarray(partita)).sum()
    g = len(s)
    return float(np.sqrt(g / (g - 1) * (s ** 2).sum()))


def media_e_errore(psi, partita, gruppo=None):
    """Δ (sul totale o dentro un tipo) e il suo errore per partita."""
    m = np.ones(len(psi), bool) if gruppo is None else np.asarray(gruppo)
    d = psi[m].mean()
    return d, errore_per_partita(np.where(m, psi - d, 0) / m.sum(), partita)


def differenza_e_errore(psi, partita, a, b):
    """Δ nel tipo a meno Δ nel tipo b, con il suo errore per partita."""
    a, b = np.asarray(a), np.asarray(b)
    da, db = psi[a].mean(), psi[b].mean()
    c = np.where(a, psi - da, 0) / a.sum() - np.where(b, psi - db, 0) / b.sum()
    return da - db, errore_per_partita(c, partita)


def ricampiona_partite(partita, rng):
    """Indici di un campione bootstrap: le partite estratte con reinserimento, tutte le loro righe."""
    partita = np.asarray(partita)
    uniche = np.unique(partita)
    scelte = rng.choice(uniche, len(uniche), replace=True)
    return np.concatenate([np.flatnonzero(partita == m) for m in scelte])
