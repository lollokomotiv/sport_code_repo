"""PROTOTIPO usa e getta per la issue #23: la posa vede gli impatti? E la baseline del
polso quanti ne trova?

Legge la posa di `posa_23.py` (data/posa/) e le etichette (data/labels/).

Regole fissate prima di guardare i risultati:
- polso e gomito della racchetta: destro per un destro, sinistro per un mancino, dalla
  mano di A e B nell'impostazione;
- copertura: un impatto etichettato è visto se nel frame più vicino il suo giocatore è
  stato scelto e polso e gomito della racchetta hanno punteggio >= 0,3;
- baseline: velocità del polso della racchetta in altezze del giocatore al secondo
  (l'altezza è la mediana del riquadro: così vicino e lontano sono confrontabili),
  buchi fino a 0,1 s riempiti a linea, picchi a distanza >= 0,3 s per giocatore;
- si misura dentro gli scambi etichettati, da 1 s prima del primo colpo alla fine
  segnata. Fuori dagli scambi è compito della segmentazione;
- abbinamento di `lib.impatti`: ±100 ms, uno a uno dal più vicino;
- la soglia sui picchi si sceglie sul primo video (massimo F1 sul vicino) e si applica
  al secondo; si riporta anche la curva per soglie;
- "al massimo il 10% di falsi" di ADR-0005 si legge come falsi / impatti predetti.

Uso:
    .venv/bin/python prototipi/impatti_23.py
"""

import json
import sys
from pathlib import Path

import numpy as np

PROGETTO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROGETTO))

from lib.etichette import ricava  # noqa: E402
from lib.impatti import abbina  # noqa: E402

VIDEO = ["wYaeuTV10cQ", "36UVrPFg9rg"]
GIOCATORI = ("vicino", "lontano")
# COCO: 7 gomito sinistro, 8 destro, 9 polso sinistro, 10 destro
PUNTI = {"destro": (10, 8), "mancino": (9, 7)}
SOGLIA_PUNTO = 0.3
BUCO_MAX = 0.1
DISTANZA_PICCHI = 0.3
SOGLIE = [0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8]


def carica(video_id):
    etichette = json.loads((PROGETTO / "data/labels" / f"{video_id}.json").read_text())
    posa = np.load(PROGETTO / "data/posa" / f"{video_id}.npz")
    return etichette, posa


def impatti_veri(etichette):
    """Per giocatore vicino/lontano: istante e mano di ogni impatto etichettato."""
    ricavato = ricava(etichette)
    mano = etichette["imp"]["mano"]
    veri = {g: [] for g in GIOCATORI}
    for s, r in zip(etichette["scambi"], ricavato["scambi"]):
        for c, cr in zip(s["colpi"], r["colpi"]):
            veri[c["giocatore"]].append((c["t"], mano[cr["giocatore"]]))
    return veri


def finestre(etichette):
    return [(s["colpi"][0]["t"] - 1.0, s["t_fine"]) for s in etichette["scambi"] if s["colpi"] and s["t_fine"]]


def dentro(t, finestre_):
    return any(a <= t <= b for a, b in finestre_)


def copertura(etichette, posa):
    fps = float(posa["fps"])
    righe = {}
    for g, lista in impatti_veri(etichette).items():
        punteggi = posa[f"{g}_punteggi"]
        scelto = ~np.isnan(posa[f"{g}_riquadro"][:, 0])
        visti = 0
        for t, mano in lista:
            i = min(int(round(t * fps)), len(scelto) - 1)
            polso, gomito = PUNTI[mano]
            if scelto[i] and punteggi[i, polso] >= SOGLIA_PUNTO and punteggi[i, gomito] >= SOGLIA_PUNTO:
                visti += 1
        righe[g] = (visti, len(lista), int(scelto.sum()), len(scelto))
    return righe


def velocita(posa, g, mano, fps):
    polso = PUNTI[mano][0]
    p = posa[f"{g}_punti"][:, polso].astype(float)
    p[posa[f"{g}_punteggi"][:, polso] < SOGLIA_PUNTO] = np.nan
    riquadro = posa[f"{g}_riquadro"]
    altezza = np.nanmedian(riquadro[:, 3] - riquadro[:, 1])
    # Riempie a linea solo i buchi brevi: un buco lungo resta NaN e non fa picchi.
    massimo = int(round(BUCO_MAX * fps))
    for k in range(2):
        x = p[:, k]
        nan = np.isnan(x)
        indici = np.arange(len(x))
        if (~nan).sum() < 2:
            continue
        pieno = np.interp(indici, indici[~nan], x[~nan])
        inizio = None
        for i, n in enumerate(np.append(nan, False)):
            if n and inizio is None:
                inizio = i
            elif not n and inizio is not None:
                if i - inizio <= massimo and inizio > 0:
                    x[inizio:i] = pieno[inizio:i]
                inizio = None
    v = np.linalg.norm(np.diff(p, axis=0), axis=1) * fps / altezza
    return np.append(v, np.nan)


def picchi(v, fps, soglia):
    distanza = int(round(DISTANZA_PICCHI * fps))
    candidati = [i for i in range(1, len(v) - 1)
                 if v[i] >= soglia and v[i] >= v[i - 1] and v[i] > v[i + 1]]
    # Dal più alto: un picco toglie quelli più bassi entro la distanza minima.
    tenuti, occupato = [], np.zeros(len(v), bool)
    for i in sorted(candidati, key=lambda i: -v[i]):
        if not occupato[i]:
            tenuti.append(i)
            occupato[max(0, i - distanza):i + distanza + 1] = True
    return sorted(tenuti)


def baseline(etichette, posa, soglia):
    fps = float(posa["fps"])
    t = posa["t"]
    f = finestre(etichette)
    veri = impatti_veri(etichette)
    risultati = {}
    for g in GIOCATORI:
        # La mano del giocatore vicino cambia col set: si usa quella del primo impatto
        # di ogni finestra, che è la sua in quello scambio.
        mani = {mano for _, mano in veri[g]}
        predetti = []
        for mano in mani:
            v = velocita(posa, g, mano, fps)
            tempi_mano = [x for x, m in veri[g] if m == mano]
            finestre_mano = [w for w in f if any(w[0] <= x <= w[1] for x in tempi_mano)]
            predetti += [t[i] for i in picchi(v, fps, soglia) if dentro(t[i], finestre_mano)]
        risultati[g] = abbina(sorted(predetti), [x for x, _ in veri[g]])
    return risultati


def f1(r):
    tp = len(r.trovati)
    return 2 * tp / (2 * tp + len(r.mancati) + len(r.falsi)) if tp else 0.0


def riga(r):
    tp, fn, fp = len(r.trovati), len(r.mancati), len(r.falsi)
    scarto = np.median(r.scarti) * 1000 if r.scarti else float("nan")
    return f"trovati {tp}/{tp + fn}, falsi {fp}/{tp + fp}, scarto mediano {scarto:+.0f} ms"


def main():
    dati = {v: carica(v) for v in VIDEO}
    print("COPERTURA della posa negli istanti degli impatti etichettati")
    for v, (e, p) in dati.items():
        for g, (visti, n, scelti, frame) in copertura(e, p).items():
            print(f"  {v} {g}: polso e gomito visti {visti}/{n}; giocatore scelto in {scelti}/{frame} frame")

    print("\nBASELINE picco del polso, curva per soglia (altezze/s)")
    curve = {}
    for v, (e, p) in dati.items():
        for s in SOGLIE:
            curve[v, s] = baseline(e, p, s)
            print(f"  {v} soglia {s:>4}: " + " | ".join(f"{g} {riga(curve[v, s][g])}" for g in GIOCATORI))

    scelta = max(SOGLIE, key=lambda s: f1(curve[VIDEO[0], s]["vicino"]))
    print(f"\nSoglia scelta sul primo video (F1 massimo sul vicino): {scelta}")
    for v in VIDEO:
        r = curve[v, scelta]
        print(f"  {v}: " + " | ".join(f"{g} {riga(r[g])}" for g in GIOCATORI))


if __name__ == "__main__":
    main()
