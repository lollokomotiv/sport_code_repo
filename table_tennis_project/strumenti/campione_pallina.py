"""Sceglie gli impatti su cui etichettare la pallina con `strumenti/pallina.html`.

Per ogni video etichettato prende a caso N impatti, metà del giocatore vicino e metà
del lontano, e per ogni frame entro ±0,1 s dall'impatto scrive dove sta il polso della
racchetta di chi colpisce, dalla posa di `prototipi/posa_23.py`. La pagina centra lì
l'ingrandimento: la pallina è larga 7-9 px.

Come OSAI per OpenTTGames, la pallina si etichetta solo in finestre brevi intorno agli
eventi, non su tutta la partita.

Uso:
    .venv/bin/python strumenti/campione_pallina.py wYaeuTV10cQ 36UVrPFg9rg
Scrive data/pallina/<video>_campione.json.
"""

import json
import random
import sys
from pathlib import Path

import numpy as np

PROGETTO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROGETTO))

from lib.etichette import ricava  # noqa: E402

PER_GIOCATORE = 25
MEZZA_FINESTRA_S = 0.1
SEME = 23
# COCO: 9 polso sinistro, 10 destro
POLSO = {"destro": 10, "mancino": 9}


def campione(video_id: str) -> dict:
    etichette = json.loads((PROGETTO / "data/labels" / f"{video_id}.json").read_text())
    posa = np.load(PROGETTO / "data/posa" / f"{video_id}.npz")
    fps = float(posa["fps"])
    mezza = int(round(MEZZA_FINESTRA_S * fps))
    ricavato = ricava(etichette)
    mano = etichette["imp"]["mano"]

    impatti = {"vicino": [], "lontano": []}
    for s, r in zip(etichette["scambi"], ricavato["scambi"]):
        for c, cr in zip(s["colpi"], r["colpi"]):
            impatti[c["giocatore"]].append((c, mano[cr["giocatore"]]))

    caso = random.Random(SEME)
    scelti = []
    for g, lista in impatti.items():
        for c, m in caso.sample(lista, min(PER_GIOCATORE, len(lista))):
            centro = int(round(c["t"] * fps))
            frame = []
            for f in range(centro - mezza, centro + mezza + 1):
                p = posa[f"{g}_punti"][f, POLSO[m]]
                r = posa[f"{g}_riquadro"][f]
                visto = not np.isnan(p).any()
                frame.append({"frame": f, "polso": [round(float(p[0]), 1), round(float(p[1]), 1)] if visto else None,
                              "altezza": round(float(r[3] - r[1]), 1) if visto else None})
            scelti.append({"id": c["id"], "t": c["t"], "frame": centro, "giocatore": g, "lato": c["lato"],
                           "tipo": c["tipo"], "frames": frame})
    scelti.sort(key=lambda x: x["t"])
    return {"versione": 1, "video": video_id, "fps": fps, "mezza_finestra": mezza, "seme": SEME, "impatti": scelti}


if __name__ == "__main__":
    cartella = PROGETTO / "data/pallina"
    cartella.mkdir(exist_ok=True)
    for v in sys.argv[1:]:
        dati = campione(v)
        (cartella / f"{v}_campione.json").write_text(json.dumps(dati, indent=1))
        n = sum(len(i["frames"]) for i in dati["impatti"])
        print(f"{v}: {len(dati['impatti'])} impatti, {n} frame")
