"""PROTOTIPO usa e getta per la issue #23: senza allenare niente, la pallina si vede?
E le rotture della sua traiettoria cadono sugli impatti?

Un rilevatore "stupido" per capire quanto è difficile la pallina in questi video, prima
di decidere se adattare un modello tipo TrackNet. Gira solo dentro gli scambi
etichettati, da 1 s prima del primo colpo alla fine segnata.

Regole fissate prima di guardare i risultati:
- zona: il riquadro che contiene il tavolo allargato (x da -2,5 a 5,24 m, y da -2 a
  3,5 m sul piano del tavolo), alzato del 60% della sua altezza perché la pallina vola
  sopra il tavolo;
- candidati: differenza su tre frame in grigio (minimo tra |f - f prima| e
  |f - f dopo|, sopra 20), macchie connesse con area tra 6 e 400 px. La pallina è
  larga 7-9 px; in volo diventa una striscia;
- tracce: collegamento frame per frame col candidato più vicino alla posizione prevista
  (ultima + velocità), entro 40 px se la velocità è nota, entro 150 px al secondo punto;
  una traccia si chiude dopo 2 frame senza candidato. Si tengono le tracce di almeno 4
  punti con velocità mediana >= 5 px/frame;
- rottura: in un punto della traccia la direzione tra i due punti prima e i due dopo
  cambia di più di 45°, oppure la velocità più che raddoppia o si dimezza; rotture a
  meno di 3 frame si fondono;
- una rottura è un impatto del giocatore il cui polso della racchetta è entro metà
  della sua altezza dalla pallina; altrimenti è un rimbalzo o rumore e si scarta;
- pallina vista all'impatto: un candidato entro 0,35 altezze del giocatore dal polso
  della racchetta, in un frame entro ±3 dall'impatto etichettato. Controllo: la stessa
  misura 0,4 s prima dell'impatto, quando la pallina è ancora lontana dalla racchetta.
  Se le due misure sono simili, i candidati vicino al polso sono il braccio o la
  racchetta in movimento, non la pallina.

Uso:
    .venv/bin/python prototipi/pallina_23.py
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROGETTO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROGETTO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import impatti_23 as posa_  # noqa: E402
from lib.impatti import abbina  # noqa: E402
from posa_23 import geometria  # noqa: E402

SOGLIA_DIFF = 20
AREA = (6, 400)
RAGGIO_NOTO, RAGGIO_NUOVO = 40, 150
BUCO_TRACCIA = 2
PUNTI_MIN, VEL_MIN = 4, 5
ANGOLO, RAPPORTO = 45, 2.0
VICINO_POLSO_ROTTURA, VICINO_POLSO_VISTA = 0.5, 0.35
FRAME_VISTA = 3
CONTROLLO_S = 0.4


def zona(etichette, larghezza, altezza):
    omografia = geometria(etichette["imp"]["angoli"], larghezza, altezza)
    inversa = np.linalg.inv(omografia)
    angoli = np.float32([[-2.5, -2], [-2.5, 3.5], [5.24, 3.5], [5.24, -2]]).reshape(-1, 1, 2)
    p = cv2.perspectiveTransform(angoli, inversa).reshape(-1, 2)
    x0, y0 = np.clip(p.min(0), 0, None)
    x1, y1 = p.max(0)
    y0 = max(0, y0 - 0.6 * (y1 - y0))
    return int(x0), int(y0), int(min(x1, larghezza)), int(min(y1, altezza))


def candidati(prima, ora, dopo):
    movimento = np.minimum(cv2.absdiff(ora, prima), cv2.absdiff(ora, dopo)) > SOGLIA_DIFF
    n, _, statistiche, centri = cv2.connectedComponentsWithStats(movimento.astype(np.uint8), connectivity=8)
    tieni = (statistiche[1:, cv2.CC_STAT_AREA] >= AREA[0]) & (statistiche[1:, cv2.CC_STAT_AREA] <= AREA[1])
    return centri[1:][tieni]


def tracce(per_frame):
    """per_frame: lista di (indice del frame, centri). Restituisce liste di (frame, x, y)."""
    attive, chiuse = [], []
    for f, centri in per_frame:
        liberi = list(range(len(centri)))
        for traccia in sorted(attive, key=len, reverse=True):
            ultimo_f, x, y = traccia[-1]
            if len(traccia) >= 2:
                _, xp, yp = traccia[-2]
                passi = f - ultimo_f
                atteso, raggio = np.array([x + (x - xp) * passi, y + (y - yp) * passi]), RAGGIO_NOTO
            else:
                atteso, raggio = np.array([x, y]), RAGGIO_NUOVO
            if not liberi:
                continue
            d = np.linalg.norm(centri[liberi] - atteso, axis=1)
            j = int(np.argmin(d))
            if d[j] <= raggio:
                k = liberi.pop(j)
                traccia.append((f, *centri[k]))
        for k in liberi:
            attive.append([(f, *centri[k])])
        ancora = []
        for traccia in attive:
            (chiuse if f - traccia[-1][0] > BUCO_TRACCIA else ancora).append(traccia)
        attive = ancora
    tutte = chiuse + attive
    buone = []
    for t in tutte:
        if len(t) < PUNTI_MIN:
            continue
        a = np.array(t)
        v = np.linalg.norm(np.diff(a[:, 1:], axis=0), axis=1) / np.diff(a[:, 0])
        if np.median(v) >= VEL_MIN:
            buone.append(a)
    return buone


def rotture(traccia):
    out = []
    for k in range(2, len(traccia) - 2):
        prima = (traccia[k, 1:] - traccia[k - 2, 1:]) / (traccia[k, 0] - traccia[k - 2, 0])
        dopo = (traccia[k + 2, 1:] - traccia[k, 1:]) / (traccia[k + 2, 0] - traccia[k, 0])
        vp, vd = np.linalg.norm(prima), np.linalg.norm(dopo)
        if vp == 0 or vd == 0:
            continue
        angolo = np.degrees(np.arccos(np.clip(prima @ dopo / (vp * vd), -1, 1)))
        if angolo > ANGOLO or vd / vp > RAPPORTO or vp / vd > RAPPORTO:
            if out and traccia[k, 0] - out[-1][0] < 3:
                continue
            out.append(traccia[k])
    return out


def polso(posa, g, mano, f):
    p = posa[f"{g}_punti"][f, posa_.PUNTI[mano][0]]
    r = posa[f"{g}_riquadro"][f]
    return p, r[3] - r[1]


def analizza(video_id):
    etichette, posa = posa_.carica(video_id)
    fps = float(posa["fps"])
    cap = cv2.VideoCapture(str(PROGETTO / f"data/raw/youtube_{video_id}/{video_id}.mp4"))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    x0, y0, x1, y1 = zona(etichette, w, h)
    veri = posa_.impatti_veri(etichette)
    # La mano di chi gioca vicino o lontano: in questi video sono tutti destri, ma si
    # prende comunque quella del colpo.
    mano_di = {g: {x: m for x, m in lista} for g, lista in veri.items()}

    per_frame = []
    inizio = time.time()
    for a, b in posa_.finestre(etichette):
        f0, f1 = max(0, int(a * fps) - 1), int(b * fps) + 1
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        grigi = []
        for f in range(f0, f1 + 1):
            ok, frame = cap.read()
            if not ok:
                break
            grigi.append(cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY))
        for k in range(1, len(grigi) - 1):
            c = candidati(grigi[k - 1], grigi[k], grigi[k + 1])
            per_frame.append((f0 + k, c + [x0, y0]))
    durata = time.time() - inizio
    candidati_di = dict(per_frame)

    def vista(g, t):
        f = int(round(t * fps))
        trovata = False
        for ff in range(f - FRAME_VISTA, f + FRAME_VISTA + 1):
            if ff not in candidati_di or not len(candidati_di[ff]):
                continue
            p, alt = polso(posa, g, mano_di[g][t], ff)
            if np.isnan(p).any():
                continue
            if (np.linalg.norm(candidati_di[ff] - p, axis=1) <= VICINO_POLSO_VISTA * alt).any():
                trovata = True
        return trovata

    righe = {}
    for g, lista in veri.items():
        n = len(lista)
        all_impatto = sum(vista(g, t) for t, _ in lista)
        # Il controllo usa gli stessi istanti spostati indietro: la mano resta quella del colpo.
        mano_di[g].update({t - CONTROLLO_S: m for t, m in lista})
        controllo = sum(vista(g, t - CONTROLLO_S) for t, _ in lista)
        righe[g] = (all_impatto, controllo, n)

    buone = tracce(per_frame)
    eventi = {g: [] for g in veri}
    for traccia in buone:
        for f, x, y in rotture(traccia):
            f = int(f)
            migliore = None
            for g in veri:
                for mano in set(mano_di[g].values()):
                    p, alt = polso(posa, g, mano, f)
                    if np.isnan(p).any():
                        continue
                    d = np.linalg.norm(np.array([x, y]) - p) / alt
                    if d <= VICINO_POLSO_ROTTURA and (migliore is None or d < migliore[0]):
                        migliore = (d, g)
            if migliore:
                eventi[migliore[1]].append(f / fps)
    risultati = {g: abbina(sorted(set(eventi[g])), [t for t, _ in veri[g]]) for g in veri}
    n_cand = np.mean([len(c) for _, c in per_frame])
    return righe, risultati, len(buone), n_cand, len(per_frame), durata


def main():
    for v in posa_.VIDEO:
        righe, risultati, n_tracce, n_cand, n_frame, durata = analizza(v)
        print(f"{v}: {n_frame} frame negli scambi in {durata / 60:.1f} min, {n_cand:.1f} candidati per frame, {n_tracce} tracce")
        for g, (vista, controllo, n) in righe.items():
            print(f"  {g}: candidato vicino al polso all'impatto {vista}/{n}, controllo 0,4 s prima {controllo}/{n}")
        for g, r in risultati.items():
            print(f"  {g}: rotture vicino al polso entro ±100 ms: {posa_.riga(r)}")


if __name__ == "__main__":
    main()
