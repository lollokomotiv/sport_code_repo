"""PROTOTIPO usa e getta per la issue #23: posa dei due giocatori in ogni frame.

Per ogni frame: persone col rilevatore leggero di rtmlib (YOLOX-tiny, CPU), scelta del
giocatore vicino e del lontano dagli angoli del tavolo dell'impostazione, posa con
RTMPose-m (CoreML) solo su quei due. Il rilevatore leggero costa 22 ms contro i 193 del
medio; se perde il giocatore lontano, lo dice la copertura misurata in `impatti_23.py`.

Scelta dei giocatori. Non è fissata alla cieca: è stata ritoccata due volte guardando i
riquadri negli istanti degli impatti di questi due video, quindi la copertura misurata
su di loro è un po' ottimista e va riverificata sui video successivi. Versioni:
1. distanze in pixel dalle linee di fondo: prendeva persone dei tavoli lontani (alte
   100-140 px) al posto dei giocatori (450-700 px);
2. piano del tavolo con raggio di 3-4 m: perdeva il lontano al servizio (x 2,0-2,4) e in
   difesa (x 7-8);
3. quella sotto.
- le linee di fondo sono i due lati opposti del tavolo con i punti medi più distanti
  nell'immagine; quella vicina è quella più in basso;
- omografia dagli angoli al tavolo in metri (2,74 × 1,525), x lungo il tavolo da 0 alla
  linea di fondo vicina a 2,74 a quella lontana;
- di ogni persona si proietta il centro del riquadro: sta all'altezza dei fianchi, vicina
  a quella del tavolo (76 cm), quindi la proiezione sul piano del tavolo è quasi giusta.
  I piedi starebbero 76 cm sotto e finirebbero molto spostati;
- vicino: x < 0,3 m; lontano: x > 1,9 m; per entrambi al massimo 2,5 m di lato dalla
  linea centrale del tavolo. Tra i candidati, il più vicino al centro della sua linea
  di fondo. Chi sta di lato al tavolo (arbitro, panchina: x 0,7-1,1, 2,3 m di lato) e
  le persone degli altri tavoli (oltre 3,5 m di lato) restano fuori;
- niente tracciamento tra frame: ogni frame si sceglie da solo.

Salva in data/posa/<video>.npz: tempo di ogni frame (indice / fps), per vicino e
lontano riquadro, 17 punti COCO e loro punteggi (NaN se non trovato), e tutti i riquadri
rilevati con l'indice del frame, per poter rifare la scelta senza rifare il rilevamento.

Uso:
    .venv/bin/python prototipi/posa_23.py wYaeuTV10cQ data/raw/youtube_wYaeuTV10cQ/wYaeuTV10cQ.mp4
"""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from rtmlib import YOLOX, RTMPose
from rtmlib.tools.solution.body import Body

PROGETTO = Path(__file__).resolve().parents[1]
MODI = Body.MODE


LUNGHEZZA, LARGHEZZA = 2.74, 1.525
X_VICINO, X_LONTANO, LATO = 0.3, 1.9, 2.5


def geometria(angoli: list, larghezza: int, altezza: int) -> np.ndarray:
    """Omografia dall'immagine in pixel al tavolo in metri."""
    p = np.array(angoli, float) * [larghezza, altezza]
    medi = [(p[i] + p[(i + 1) % 4]) / 2 for i in range(4)]
    # Il lato i e il lato i+2 sono le linee di fondo; quella vicina è più in basso.
    i = max((0, 1), key=lambda k: np.linalg.norm(medi[k] - medi[k + 2]))
    if medi[i + 2][1] > medi[i][1]:
        i += 2
    ordine = [p[(i + k) % 4] for k in range(4)]
    tavolo = [(0, 0), (0, LARGHEZZA), (LUNGHEZZA, LARGHEZZA), (LUNGHEZZA, 0)]
    return cv2.getPerspectiveTransform(np.float32(ordine), np.float32(tavolo))


def sul_tavolo(riquadri: np.ndarray, omografia: np.ndarray) -> np.ndarray:
    centri = np.stack([(riquadri[:, 0] + riquadri[:, 2]) / 2, (riquadri[:, 1] + riquadri[:, 3]) / 2], axis=1)
    return cv2.perspectiveTransform(centri.reshape(-1, 1, 2).astype(np.float32), omografia).reshape(-1, 2)


def scegli(riquadri: np.ndarray, omografia: np.ndarray):
    scelti = {"vicino": None, "lontano": None}
    if not len(riquadri):
        return scelti
    xy = sul_tavolo(riquadri, omografia)
    di_lato = np.abs(xy[:, 1] - LARGHEZZA / 2) <= LATO
    for nome, x_fondo, zona in (("vicino", 0.0, xy[:, 0] < X_VICINO), ("lontano", LUNGHEZZA, xy[:, 0] > X_LONTANO)):
        d = np.linalg.norm(xy - [x_fondo, LARGHEZZA / 2], axis=1)
        d[~(zona & di_lato)] = np.inf
        if np.isfinite(d).any():
            scelti[nome] = int(np.argmin(d))
    return scelti


def main(video_id: str, percorso_video: str):
    etichette = json.loads((PROGETTO / "data/labels" / f"{video_id}.json").read_text())
    cap = cv2.VideoCapture(str(PROGETTO / percorso_video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    omografia = geometria(etichette["imp"]["angoli"], w, h)

    det = YOLOX(MODI["lightweight"]["det"], model_input_size=MODI["lightweight"]["det_input_size"],
                backend="onnxruntime", device="cpu")
    posa = RTMPose(MODI["balanced"]["pose"], model_input_size=MODI["balanced"]["pose_input_size"],
                   backend="onnxruntime", device="mps")

    out = {g: {"riquadro": np.full((n, 4), np.nan, np.float32), "punti": np.full((n, 17, 2), np.nan, np.float32),
               "punteggi": np.full((n, 17), np.nan, np.float32)} for g in ("vicino", "lontano")}
    tutti_riquadri, tutti_frame = [], []
    inizio = time.time()
    i = 0
    while i < n:
        ok, frame = cap.read()
        if not ok:
            break
        riquadri = np.asarray(det(frame), np.float32).reshape(-1, 4)
        tutti_riquadri.append(riquadri)
        tutti_frame.append(np.full(len(riquadri), i, np.int32))
        scelti = scegli(riquadri, omografia)
        indici = [k for k in scelti.values() if k is not None]
        if indici:
            punti, punteggi = posa(frame, bboxes=riquadri[indici])
            for (g, k), pp, ss in zip(((g, k) for g, k in scelti.items() if k is not None), punti, punteggi):
                out[g]["riquadro"][i], out[g]["punti"][i], out[g]["punteggi"][i] = riquadri[k], pp, ss
        i += 1
        if i % 3000 == 0:
            passati = time.time() - inizio
            print(f"{video_id}: {i}/{n} frame, {i / passati:.1f} fps, mancano {(n - i) / (i / passati) / 60:.0f} min", flush=True)

    cartella = PROGETTO / "data/posa"
    cartella.mkdir(exist_ok=True)
    np.savez_compressed(
        cartella / f"{video_id}.npz", t=np.arange(n) / fps, fps=fps, frame_letti=i,
        omografia=omografia,
        riquadri=np.concatenate(tutti_riquadri), riquadri_frame=np.concatenate(tutti_frame),
        **{f"{g}_{k}": v for g, d in out.items() for k, v in d.items()},
    )
    print(f"{video_id}: {i} frame in {(time.time() - inizio) / 60:.0f} min")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
