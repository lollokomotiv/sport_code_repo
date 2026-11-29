"""PROTOTIPO usa e getta per la issue #23: l'audio dà l'istante dell'impatto? E insieme
alla posa?

Regole fissate prima di guardare i risultati:
- audio mono a 44,1 kHz dal video; STFT con finestra di 1024 campioni (23 ms) e passo
  di 128 (2,9 ms);
- funzione di attacco: flusso spettrale (solo aumenti del logaritmo dell'ampiezza) tra
  2 e 10 kHz, dove sta il secco della pallina sulla racchetta; scarpe e voci stanno
  più in basso. Si toglie la mediana mobile su 0,5 s e si divide per la MAD di tutto il
  file, così la soglia è in unità robuste;
- picchi sonori: massimi locali sopra la soglia k, distanti almeno 50 ms;
- anche i rimbalzi sul tavolo e i colpi degli altri tavoli fanno picchi: dentro gli
  scambi ci si aspettano circa 2-3 picchi per impatto. Quanti impatti hanno un picco
  vicino (entro ±30 e ±100 ms) e quanti picchi ci sono fuori dagli scambi si misurano
  a parte;
- fusione: per ogni giocatore i picchi del polso di `impatti_23.py` sopra la soglia s;
  un picco del polso si tiene solo se c'è un picco sonoro entro ±100 ms e prende il suo
  istante. Un picco sonoro va a un solo picco del polso, il più vicino nel tempo, di
  qualunque giocatore;
- s e k si scelgono sul primo video (F1 massimo sul vicino, ±100 ms) e si applicano al
  secondo. Si riporta anche il risultato entro ±50 ms.

Seconda versione, dopo aver visto i risultati della prima (fusione peggio della posa
da sola). La media della curva allineata sugli impatti etichettati ha un picco a +103
ms nel primo video e a +51 ms nel secondo: l'audio è in ritardo sul video, di un tanto
diverso per video. Quindi:
- banda 5-15 kHz invece di 2-10, dove il picco medio è più alto;
- ritardo dell'audio stimato per ogni video senza etichette: massimo della media della
  curva allineata sui picchi del polso (soglia 1,5), più lo scarto mediano tra polso ed
  etichetta (-30/-45 ms) che però si conosce solo dalle etichette, quindi qui non si
  aggiunge: si riporta quanto il ritardo stimato è lontano da quello vero.

Uso:
    .venv/bin/python prototipi/audio_23.py
"""

import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from scipy.ndimage import median_filter

PROGETTO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROGETTO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import impatti_23 as posa_  # noqa: E402
from lib.impatti import abbina  # noqa: E402

CAMPIONI = 44100
FINESTRA, PASSO = 1024, 128
BANDA = (5000, 15000)
RITARDO_MAX = 0.3
MEDIANA_S = 0.5
DISTANZA_SUONI = 0.05
SOGLIE_K = [2, 3, 4, 6, 8, 12, 16]
SOGLIE_S = [0.5, 1, 1.5, 2]


def leggi_audio(video_id):
    percorso = PROGETTO / f"data/raw/youtube_{video_id}/{video_id}.mp4"
    comando = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(percorso), "-vn", "-ac", "1",
               "-ar", str(CAMPIONI), "-f", "f32le", "-"]
    return np.frombuffer(subprocess.run(comando, capture_output=True, check=True).stdout, np.float32)


def attacco(audio):
    """Flusso spettrale normalizzato e il tempo di ogni passo, in secondi."""
    n = 1 + (len(audio) - FINESTRA) // PASSO
    finestra = np.hanning(FINESTRA).astype(np.float32)
    frequenze = np.fft.rfftfreq(FINESTRA, 1 / CAMPIONI)
    banda = (frequenze >= BANDA[0]) & (frequenze <= BANDA[1])
    flusso = np.zeros(n, np.float32)
    precedente = None
    # A blocchi: tutta la STFT di 20 minuti non sta comoda in memoria.
    for inizio in range(0, n, 20000):
        fine = min(n, inizio + 20000)
        indici = np.arange(inizio, fine)[:, None] * PASSO + np.arange(FINESTRA)
        spettro = np.log1p(100 * np.abs(np.fft.rfft(audio[indici] * finestra, axis=1)[:, banda]))
        if precedente is not None:
            spettro = np.vstack([precedente, spettro])
        d = np.maximum(0, np.diff(spettro, axis=0)).sum(axis=1)
        flusso[inizio + (precedente is None):fine] = d
        precedente = spettro[-1:]
    tempi = (np.arange(n) * PASSO + FINESTRA / 2) / CAMPIONI
    base = median_filter(flusso, size=int(MEDIANA_S * CAMPIONI / PASSO))
    residuo = flusso - base
    mad = np.median(np.abs(residuo - np.median(residuo))) or 1e-9
    return residuo / (1.4826 * mad), tempi


def suoni(curva, tempi, k):
    distanza = int(round(DISTANZA_SUONI * CAMPIONI / PASSO))
    candidati = np.where((curva[1:-1] >= k) & (curva[1:-1] >= curva[:-2]) & (curva[1:-1] > curva[2:]))[0] + 1
    tenuti, occupato = [], np.zeros(len(curva), bool)
    for i in candidati[np.argsort(-curva[candidati])]:
        if not occupato[i]:
            tenuti.append(i)
            occupato[max(0, i - distanza):i + distanza + 1] = True
    return np.sort(tempi[tenuti])


def ritardo(curva, tempi, picchi):
    """Ritardo dell'audio sul video: dove la curva sonora è più alta, in media, dopo i
    picchi del polso."""
    passo = PASSO / CAMPIONI
    lag = np.arange(-RITARDO_MAX, RITARDO_MAX, passo)
    idx = np.searchsorted(tempi, np.asarray(picchi))[:, None] + np.round(lag / passo).astype(int)
    idx = idx[(idx.min(1) >= 0) & (idx.max(1) < len(curva))]
    return float(lag[np.argmax(curva[idx].mean(0))])


def picchi_polso(etichette, posa, s):
    """Per giocatore, i picchi del polso dentro gli scambi, come nella baseline."""
    fps, t = float(posa["fps"]), posa["t"]
    f = posa_.finestre(etichette)
    veri = posa_.impatti_veri(etichette)
    out = {}
    for g in posa_.GIOCATORI:
        tempi = []
        for mano in {m for _, m in veri[g]}:
            v = posa_.velocita(posa, g, mano, fps)
            finestre_mano = [w for w in f if any(w[0] <= x <= w[1] for x, m in veri[g] if m == mano)]
            tempi += [t[i] for i in posa_.picchi(v, fps, s) if posa_.dentro(t[i], finestre_mano)]
        out[g] = sorted(tempi)
    return out


def fondi(polso, sonori, tolleranza=0.1):
    coppie = sorted(
        (abs(a - p), g, j, a)
        for g, lista in polso.items()
        for j, p in enumerate(lista)
        for a in sonori[np.searchsorted(sonori, p - tolleranza):np.searchsorted(sonori, p + tolleranza, "right")]
    )
    presi_polso, presi_suono = set(), set()
    out = {g: [] for g in polso}
    for _, g, j, a in coppie:
        if (g, j) in presi_polso or a in presi_suono:
            continue
        presi_polso.add((g, j))
        presi_suono.add(a)
        out[g].append(a)
    return {g: sorted(x) for g, x in out.items()}


def main():
    dati = {}
    for v in posa_.VIDEO:
        etichette, posa = posa_.carica(v)
        curva, tempi = attacco(leggi_audio(v))
        polso = picchi_polso(etichette, posa, 1.5)
        r = ritardo(curva, tempi, polso["vicino"] + polso["lontano"])
        print(f"{v}: ritardo dell'audio stimato dai picchi del polso {r * 1000:+.0f} ms")
        # Si sposta la curva indietro del ritardo: da qui i tempi dei suoni sono quelli del video.
        dati[v] = (etichette, posa, curva, tempi - r)

    print("AUDIO da solo: impatti etichettati con un picco sonoro vicino")
    for v, (e, p, curva, tempi) in dati.items():
        veri = sorted(x for lista in posa_.impatti_veri(e).values() for x, _ in lista)
        f = posa_.finestre(e)
        durata_dentro = sum(b - a for a, b in f)
        durata_fuori = tempi[-1] - durata_dentro
        for k in SOGLIE_K:
            s = suoni(curva, tempi, k)
            r30, r100 = abbina(list(s), veri, 0.03), abbina(list(s), veri, 0.1)
            n_dentro = sum(posa_.dentro(x, f) for x in s)
            scarto = np.median(r30.scarti) * 1000 if r30.scarti else float("nan")
            print(f"  {v} k {k:>2}: entro 30 ms {len(r30.trovati)}/{len(veri)}, entro 100 ms {len(r100.trovati)}/{len(veri)}, "
                  f"scarto mediano {scarto:+.0f} ms; picchi per impatto dentro gli scambi {n_dentro / len(veri):.1f}, "
                  f"fuori dagli scambi {(len(s) - n_dentro) / durata_fuori:.2f}/s")

    print("\nFUSIONE polso + audio")
    risultati = {}
    for v, (e, p, curva, tempi) in dati.items():
        veri = {g: [x for x, _ in lista] for g, lista in posa_.impatti_veri(e).items()}
        for s in SOGLIE_S:
            polso = picchi_polso(e, p, s)
            for k in SOGLIE_K:
                fusi = fondi(polso, suoni(curva, tempi, k))
                risultati[v, s, k] = {g: (abbina(fusi[g], veri[g]), abbina(fusi[g], veri[g], 0.05)) for g in veri}
    primo = posa_.VIDEO[0]
    s_k = max(((s, k) for s in SOGLIE_S for k in SOGLIE_K), key=lambda x: posa_.f1(risultati[primo, x[0], x[1]]["vicino"][0]))
    print(f"  soglie scelte sul primo video: polso {s_k[0]}, audio {s_k[1]}")
    for v in posa_.VIDEO:
        r = risultati[v, s_k[0], s_k[1]]
        for g in posa_.GIOCATORI:
            r100, r50 = r[g]
            print(f"  {v} {g}: ±100 ms {posa_.riga(r100)}; ±50 ms trovati {len(r50.trovati)}/{len(r50.trovati) + len(r50.mancati)}")
    print("\n  curva sul primo video, vicino (±100 ms):")
    for s in SOGLIE_S:
        print("   polso", s, " | ".join(f"k {k}: {len(risultati[primo, s, k]['vicino'][0].trovati)}/{len(risultati[primo, s, k]['vicino'][0].falsi)}f"
                                     for k in SOGLIE_K))


if __name__ == "__main__":
    main()
