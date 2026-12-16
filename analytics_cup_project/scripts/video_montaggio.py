"""Montaggio finale del video: apertura, slide e clip con la voce registrata, chiusura.

Tre parti, una dopo l'altra:
- apertura: la faccia nel cerchio di 0-apertura (intro_final.mov da 1 s, dissolvenza a 19 s), poi il titolo;
- centro: slide e clip dalla 0b alla 8, ognuna con la sua registrazione in figures/video/finale/voce/;
- chiusura: dalla slide 8 alla faccia nel cerchio (video_chiusura.mov), poi il titolo e il nero.

La voce di slide e clip si pulisce prima di metterla sotto le immagini: via il silenzio in testa e in
coda, le pause interne oltre PAUSA_MAX accorciate a PAUSA_MAX. Le registrazioni in camera restano
intere, perché un taglio lì si vedrebbe. Ogni pezzo dura il più lungo fra la voce (ATTACCO prima,
CODA dopo) e l'animazione fino al fermo (più FERMO_MIN). clip7.m4a contiene le cinque frasi dei
risultati e si taglia in TAGLI_CLIP7, una frase per battuta della clip 7. Se il totale supera
DURATA_MAX la voce fuori campo si accelera tutta dello stesso fattore, al massimo TEMPO_MAX.

L'audio si monta in una traccia sola, campione per campione, poi si comprime appena e si porta a LUFS
con il picco sotto PICCO; il video si monta a pezzi di fotogrammi interi, tutti in BT.709 (le clip di
video_animazione sono codificate con la matrice BT.601 senza dichiararla: YouTube le leggerebbe come
BT.709, con i verdi spostati). Nei .mov di QuickTime l'audio parte qualche centesimo dopo il video:
se ne tiene conto, altrimenti labbra e voce non coincidono.

    .venv/bin/python scripts/video_montaggio.py --piano   # solo i tempi
    .venv/bin/python scripts/video_montaggio.py           # figures/video/finale/step-out-or-hold.mp4
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import video_animazione as va  # noqa: E402  (cartelle e ffmpeg)
import video_apertura as ap  # noqa: E402  (cerchio della faccia e maschera)

CLIP, SLIDE, FINALE = va.USCITA / "clip", va.USCITA / "slide", va.USCITA / "finale"
VOCE = FINALE / "voce"
USCITA = FINALE / "step-out-or-hold.mp4"
FPS, SR, PASSO = 30, 48000, 0.01          # PASSO: finestra dell'inviluppo, in secondi

# voce fuori campo
PAUSA_MAX = 0.38            # s: le pause interne più lunghe si accorciano a questa
PRIMA, DOPO = 0.10, 0.18    # s di audio tenuti prima del primo e dopo l'ultimo suono
ATTACCO, CODA = 0.12, 0.10  # s fra lo stacco e la voce, fra la voce e lo stacco successivo
FERMO_MIN = 0.4             # s minimi sul fermo di un'animazione
SOTTO_P95 = 18.0            # dB: soglia del parlato sotto il 95° percentile dell'inviluppo
DURATA_MAX, LIMITE = 179.5, 180.0
TEMPO_MAX = 1.06
VOCE_LUFS = -20.0           # ogni registrazione, prima del mastering
# loudness integrata finale in stereo (YouTube riproduce a -14 e abbassa i video più forti, non alza
# i più deboli) e tetto del limiter in dBFS. Il mono copiato su due canali pesa 3 dB in più.
LUFS, PICCO = -14.0, -2.5
LUFS_MONO = LUFS - 10 * np.log10(2)

# apertura e chiusura: tempi in secondi della registrazione
INCROCIO = 0.5              # dissolvenza titolo -> 0b e slide 8 -> chiusura
DISSOLVENZA = ap.DISSOLVENZA
APERTURA = dict(file=FINALE / "intro_final.mov", ritaglio=(660, 310, 20), inizio=ap.INIZIO, fade=ap.FADE,
                titolo=2.5)
# in chiusura la faccia è più vicina alla camera: ritaglio più largo, perché abbia la misura dell'apertura
CHIUSURA = dict(file=FINALE / "video_chiusura.mov", ritaglio=(720, 290, 0), attesa=0.6, dopo_voce=0.6,
                titolo=1.5, nero=0.6)

# nome, immagine, tratto della clip (da, a) o None per le slide, fermo (s dall'inizio del tratto in cui
# l'animazione si ferma), registrazione, frase di clip7
PEZZI = [
    ("0b", SLIDE / "0b-regola.png", None, 0.0, "slide1", None),
    ("clip 1", CLIP / "1-azione.mp4", (0, 5.833), 5.4, "clip1", None),
    ("clip 2", CLIP / "2-zona.mp4", (0, 10.033), 7.67, "clip2", None),
    ("clip 3", CLIP / "3-esce.mp4", (0, 9.733), 7.73, "clip3", None),
    ("clip 4", CLIP / "4-secondo-passaggio.mp4", (0, 7.433), 5.63, "clip4", None),
    ("clip 5", CLIP / "5-tiene.mp4", (0, 9.233), 7.23, "clip5", None),
    ("figura C", CLIP / "6-figura.png", None, 0.0, "figuraC", None),
    ("risultati 1", CLIP / "7-risultati.mp4", (0, 5), 2.0, "clip7", 0),
    ("risultati 2", CLIP / "7-risultati.mp4", (5, 15), 6.8, "clip7", 1),
    ("risultati 3", CLIP / "7-risultati.mp4", (15, 28), 9.1, "clip7", 2),
    ("risultati 4", CLIP / "7-risultati.mp4", (28, 38), 6.2, "clip7", 3),
    ("risultati 5", CLIP / "7-risultati.mp4", (38, 51.033), 7.8, "clip7", 4),
    ("slide 8", SLIDE / "8-open-source.png", None, 0.0, "opensource", None),
]
# clip7.m4a: tagli a metà delle pause fra una frase e l'altra, trovati con la trascrizione del
# 16/12/2026. Se si registra di nuovo vanno rifatti: main() controlla che cadano in una pausa.
TAGLI_CLIP7 = [5.45, 14.05, 26.30, 35.40]

BT709 = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]
X264 = ["-c:v", "libx264", "-crf", "16", "-preset", "medium", "-pix_fmt", "yuv420p", "-r", str(FPS), *BT709]
# x264 scrive nel flusso i parametri di colore dei fotogrammi, non quelli della riga di comando
TAG = "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"
DA_PNG = f"scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setsar=1,{TAG}"
DA_601 = ("colorspace=space=bt709:ispace=bt470bg:trc=bt709:itrc=bt709:primaries=bt709:iprimaries=bt709:"
          f"range=tv:irange=tv:format=yuv420p,setsar=1,{TAG}")


# ---------------------------------------------------------------- audio

def esegui(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=True, **kw)


def inizio_audio(file: Path) -> float:
    """Secondo del video in cui parte l'audio (nei .mov di QuickTime non è zero)."""
    out = esegui(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=start_time",
                  "-of", "csv=p=0", str(file)], capture_output=True, text=True).stdout.strip()
    return float(out) if out not in ("", "N/A") else 0.0


def leggi(file: Path) -> np.ndarray:
    """Audio mono a 48 kHz, con un passa-alto a 75 Hz contro il rimbombo."""
    raw = esegui([va.ffmpeg(), "-v", "error", "-i", str(file), "-map", "0:a:0", "-af", "highpass=f=75",
                  "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def ffmpeg_audio(x: np.ndarray, filtro: str, cartella: Path) -> np.ndarray:
    """Passa un segnale mono per un filtro audio di ffmpeg."""
    src = cartella / "in.f32"
    x.astype(np.float32).tofile(src)
    raw = esegui([va.ffmpeg(), "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", str(src),
                  "-af", filtro, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def misura(x: np.ndarray, cartella: Path) -> tuple[float, float]:
    """Loudness integrata (LUFS) e picco vero (dBTP), EBU R128."""
    src = cartella / "misura.f32"
    x.astype(np.float32).tofile(src)
    err = subprocess.run([va.ffmpeg(), "-nostats", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", str(src),
                          "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True).stderr
    return float(re.findall(r"I:\s+(-?[\d.]+) LUFS", err)[-1]), float(re.findall(r"Peak:\s+(-?[\d.inf]+) dBFS", err)[-1])


def inviluppo(x: np.ndarray) -> np.ndarray:
    n = int(PASSO * SR)
    k = len(x) // n
    return 20 * np.log10(np.sqrt((x[: k * n].reshape(k, n) ** 2).mean(1)) + 1e-9)


def tratti_voce(x: np.ndarray, soglia: float) -> list[list[float]]:
    """Intervalli di parlato in secondi: sopra soglia per almeno 30 ms, fusi se distano meno di 0.15 s.
    Gli scatti isolati ai bordi (clic, fruscii), corti e lontani dal resto, non contano."""
    v = inviluppo(x) > soglia
    d = np.diff(np.r_[0, v.astype(np.int8), 0])
    tr = [[i * PASSO, j * PASSO] for i, j in zip(np.where(d == 1)[0], np.where(d == -1)[0]) if j - i >= 3]
    assert tr, "nessun parlato sopra la soglia"
    uniti = [tr[0]]
    for i, j in tr[1:]:
        if i - uniti[-1][1] < 0.15:
            uniti[-1][1] = j
        else:
            uniti.append([i, j])
    while len(uniti) > 1 and uniti[0][1] - uniti[0][0] < 0.25 and uniti[1][0] - uniti[0][1] > 0.6:
        uniti.pop(0)
    while len(uniti) > 1 and uniti[-1][1] - uniti[-1][0] < 0.25 and uniti[-1][0] - uniti[-2][1] > 0.6:
        uniti.pop()
    return uniti


def sfuma(y: np.ndarray, entrata: float = 0.015, uscita: float = 0.06) -> np.ndarray:
    y = y.copy()
    a, b = int(entrata * SR), int(uscita * SR)
    y[:a] *= np.linspace(0, 1, a, dtype=np.float32)
    y[-b:] *= np.linspace(1, 0, b, dtype=np.float32)
    return y


def unisci(parti: list[np.ndarray], xf: float = 0.02) -> np.ndarray:
    """Concatena con dissolvenze di 20 ms: i punti di giunzione cadono nelle pause."""
    n = int(xf * SR)
    r = np.linspace(0, 1, n, dtype=np.float32)
    y = parti[0]
    for p in parti[1:]:
        y = np.concatenate([y[:-n], y[-n:] * (1 - r) + p[:n] * r, p[n:]])
    return y


def pulisci(x: np.ndarray, tratti: list[list[float]]) -> tuple[np.ndarray, float]:
    """Dal primo all'ultimo suono, con le pause oltre PAUSA_MAX accorciate. Ritorna anche i secondi tolti
    dalle pause."""
    ini, fin = max(0.0, tratti[0][0] - PRIMA), min(len(x) / SR, tratti[-1][1] + DOPO)
    parti, a, tolto = [], ini, 0.0
    for (_, f1), (i2, _) in zip(tratti[:-1], tratti[1:]):
        if i2 - f1 > PAUSA_MAX:
            parti.append((a, f1 + PAUSA_MAX / 2))
            a = i2 - PAUSA_MAX / 2
            tolto += i2 - f1 - PAUSA_MAX
    parti.append((a, fin))
    y = unisci([x[int(s * SR): int(e * SR)] for s, e in parti])
    return sfuma(y), tolto


# ---------------------------------------------------------------- piano

@dataclass
class Pezzo:
    nome: str
    immagine: Path
    tratto: tuple[float, float] | None
    fermo: float
    registrazione: str
    frase: int | None
    voce: np.ndarray = field(default=None, repr=False)
    tolto: float = 0.0
    attacco: float = ATTACCO
    n: int = 0              # fotogrammi
    t0: float = 0.0         # inizio nel video, s

    @property
    def durata(self) -> float:
        return self.n / FPS

    def vincolo(self) -> str:
        return "animazione" if self.tratto and self.fermo + FERMO_MIN > self.attacco + len(self.voce) / SR + CODA else "voce"


def prepara_voci(pezzi: list[Pezzo], cartella: Path) -> dict:
    """Registrazioni lette, portate a VOCE_LUFS e pulite: una voce per pezzo. Ritorna le soglie usate."""
    sorgenti, info = {}, {}
    for p in pezzi:
        if p.registrazione in sorgenti:
            continue
        file = next(VOCE.glob(p.registrazione + ".*"))
        x = leggi(file)
        lufs, _ = misura(x, cartella)
        x *= np.float32(10 ** ((VOCE_LUFS - lufs) / 20))
        soglia = float(np.percentile(inviluppo(x), 95)) - SOTTO_P95
        sorgenti[p.registrazione] = (x, soglia)
        info[p.registrazione] = (file.name, lufs)
    # clip7: i tagli devono cadere in una pausa, cioè fuori dai tratti di parlato
    x7, s7 = sorgenti["clip7"]
    for t in TAGLI_CLIP7:
        assert not any(a - 0.2 < t < b + 0.2 for a, b in tratti_voce(x7, s7)), f"il taglio a {t} s di clip7 cade nel parlato"
    for p in pezzi:
        x, soglia = sorgenti[p.registrazione]
        if p.frase is not None:
            bordi = [0.0, *TAGLI_CLIP7, len(x) / SR]
            x = x[int(bordi[p.frase] * SR): int(bordi[p.frase + 1] * SR)]
        p.voce, p.tolto = pulisci(x, tratti_voce(x, soglia))
    return info


def accelera(pezzi: list[Pezzo], f: float, cartella: Path):
    for p in pezzi:
        p.voce = sfuma(ffmpeg_audio(p.voce, f"atempo={f:.4f}", cartella))


def durate_faccia() -> tuple[float, float, float, dict]:
    """Durate di apertura e chiusura, e fine del parlato in chiusura (secondo della registrazione)."""
    a = APERTURA
    d_ap = a["fade"] + DISSOLVENZA - a["inizio"] + a["titolo"]
    c = CHIUSURA
    x = leggi(c["file"])
    soglia = float(np.percentile(inviluppo(x), 95)) - SOTTO_P95
    fine_voce = tratti_voce(x, soglia)[-1][1] + inizio_audio(c["file"])
    fade = fine_voce + c["dopo_voce"]
    d_ch = c["attesa"] + fade + DISSOLVENZA + c["titolo"]
    return d_ap, d_ch, fade, dict(fine_voce=fine_voce)


def calcola(pezzi: list[Pezzo], d_ap: float, d_ch: float) -> tuple[int, int, int]:
    """Fotogrammi di ogni pezzo e inizio nel video. Ritorna i fotogrammi di apertura, chiusura e totale."""
    n_ap, n_ch = round(d_ap * FPS), round(d_ch * FPS)
    t = n_ap / FPS
    for p in pezzi:
        d = p.attacco + len(p.voce) / SR + CODA
        if p.tratto:
            d = max(d, p.fermo + FERMO_MIN)
        p.n, p.t0 = round(d * FPS), t
        t += p.n / FPS
    return n_ap, n_ch, n_ap + sum(p.n for p in pezzi) + n_ch


# ---------------------------------------------------------------- video

def render(cmd_in: list[str], filtro: str, n: int, file: Path):
    esegui([va.ffmpeg(), "-y", "-v", "error", *cmd_in, "-filter_complex", filtro, "-map", "[v]", "-an",
            "-frames:v", str(n), *X264, str(file)])


def loop(img: Path, secondi: float) -> list[str]:
    return ["-loop", "1", "-framerate", str(FPS), "-t", f"{secondi:.3f}", "-i", str(img)]


def faccia(ingresso: int, ritaglio, da: float, a: float, attesa: float = 0.0) -> str:
    """Catena della faccia nel cerchio, dal secondo da al secondo a della registrazione, ferma sul primo
    fotogramma per 'attesa' secondi. Ingressi: [ingresso] registrazione, [ingresso+1] sfondo,
    [ingresso+2] maschera. Esce [c], in BT.709. Il taglio parte mezzo fotogramma prima di da: il primo
    fotogramma è quello più vicino a da, non il successivo, e la voce resta a tempo con le labbra."""
    lato, x, y = ritaglio
    px, py = ap.CENTRO[0] - ap.DIAMETRO // 2, ap.CENTRO[1] - ap.DIAMETRO // 2
    ferma = f",tpad=start_mode=clone:start_duration={attesa:.3f}" if attesa else ""
    inizio = max(0.0, da - 0.5 / FPS)
    return (f"[{ingresso}:v]trim=start={inizio:.4f}:end={a:.3f},setpts=PTS-STARTPTS,fps={FPS},crop={lato}:{lato}:{x}:{y},"
            f"scale={ap.DIAMETRO}:{ap.DIAMETRO}:in_color_matrix=bt709:in_range=tv,format=rgba{ferma}[f];"
            f"[{ingresso + 2}:v]format=gray[m];[f][m]alphamerge[fm];"
            f"[{ingresso + 1}:v][fm]overlay={px}:{py}:format=rgb:shortest=1,{DA_PNG}[c]")


def video_apertura(n: int, file: Path, maschera: Path):
    a = APERTURA
    # la registrazione da 'inizio'; trim invece di -ss, così il primo fotogramma è esatto
    fine = a["fade"] + DISSOLVENZA
    filtro = (faccia(0, a["ritaglio"], a["inizio"], fine)
              + f";[3:v]{DA_PNG}[t];[c][t]xfade=transition=fade:duration={DISSOLVENZA}:"
                f"offset={a['fade'] - a['inizio']:.3f}[v]")
    render(["-i", str(a["file"]), *loop(SLIDE / "0-apertura.png", fine), "-i", str(maschera),
            *loop(SLIDE / "0a-titolo.png", a["titolo"] + DISSOLVENZA + 1)], filtro, n, file)


def video_chiusura(n: int, fade: float, file: Path, maschera: Path):
    c = CHIUSURA
    fine = fade + DISSOLVENZA
    totale = n / FPS
    filtro = (faccia(0, c["ritaglio"], 0.0, fine, c["attesa"])
              + f";[3:v]{DA_PNG}[s8];[s8][c]xfade=transition=fade:duration={INCROCIO}:offset=0[a];"
                f"[4:v]{DA_PNG}[t];[a][t]xfade=transition=fade:duration={DISSOLVENZA}:offset={c['attesa'] + fade:.3f}[b];"
                f"[b]fade=t=out:st={totale - c['nero']:.3f}:d={c['nero']}[v]")
    render(["-i", str(c["file"]), *loop(SLIDE / "0-apertura.png", c["attesa"] + fine + 1), "-i", str(maschera),
            *loop(SLIDE / "8-open-source.png", INCROCIO + 0.2), *loop(SLIDE / "0a-titolo.png", c["titolo"] + DISSOLVENZA + 1)],
           filtro, n, file)


def video_pezzo(p: Pezzo, file: Path):
    d = p.durata
    if p.tratto is None:            # slide: l'immagine sul colore di sfondo, adattata al 16:9
        adatta = ("scale=1920:1080:force_original_aspect_ratio=decrease,format=rgba,"
                  "pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=0x001400")
        if p.nome == "0b":          # entra dal titolo dell'apertura
            filtro = (f"[0:v]{DA_PNG}[t];[1:v]{adatta},{DA_PNG}[s];"
                      f"[t][s]xfade=transition=fade:duration={INCROCIO}:offset=0[v]")
            render([*loop(SLIDE / "0a-titolo.png", INCROCIO + 0.2), *loop(p.immagine, d + 1)], filtro, p.n, file)
        else:
            render(loop(p.immagine, d + 1), f"[0:v]{adatta},{DA_PNG}[v]", p.n, file)
        return
    da, a = p.tratto
    usa = min(d, a - da)
    filtro = (f"[0:v]trim=start={da:.3f}:end={da + usa:.3f},setpts=PTS-STARTPTS,fps={FPS},"
              f"tpad=stop_mode=clone:stop_duration={max(0.0, d - usa) + 0.2:.3f},{DA_601}[v]")
    render(["-i", str(p.immagine)], filtro, p.n, file)


# ---------------------------------------------------------------- montaggio

def audio_faccia(cfg: dict, da: float, a: float, fade: float, cartella: Path) -> np.ndarray:
    """Audio della registrazione fra i secondi da e a del video, portato a VOCE_LUFS, sfumato da fade in poi."""
    x = leggi(cfg["file"])
    lufs, _ = misura(x, cartella)
    x *= np.float32(10 ** ((VOCE_LUFS - lufs) / 20))
    a0 = inizio_audio(cfg["file"])
    pad = np.zeros(max(0, round((a0 - da) * SR)), np.float32)       # prima che l'audio parta
    y = sfuma(x[max(0, round((da - a0) * SR)):], 0.015, 0.0001)     # niente clic sul primo campione
    y = np.concatenate([pad, y])[: round((a - da) * SR)]
    k = round((fade - da) * SR)
    y[k:] *= np.linspace(1, 0, len(y) - k, dtype=np.float32)
    return y


def mastering(x: np.ndarray, cartella: Path) -> tuple[np.ndarray, float, float]:
    """Compressione leggera, guadagno fino a LUFS_MONO, limiter a PICCO. Ritorna anche LUFS e picco vero
    del mono."""
    y = ffmpeg_audio(x, "acompressor=threshold=-24dB:ratio=2.5:attack=8:release=150:knee=4:makeup=1", cartella)
    for _ in range(3):              # il limiter toglie qualcosa: si corregge il guadagno
        lufs, _ = misura(y, cartella)
        y = ffmpeg_audio(y, f"volume={LUFS_MONO - lufs:.2f}dB,alimiter=limit={PICCO}dB:attack=5:release=60:level=false", cartella)
    lufs, tp = misura(y, cartella)
    return y, lufs, tp


def mmss(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--piano", action="store_true", help="solo i tempi, senza render")
    args = parser.parse_args(argv)

    pezzi = [Pezzo(*riga) for riga in PEZZI]
    pezzi[0].attacco = INCROCIO + ATTACCO          # la 0b entra con la dissolvenza dal titolo
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        info = prepara_voci(pezzi, tmp)
        d_ap, d_ch, fade_ch, ch = durate_faccia()
        n_ap, n_ch, n_tot = calcola(pezzi, d_ap, d_ch)
        tempo = 1.0
        if n_tot / FPS > DURATA_MAX:                # accelera la voce quanto basta, tutta uguale
            originali = [p.voce for p in pezzi]
            for tempo in np.arange(1.005, TEMPO_MAX + 1e-9, 0.005):
                for p, v in zip(pezzi, originali):
                    p.voce = v
                accelera(pezzi, tempo, tmp)
                n_ap, n_ch, n_tot = calcola(pezzi, d_ap, d_ch)
                if n_tot / FPS <= DURATA_MAX:
                    break
        totale = n_tot / FPS
        assert totale <= LIMITE, f"{totale:.1f} s: oltre i 3 minuti anche con la voce a {tempo:.3f}"

        print(f"{'inizio':>7}  {'pezzo':<12} {'durata':>6}  {'voce':>5}  {'pause tolte':>11}  vincolo")
        print(f"{mmss(0):>7}  {'apertura':<12} {n_ap / FPS:6.1f}  registrazione in camera, titolo {APERTURA['titolo']} s")
        for p in pezzi:
            print(f"{mmss(p.t0):>7}  {p.nome:<12} {p.durata:6.1f}  {len(p.voce) / SR:5.1f}  {p.tolto:9.1f} s  {p.vincolo()}")
        print(f"{mmss(totale - n_ch / FPS):>7}  {'chiusura':<12} {n_ch / FPS:6.1f}  parlato fino a {ch['fine_voce']:.1f} s "
              f"della registrazione, poi titolo e nero")
        print(f"totale {mmss(totale)} ({totale:.2f} s), voce fuori campo a {tempo:.3f}x; "
              f"registrazioni: " + ", ".join(f"{n} {l:.1f} LUFS" for n, l in info.values()))
        if args.piano:
            return

        # audio: una traccia sola
        prog = np.zeros(round(totale * SR), np.float32)

        def metti(y: np.ndarray, t: float):
            i = round(t * SR)
            prog[i: i + len(y)] += y[: len(prog) - i]

        a = APERTURA
        metti(audio_faccia(a, a["inizio"], a["fade"] + DISSOLVENZA, a["fade"], tmp), 0.0)
        for p in pezzi:
            metti(p.voce, p.t0 + p.attacco)
        c = CHIUSURA
        t_ch = totale - n_ch / FPS
        metti(audio_faccia(c, 0.0, fade_ch + DISSOLVENZA, fade_ch, tmp), t_ch + c["attesa"])
        master, lufs, tp = mastering(prog, tmp)
        wav = tmp / "voce.wav"
        esegui([va.ffmpeg(), "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-",
                "-af", "pan=stereo|c0=c0|c1=c0", "-c:a", "pcm_s24le", str(wav)], input=master.astype(np.float32).tobytes())

        # video: un pezzo per volta, poi in fila senza ricodificare
        maschera = ap.maschera(tmp / "maschera.png", ap.DIAMETRO)
        file = [tmp / f"{k:02d}.mp4" for k in range(len(pezzi) + 2)]
        video_apertura(n_ap, file[0], maschera)
        for p, f in zip(pezzi, file[1:-1]):
            video_pezzo(p, f)
        video_chiusura(n_ch, fade_ch, file[-1], maschera)
        lista = tmp / "lista.txt"
        lista.write_text("".join(f"file '{f}'\n" for f in file))
        esegui([va.ffmpeg(), "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lista), "-i", str(wav),
                "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-ar", str(SR),
                "-t", f"{totale:.3f}", "-movflags", "+faststart", str(USCITA)])

    durate = esegui(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,duration", "-of", "csv=p=0",
                     str(USCITA)], capture_output=True, text=True).stdout.split()
    print(f"{USCITA}\n  stream: {' '.join(durate)}\n  audio mono {lufs:.1f} LUFS ({lufs + 10 * np.log10(2):.1f} in stereo), "
          f"picco vero {tp:.1f} dBTP (prima dell'AAC)")


if __name__ == "__main__":
    main()
