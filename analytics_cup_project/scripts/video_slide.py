"""Slide del video nello stile dell'animazione: il titolo, la regola e la chiusura.

Tre PNG 1920x1080 in figures/video/slide/, da mettere in Keynote o Google Slides attorno alle
clip di scripts/video_animazione.py e scripts/video_risultati.py:

- 0-apertura.png: la 0a senza titolo; in Keynote la faccia va dentro il cerchio della zona;
- 0a-titolo.png: "Step out or hold" su una riga, sopra il passaggio d'esempio scurito (la zona
  piena, senza scritte), con i loghi di SkillCorner e PySport;
- 0b-regola.png: la regola sul campo. La fascia centrale è quella dell'analisi (centre e
  half-spaces di SkillCorner, |y| <= 20.16 m, cioè la larghezza dell'area di rigore: misurata
  su channel_start); al centro un difensore esce e SkillCorner registra il pressing, in fascia
  uno tiene e non resta nessun evento;
- 8-open-source.png: il pacchetto. Tre funzioni riusabili, ognuna con un disegno fatto dai
  dati veri (la zona del difensore d'esempio, le righe di exit_opportunities per i due
  passaggi d'esempio, i tempi di arrivo che calibrano la soglia), i comandi per riprodurre e
  le prospettive. La tabella difensore x passaggio delle 20 partite si calcola la prima
  volta con exit_opportunities del pacchetto e resta in figures/video/finale/.

Il codice e la tabella sono in Roboto Mono (licenza OFL), scaricato la prima volta in
figures/video/font/ come i loghi.

I loghi sono le versioni bianche del sito di PySport, scaricate la prima volta in
figures/video/loghi/ e disegnate come tracciati vettoriali: gli SVG usano solo i comandi
assoluti M L H V C Z, e un comando diverso è un errore, non un logo disegnato male.

    .venv/bin/python scripts/video_slide.py              # le tre slide
    .venv/bin/python scripts/video_slide.py --varianti   # il titolo con ogni font di FONT_TITOLO
"""
from __future__ import annotations

import argparse
import re
import sys
import urllib.request
from importlib.resources import files
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import video_animazione as va  # noqa: E402  (backend Agg, path della submission, palette)

import matplotlib.patheffects as patheffects  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, PathPatch, Rectangle  # noqa: E402
from matplotlib.path import Path as Tracciato  # noqa: E402
from mplsoccer import Pitch  # noqa: E402

from step_out_or_hold.arrival import arrival_time  # noqa: E402
from step_out_or_hold.data import load_match, match_ids  # noqa: E402
from step_out_or_hold.opportunities import MAIN_EXIT_TYPES, calibrate_threshold, exit_opportunities  # noqa: E402

USCITA = va.USCITA / "slide"
LOGHI = {
    "skillcorner": "https://pysport.org/images/skillcorner-logo-white.svg",
    "pysport": "https://pysport.org/images/icons/pysport_logo_wordmark_white.svg",
}
W, H = va.LARGHEZZA, va.ALTEZZA
_SHENTOX = Path(str(files("skillcornerviz"))) / "resources" / "Shentox"
_SUPPL = Path("/System/Library/Fonts/Supplemental")
# variante del titolo -> pezzi della riga: (testo, colore, font, scala della dimensione)
FONT_TITOLO = {
    "shentox": [("STEP OUT OR HOLD", va._FG, _SHENTOX / "Shentox-Bold.otf", 1.0)],
    "shentox-or": [("STEP OUT", va._FG, _SHENTOX / "Shentox-Bold.otf", 1.0),
                   ("or", va._SOFT, _SHENTOX / "Shentox-Light.otf", 0.62),
                   ("HOLD", va._FG, _SHENTOX / "Shentox-Bold.otf", 1.0)],
    "din-condensed": [("STEP OUT OR HOLD", va._FG, _SUPPL / "DIN Condensed Bold.ttf", 1.0)],
    "din-alternate": [("Step out or hold", va._FG, _SUPPL / "DIN Alternate Bold.ttf", 1.0)],
}
VARIANTE = "shentox-or"

CENTRALE = 20.16        # m: metà larghezza della fascia centrale (bordo dell'area di rigore)
MONO = ("https://raw.githubusercontent.com/google/fonts/main/ofl/robotomono/RobotoMono%5Bwght%5D.ttf",
        va.USCITA / "font" / "RobotoMono.ttf")
COPPIE = va.USCITA / "finale" / "coppie.pkl"
REPO = "https://github.com/lollokomotiv/step-out-or-hold"
LUNGHEZZA, LARGHEZZA_CAMPO = 105.0, 68.0


# --- loghi --------------------------------------------------------------------------------

def tracciato_svg(d: str) -> Tracciato:
    """L'attributo d di un <path> SVG, con soli comandi assoluti M L H V C Z, in un Path."""
    token = re.findall(r"[A-Za-z]|-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", d)
    vertici, codici = [], []
    x = y = x0 = y0 = 0.0
    k, cmd = 0, None

    def numeri(n):
        nonlocal k
        v = [float(t) for t in token[k:k + n]]
        k += n
        return v

    while k < len(token):
        if token[k].isalpha():
            cmd = token[k]
            k += 1
            if cmd not in "MLHVCZ":
                raise ValueError(f"comando SVG non gestito: {cmd}")
            if cmd == "Z":
                vertici.append((x0, y0))
                codici.append(Tracciato.CLOSEPOLY)
                x, y = x0, y0
                continue
        if cmd == "M":
            x, y = numeri(2)
            x0, y0 = x, y
            vertici.append((x, y))
            codici.append(Tracciato.MOVETO)
            cmd = "L"                       # le coppie che seguono un M sono linee
        elif cmd == "L":
            x, y = numeri(2)
            vertici.append((x, y))
            codici.append(Tracciato.LINETO)
        elif cmd == "H":
            (x,) = numeri(1)
            vertici.append((x, y))
            codici.append(Tracciato.LINETO)
        elif cmd == "V":
            (y,) = numeri(1)
            vertici.append((x, y))
            codici.append(Tracciato.LINETO)
        elif cmd == "C":
            x1, y1, x2, y2, x, y = numeri(6)
            vertici += [(x1, y1), (x2, y2), (x, y)]
            codici += [Tracciato.CURVE4] * 3
        else:
            raise ValueError(f"numeri dopo {cmd} in un tracciato SVG")
    return Tracciato(vertici, codici)


def logo(nome: str) -> list[Tracciato]:
    """I tracciati del logo, scaricato la prima volta in figures/video/loghi/."""
    file = va.USCITA / "loghi" / f"{nome}.svg"
    if not file.exists():
        file.parent.mkdir(parents=True, exist_ok=True)
        richiesta = urllib.request.Request(LOGHI[nome], headers={"User-Agent": "Mozilla/5.0"})
        file.write_bytes(urllib.request.urlopen(richiesta, timeout=30).read())
    testo = re.sub(r"<defs>.*?</defs>", "", file.read_text(), flags=re.S)   # i clipPath non sono logo
    return [tracciato_svg(d) for d in re.findall(r'<path[^>]*?\sd="([^"]+)"', testo)]


def larghezza_logo(tracciati, altezza_px) -> float:
    bb = Tracciato.make_compound_path(*tracciati).get_extents()
    return altezza_px * bb.width / bb.height


def disegna_logo(fig, tracciati, x_px, y_centro, altezza_px, colore=va._FG) -> float:
    """Logo alto altezza_px pixel (inchiostro, non viewBox), bordo sinistro a x_px pixel, centro
    verticale a y_centro (frazione della figura). Restituisce il bordo destro, in pixel."""
    bb = Tracciato.make_compound_path(*tracciati).get_extents()
    w = larghezza_logo(tracciati, altezza_px)
    ax = fig.add_axes([x_px / W, y_centro - altezza_px / H / 2, w / W, altezza_px / H])
    for t in tracciati:
        ax.add_patch(PathPatch(t, facecolor=colore, edgecolor="none"))
    ax.set_xlim(bb.x0, bb.x1)
    ax.set_ylim(bb.y1, bb.y0)               # in SVG la y cresce verso il basso
    ax.set_axis_off()
    return x_px + w


# --- pezzi comuni -------------------------------------------------------------------------

def nuova_figura():
    va.use_font()
    return plt.figure(figsize=(W / va.DPI_BASE, H / va.DPI_BASE), dpi=va.DPI_BASE, facecolor=va._BG)


def riga(fig, pezzi, y, larghezza_px, spazio_em=0.3):
    """Una riga di testo fatta di pezzi (testo, colore, font, scala), centrata, sulla stessa linea
    di base a y, con la dimensione scelta perché sia larga larghezza_px."""
    r = fig.canvas.get_renderer()

    def disegna(size):
        artisti = [fig.text(0, y, t, color=c, va="baseline",
                            fontproperties=FontProperties(fname=str(f), size=size * s))
                   for t, c, f, s in pezzi]
        larghe = [a.get_window_extent(r).width for a in artisti]
        spazio = spazio_em * size * va.DPI_BASE / 72
        return artisti, larghe, spazio

    artisti, larghe, spazio = disegna(100)
    size = 100 * larghezza_px / (sum(larghe) + spazio * (len(pezzi) - 1))
    for a in artisti:
        a.remove()
    artisti, larghe, spazio = disegna(size)
    x = (W - sum(larghe) - spazio * (len(pezzi) - 1)) / 2
    for a, l in zip(artisti, larghe):
        a.set_x(x / W)
        x += l + spazio


def velo_verticale(ax, profilo):
    """Fondo pieno sopra l'immagine, con opacità che dipende dall'altezza (profilo: y -> alfa)."""
    y = np.linspace(0, 1, 400)
    velo = np.zeros((400, 1, 4))
    velo[..., :3] = to_rgb(va._BG)
    velo[:, 0, 3] = profilo(y)
    ax.imshow(velo, extent=(0, 1, 0, 1), origin="lower", aspect="auto")


# --- 0a: titolo ---------------------------------------------------------------------------

def sfondo_azione() -> np.ndarray:
    """Il passaggio in cui il difensore esce, a zona piena (fine della soglia), senza scritte."""
    d = va.DURATE["step out"]
    es = va.prepara("step out", d["lead"], d["dopo"] * va.RALLENTI_DOPO)
    video = va.Video({"step out": es})
    t = sum(d[k] for k in ("apertura", "lead", "ferma", "zona", "soglia")) - 0.05
    video.disegna(t)
    # la freccia del passaggio è un'annotazione senza testo: resta
    scritte = [s for s in video.scene["step out"].ax.texts if s.get_text()]
    for a in (video.band, video.band_low, video.legenda, video.fonte, video.titolo, video.sottotitolo,
              video.orologio, video.didascalia, *scritte):
        a.set_visible(False)
    video.fig.canvas.draw()
    img = np.asarray(video.fig.canvas.buffer_rgba()).copy()
    plt.close(video.fig)
    return img


def slide_titolo(sfondo: np.ndarray, variante: str = VARIANTE, titolo: bool = True):
    """Senza titolo è la slide d'apertura: la faccia va nel cerchio della zona, poi arriva il titolo."""
    fig = nuova_figura()
    ax = fig.add_axes([0, 0, 1, 1])
    alza = 0.06                             # il fondo del cerchio sopra i loghi
    ax.imshow(sfondo, extent=(0, 1, alza, 1 + alza), aspect="auto", alpha=0.6)
    # scuro in alto per il titolo e in basso per i loghi; l'azione al centro resta
    velo_verticale(ax, lambda y: np.clip(np.maximum((y - 0.66) / 0.2, (0.25 - y) / 0.13), 0, 1))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()

    if titolo:
        riga(fig, FONT_TITOLO[variante], 0.80, 1240)

    # loghi in basso, centrati: SkillCorner × PySport, sotto il nome della gara
    sc, py = logo("skillcorner"), logo("pysport")
    h_sc, h_py, gap = 44, 76, 44
    totale = larghezza_logo(sc, h_sc) + 2 * gap + larghezza_logo(py, h_py)
    x, yc = (W - totale) / 2, 0.125
    x = disegna_logo(fig, sc, x, yc, h_sc)
    fig.text((x + gap) / W, yc, "×", color=va._SOFT, fontsize=30, ha="center", va="center")
    disegna_logo(fig, py, x + 2 * gap, yc, h_py)
    fig.text(0.5, 0.045, "Analytics Cup 2.0", color=va._SOFT, fontsize=22, ha="center", va="center")
    return fig


# --- 0b: la regola sul campo --------------------------------------------------------------

def slide_regola():
    fig = nuova_figura()
    # titolo e sottotitolo come nei fotogrammi dell'animazione
    fig.text(0.035, 0.935, "Step out centrally, show the attacker wide", color=va._FG, fontsize=40,
             weight="bold", va="top")
    # chi pressa sta negli eventi dinamici; chi tiene non lascia traccia, come chi era troppo lontano
    # (README, "What the data doesn't record")
    fig.text(0.035, 0.855, "SkillCorner's dynamic events record who presses, not who could have pressed "
             "and held.\nA defender who holds leaves no event, just like one who was too far away to press.",
             color=va._SOFT, fontsize=21, va="top", linespacing=1.45)

    # campo intero, attacco da sinistra a destra; scala uguale sui due assi
    alto = 0.735
    ax = fig.add_axes([0, 0.02, 1, alto])
    h_m = LARGHEZZA_CAMPO + 3
    w_m = h_m * (W * 1.0) / (H * alto)
    ax.set_xlim(-w_m / 2 + 4, w_m / 2 + 4)  # campo un po' a sinistra: a destra le etichette
    ax.set_ylim(-h_m / 2, h_m / 2)
    Pitch(pitch_type="skillcorner", pitch_length=LUNGHEZZA, pitch_width=LARGHEZZA_CAMPO,
          pitch_color=va._BG, line_color=va._LINES, linewidth=1.6, goal_type="box",
          line_zorder=1).draw(ax=ax)
    ax.set_xlim(-w_m / 2 + 4, w_m / 2 + 4)
    ax.set_ylim(-h_m / 2, h_m / 2)
    ax.set_aspect("auto")
    ax.set_axis_off()

    L2 = LUNGHEZZA / 2
    ax.add_patch(Rectangle((-L2, -CENTRALE), LUNGHEZZA, 2 * CENTRALE, color=va._ZONE, alpha=0.08,
                           linewidth=0, zorder=0.5))
    for s in (-1, 1):
        ax.plot([-L2, L2], [s * CENTRALE] * 2, color=va._HIGHLIGHT, alpha=0.45, lw=1.4, ls=(0, (6, 5)),
                zorder=1.5)
    # nomi delle fasce, a destra fuori dal campo
    xe = L2 + 3.5
    ax.text(xe, 0.8, "central", color=va._HIGHLIGHT, fontsize=19, va="bottom")
    ax.text(xe, -0.4, "centre and half-spaces", color=va._SOFT, fontsize=15, va="top")
    for yw in (-27, 27):
        ax.text(xe, yw, "wide", color=va._SOFT, fontsize=19, va="center")

    punto = (va.px_in_punti(26)) ** 2

    def giocatore(x, y, colore):
        ax.scatter([x], [y], s=punto, color=colore, edgecolors=va._BG,
                   linewidths=va.px_in_punti(3), zorder=6)

    def freccia(a, b, colore, tratteggio=None, curva=0.0, lw=3):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=22, color=colore,
                                     lw=va.px_in_punti(lw), linestyle=tratteggio or "-",
                                     connectionstyle=f"arc3,rad={curva}", shrinkA=12, shrinkB=14,
                                     zorder=5))

    alone = [patheffects.withStroke(linewidth=5, foreground=va._BG)]

    # al centro: passaggio, il difensore esce, SkillCorner registra il pressing
    passatore, ricevitore, difensore = (-16, 13), (6, 3), (17, -6)
    giocatore(*passatore, va._ATTACKER)
    giocatore(*ricevitore, va._ATTACKER)
    giocatore(*difensore, va._HIGHLIGHT)
    freccia(passatore, ricevitore, va._FG, tratteggio=(0, (4, 3)))
    freccia(difensore, (9.5, 0.5), va._HIGHLIGHT, lw=4)
    ax.scatter([difensore[0]], [difensore[1] - 4.2], marker="D", s=(va.px_in_punti(16)) ** 2,
               color=va._HIGHLIGHT, edgecolors=va._BG, linewidths=va.px_in_punti(2), zorder=6)
    ax.text(difensore[0] + 2.2, difensore[1] - 4.2, "steps out: pressing recorded", color=va._FG,
            fontsize=18, va="center", path_effects=alone, zorder=7)

    # in fascia: passaggio, il difensore tiene e accompagna l'attaccante verso la linea
    passatore, ricevitore, difensore = (-20, -12), (0, -27.5), (10, -25)
    giocatore(*passatore, va._ATTACKER)
    giocatore(*ricevitore, va._ATTACKER)
    giocatore(*difensore, va._HIGHLIGHT)
    freccia(passatore, ricevitore, va._FG, tratteggio=(0, (4, 3)))
    freccia(ricevitore, (14, -31.5), va._SOFT, tratteggio=(0, (2, 3)), curva=0.15, lw=2.5)
    ax.text(difensore[0] + 2.4, difensore[1] + 0.6, "holds: no event", color=va._SOFT, fontsize=18,
            va="center", path_effects=alone, zorder=7)
    return fig


# --- 8: open source -----------------------------------------------------------------------

def scarica(url: str, file: Path) -> Path:
    if not file.exists():
        file.parent.mkdir(parents=True, exist_ok=True)
        richiesta = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        file.write_bytes(urllib.request.urlopen(richiesta, timeout=60).read())
    return file


def mono(size: float) -> FontProperties:
    return FontProperties(fname=str(scarica(*MONO)), size=size)


def coppie() -> pd.DataFrame:
    """Difensore x passaggio delle 20 partite, da exit_opportunities del pacchetto (cache in pickle)."""
    if not COPPIE.exists():
        COPPIE.parent.mkdir(parents=True, exist_ok=True)
        pd.concat([exit_opportunities(load_match(m)) for m in match_ids()], ignore_index=True).to_pickle(COPPIE)
    return pd.read_pickle(COPPIE)


def testi_in_fila(fig, x, y, pezzi, **kw) -> float:
    """Pezzi di testo (testo, colore) uno dopo l'altro sulla stessa linea; restituisce la x finale."""
    r = fig.canvas.get_renderer()
    for testo, colore in pezzi:
        t = fig.text(x, y, testo, color=colore, **kw)
        x += t.get_window_extent(r).width / W
    return x


def vista_arrivo(ax, P, soglia, w_px, h_px):
    """arrival_time: dove il difensore d'esempio arriva in tempo, come nella clip 2."""
    mid, eid = va.EXAMPLES["step out"]
    r = P[(P.match_id == mid) & (P.event_id == eid)]
    c = r.loc[r.arrival_time.idxmin()]
    s = 1.0 if c.attacking_side == "left_to_right" else -1.0
    d, v = np.array([s * c.x, s * c.y]), np.array([s * c.vx, s * c.vy])
    b = np.array([s * c.target_x, s * c.target_y])

    gx, gy = np.linspace(d[0] - 30, d[0] + 30, 480), np.linspace(d[1] - 30, d[1] + 30, 480)
    GX, GY = np.meshgrid(gx, gy)
    T = arrival_time(d, v, np.column_stack([GX.ravel(), GY.ravel()])).reshape(GX.shape)

    # inquadratura: la zona e il ricevitore, con margine, alla proporzione del riquadro
    dentro = T <= soglia
    xs, ys = np.r_[GX[dentro], b[0]], np.r_[GY[dentro], b[1]]
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    alto = max(np.ptp(ys), np.ptp(xs) * h_px / w_px) * 1.3
    largo = alto * w_px / h_px
    m = load_match(mid).meta
    Pitch(pitch_type="skillcorner", pitch_length=float(m["pitch_length"]), pitch_width=float(m["pitch_width"]),
          pitch_color=va._BG, line_color=va._LINES, linewidth=1.4, goal_type="box", line_zorder=1).draw(ax=ax)
    ax.set_xlim(cx - largo / 2, cx + largo / 2)
    ax.set_ylim(cy - alto / 2, cy + alto / 2)
    ax.set_aspect("auto")
    ax.set_axis_off()

    # la zona come nell'animazione: piena vicino al difensore, tenue sul bordo della soglia
    img = np.zeros((*T.shape, 4))
    img[..., :3] = to_rgb(va._ZONE)
    img[..., 3] = np.where(dentro, 0.30 + (0.054 - 0.30) * np.clip(T / soglia, 0, 1), 0)
    ax.imshow(img, origin="lower", extent=(gx[0], gx[-1], gy[0], gy[-1]), interpolation="bilinear", zorder=2)
    for lw, a in ((14, 0.16), (7, 0.22), (3, 1.0)):
        ax.contour(GX, GY, T, levels=[soglia], colors=va._HIGHLIGHT, linewidths=va.px_in_punti(lw), alpha=a,
                   zorder=2.5)
    alone = [patheffects.withStroke(linewidth=4, foreground=va._BG)]
    cs = ax.contour(GX, GY, T, levels=[1.0], colors=va._SOFT, linewidths=1.3, linestyles=[(0, (3, 3))], alpha=0.8,
                    zorder=2.6)
    for t in ax.clabel(cs, fmt={1.0: "1 s"}, fontsize=13, inline=True, inline_spacing=6):
        t.set_color(va._SOFT)

    # il difensore, con la sua scia degli ultimi 0.5 s alla velocità del rilascio; il ricevitore
    diam = 22
    ax.plot([d[0] - 0.5 * v[0], d[0]], [d[1] - 0.5 * v[1], d[1]], color=va._HIGHLIGHT, alpha=0.5,
            lw=va.px_in_punti(5), solid_capstyle="round", zorder=4)
    ax.scatter([d[0]], [d[1]], s=va.px_in_punti(diam * 2.6) ** 2, color=va._HIGHLIGHT, alpha=0.2, lw=0, zorder=4.5)
    ax.scatter([d[0]], [d[1]], s=va.px_in_punti(diam) ** 2, color=va._HIGHLIGHT, edgecolors=va._BG,
               linewidths=va.px_in_punti(3), zorder=5)
    ax.scatter([b[0]], [b[1]], s=va.px_in_punti(diam * 2.1) ** 2, facecolors="none", edgecolors=va._FG,
               linewidths=va.px_in_punti(3), zorder=5)
    # il tempo fino al ricevitore sul segmento che li unisce; la soglia sul bordo destro della zona
    ax.plot([d[0], b[0]], [d[1], b[1]], color=va._FG, lw=1.6, ls=(0, (2, 3)), alpha=0.75, zorder=4)
    ax.text(b[0], b[1] - alto * 0.075, f"{c.arrival_time:.1f} s", color=va._FG, fontsize=17, weight="bold",
            ha="center", va="top", path_effects=alone, zorder=6)
    j = np.argmax(np.where(dentro, GX, -np.inf))
    ax.text(GX.flat[j] + largo * 0.03, GY.flat[j], f"{soglia:.2f} s", color=va._HIGHLIGHT, fontsize=16,
            va="center", path_effects=alone, zorder=6)
    return c


def vista_tabella(fig, x_px, y_alto, w_px, P, soglia):
    """exit_opportunities: le righe vere dei due passaggi d'esempio, i difensori più vicini in tempo."""
    colonne = [("match_id", "{:d}"), ("release_frame", "{:d}"), ("defender_id", "{:d}"),
               ("arrival_time", "{:.2f}"), ("exits", "{}")]
    righe = []
    for gruppo in ("step out", "hold"):
        mid, eid = va.EXAMPLES[gruppo]
        r = P[(P.match_id == mid) & (P.event_id == eid)].sort_values("arrival_time").head(3)
        righe += [r.iloc[k] for k in range(len(r))] + [None]
    larghezze = [len(n) for n, _ in colonne]
    spazio = 2
    car = w_px / (sum(larghezze) + spazio * (len(colonne) - 1)) / W       # larghezza di un carattere, in figura
    r = fig.canvas.get_renderer()
    prova = fig.text(0, 0, "0" * 10, fontproperties=mono(10))
    fp = mono(min(16.5, 10 * car / (prova.get_window_extent(r).width / 10 / W)))
    prova.remove()
    passo = 0.0335

    def scrivi(y, valori, colori):
        x = x_px / W
        for (nome, _), larga, val, col in zip(colonne, larghezze, valori, colori):
            fig.text(x, y, val, color=col, fontproperties=fp, va="baseline")
            x += (larga + spazio) * car

    y = y_alto
    scrivi(y, [n for n, _ in colonne], [va._SOFT] * len(colonne))
    fig.add_artist(Line2D([x_px / W, x_px / W + (sum(larghezze) + spazio * (len(colonne) - 1)) * car],
                          [y - 0.014] * 2, color=va._LINES, lw=1.5, transform=fig.transFigure))
    y -= passo * 1.25
    for riga in righe:
        if riga is None:
            fig.text(x_px / W, y + 0.006, "…", color=va._SOFT, fontproperties=fp, va="baseline")
            y -= passo
            continue
        poteva = riga.arrival_time < soglia
        colore = va._HIGHLIGHT if poteva else va._SOFT
        valori = [fmt.format(int(riga[n]) if fmt == "{:d}" else (bool(riga[n]) if n == "exits" else riga[n]))
                  for n, fmt in colonne]
        colori = [colore] * 4 + [va._FG if poteva else colore]     # chi poteva: esce (True) o tiene (False)
        scrivi(y, valori, colori)
        y -= passo
    return y


def vista_soglia(ax, P, soglia):
    """situations: i tempi di arrivo di chi è uscito a palla in volo; 9 su 10 sotto la soglia."""
    ref = P.exits_in_flight & P.exit_type.isin(MAIN_EXIT_TYPES)
    t = P.arrival_time[ref].to_numpy()
    bordi = np.arange(0, 4.51, 0.1)
    n, _ = np.histogram(t, bordi)
    sotto = bordi[:-1] < soglia - 1e-9
    ax.bar(bordi[:-1][sotto], n[sotto], width=0.1, align="edge", color=va._HIGHLIGHT, alpha=0.85,
           edgecolor=va._BG, linewidth=1.2)
    ax.bar(bordi[:-1][~sotto], n[~sotto], width=0.1, align="edge", color=va._DEFENDER, alpha=0.75,
           edgecolor=va._BG, linewidth=1.2)
    alto = n.max() * 1.32
    ax.axvline(soglia, ymax=0.93, color=va._FG, lw=1.8, ls=(0, (4, 3)))
    ax.text(soglia + 0.08, alto * 0.93, f"{soglia:.2f} s", color=va._FG, fontsize=17, weight="bold", va="top")
    ax.text(soglia - 0.1, alto * 0.93, "9 in 10\nstep outs", color=va._HIGHLIGHT, fontsize=15, ha="right",
            va="top", linespacing=1.25)
    ax.set_xlim(0, 4.5)
    ax.set_ylim(0, alto)
    for lato in ("top", "right", "left"):
        ax.spines[lato].set_visible(False)
    ax.spines["bottom"].set_color(va._SOFT)
    ax.set_yticks([])
    ax.set_xticks(range(5), [f"{k} s" for k in range(5)])
    ax.tick_params(axis="x", colors=va._SOFT, labelsize=14, length=0, pad=8)
    ax.set_facecolor("none")
    return float(np.mean(t < soglia))


def slide_open_source():
    P = coppie()
    soglia = calibrate_threshold(P)
    assert f"{soglia:.2f}" == "2.18", f"soglia {soglia:.4f}: non è quella del README"
    fig = nuova_figura()
    fig.text(0.035, 0.935, "Every step is a function you can reuse", color=va._FG, fontsize=40, weight="bold",
             va="top")
    fig.text(0.035, 0.855, "An open-source Python package, under MIT licence. Two commands reproduce every number, "
             "from SkillCorner open data at a pinned commit.", color=va._SOFT, fontsize=20, va="top")

    # tre colonne: un disegno dai dati veri, il nome della funzione, cosa fa
    larghe, gap, x0 = [480, 730, 480], 48, 67
    xs = [x0, x0 + larghe[0] + gap, x0 + larghe[0] + larghe[1] + 2 * gap]
    y0, y1 = 0.465, 0.765
    h_px = (y1 - y0) * H
    vista_arrivo(fig.add_axes([xs[0] / W, y0, larghe[0] / W, y1 - y0]), P, soglia, larghe[0], h_px)
    vista_tabella(fig, xs[1], y1 - 0.025, larghe[1], P, soglia)
    quota = vista_soglia(fig.add_axes([xs[2] / W + 0.004, y0 + 0.045, larghe[2] / W - 0.008, y1 - y0 - 0.045]),
                         P, soglia)
    assert round(quota, 2) == 0.90
    nomi = [("arrival.", "arrival_time"), ("opportunities.", "exit_opportunities"), ("opportunities.", "situations")]
    testi = ["Where a player can get in time, from position\nand speed. Works with any tracking data.",
             "Every defender who could step out, on every pass,\nwith frame numbers: clips for a video session.",
             "Recalibrates the threshold on new data. Here,\n9 in 10 step outs needed under 2.18 s."]
    for x, (modulo, funzione), testo in zip(xs, nomi, testi):
        testi_in_fila(fig, x / W, 0.408, [(modulo, va._SOFT), (funzione, va._HIGHLIGHT)], fontproperties=mono(22),
                      va="baseline")
        fig.text(x / W, 0.383, testo, color=va._SOFT, fontsize=16.5, va="top", linespacing=1.45)

    fig.add_artist(Line2D([0.035, 0.965], [0.268] * 2, color=va._LINES, lw=1.5, transform=fig.transFigure))

    # in basso: riprodurre, e cosa viene dopo
    fig.text(0.035, 0.215, "Reproduce", color=va._FG, fontsize=19, weight="bold", va="baseline")
    comandi = [(f"git clone {REPO}", ""), ("pip install .", ""),
               ("python -m step_out_or_hold run", "        # every number in the README"),
               ("python -m step_out_or_hold robustness", " # every robustness variant")]
    for k, (comando, nota) in enumerate(comandi):
        testi_in_fila(fig, 0.035, 0.168 - 0.04 * k, [("$ ", va._HIGHLIGHT), (comando, va._FG), (nota, va._SOFT)],
                      fontproperties=mono(16), va="baseline")
    xn = 0.64
    fig.text(xn, 0.215, "Next", color=va._FG, fontsize=19, weight="bold", va="baseline")
    for k, testo in enumerate(["Evaluate a full season, with the same code:", "sharper estimates, team comparisons,",
                               "the threshold recalibrated on the new data."]):
        fig.text(xn, 0.168 - 0.04 * k, testo, color=va._FG if k == 0 else va._SOFT, fontsize=18, va="baseline")

    # i loghi, come nella slide del titolo, in piccolo in basso a destra
    sc, py = logo("skillcorner"), logo("pysport")
    h_sc, h_py, g = 26, 46, 26
    totale = larghezza_logo(sc, h_sc) + 2 * g + larghezza_logo(py, h_py)
    x, yc = W * 0.965 - totale, 0.052
    x = disegna_logo(fig, sc, x, yc, h_sc)
    fig.text((x + g) / W, yc, "×", color=va._SOFT, fontsize=18, ha="center", va="center")
    disegna_logo(fig, py, x + 2 * g, yc, h_py)
    return fig


# --- uscita -------------------------------------------------------------------------------

def salva(fig, nome):
    out = USCITA / f"{nome}.png"
    fig.savefig(out, dpi=va.DPI_BASE, facecolor=va._BG)
    plt.close(fig)
    print(out)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--varianti", action="store_true", help="il titolo con ogni font, e un foglio 2x2")
    args = parser.parse_args(argv)
    USCITA.mkdir(parents=True, exist_ok=True)
    sfondo = sfondo_azione()
    if args.varianti:
        from PIL import Image, ImageDraw
        foglio = Image.new("RGB", (W, H), va._BG)
        for k, nome in enumerate(FONT_TITOLO):
            img = Image.open(salva(slide_titolo(sfondo, nome), f"0a-titolo-{nome}")).convert("RGB")
            x, y = (k % 2) * W // 2, (k // 2) * H // 2
            foglio.paste(img.resize((W // 2, H // 2), Image.LANCZOS), (x, y))
            ImageDraw.Draw(foglio).text((x + 12, y + 8), nome, fill="yellow")
        foglio.save(USCITA / "0a-titolo-varianti.png")
        print(USCITA / "0a-titolo-varianti.png")
        return
    salva(slide_titolo(sfondo, titolo=False), "0-apertura")
    salva(slide_titolo(sfondo), "0a-titolo")
    salva(slide_regola(), "0b-regola")
    salva(slide_open_source(), "8-open-source")


if __name__ == "__main__":
    main()
