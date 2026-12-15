"""Animazione per il video della consegna: "Same chance, two decisions" in movimento (concetto B).

Un passaggio per volta, poi il confronto:

1. il passaggio in cui il difensore esce: l'azione a velocità reale mentre la camera stringe;
   il pallone parte e tutto si ferma; dal difensore cresce la zona che raggiunge in tempo
   (modello di arrivo della submission), con l'orologio, fino alla soglia di 2.18 s; poi il
   volo al rallentatore, con la sua corsa e il pressing registrato da SkillCorner;
2. il passaggio in cui il difensore tiene: stessa sequenza, più corta;
3. dissolvenza sulla figura del README (docs/who_could_step_out.png), su cui il video si ferma.

I due passaggi, la palette e il calcolo della zona vengono dalla submission (figures.py,
arrival.py), così l'animazione e la figura del README non possono divergere. I dati si
leggono con il loader della submission, dalla cache al commit fissato.

Le durate delle scene stanno in DURATE e i testi a schermo in TESTI: si allineano alla voce
senza toccare il resto. Uso:

    .venv/bin/python scripts/video_animazione.py                  # MP4 1920x1080, 30 fps
    .venv/bin/python scripts/video_animazione.py --anteprima      # 960x540, 15 fps, veloce
    .venv/bin/python scripts/video_animazione.py --fotogrammi 5 12 30   # solo PNG a quei secondi
    .venv/bin/python scripts/video_animazione.py --clip           # 5 clip + la figura, per le slide
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as patheffects  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import contourpy  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.legend_handler import HandlerPatch  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402
from mplsoccer import Pitch  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "submission" / "src"))
from step_out_or_hold.arrival import arrival_time  # noqa: E402
from step_out_or_hold.data import load_match  # noqa: E402
from step_out_or_hold.figures import (  # noqa: E402
    _ATTACKER, _BG, _DEFENDER, _FG, _HIGHLIGHT, _LINES, _SOFT, _ZONE, EXAMPLES, use_font)
from step_out_or_hold.opportunities import exit_opportunities  # noqa: E402

SOGLIA = 2.18            # s, dal run della submission (results/run.log)
FIGURA_C = ROOT / "submission" / "docs" / "who_could_step_out.png"
USCITA = ROOT / "figures" / "video"
FPS_TRACKING = 10

# Durate in secondi di video. "lead": il tempo prima del rilascio, a velocità reale (quindi
# anche secondi reali); "volo": il volo del pallone (1.3 s reali) al rallentatore; "dopo": il
# seguito della ricezione, a velocità RALLENTI_DOPO (2.5 s di video = 1 s reale).
DURATE = {
    "step out": dict(apertura=1.5, lead=3.3, ferma=1.0, zona=7.0, soglia=3.0, volo=5.2, dopo=2.5,
                     fine=2.0, dissolvenza=0.8),
    # secondo passaggio accorciato il 15/12 (era lead 2.5, zona 4.0, soglia 2.5): la voce ci sta
    # in meno tempo e il video deve stare nei 3 minuti
    "hold": dict(apertura=0.0, lead=1.8, ferma=0.8, zona=3.0, soglia=1.8, volo=5.2, dopo=2.0,
                 fine=2.0, dissolvenza=0.8),
    "figura": dict(dissolvenza=1.5, fermo=11.0),
}
RALLENTI_DOPO = 0.4      # velocità del tempo dopo la ricezione

# Testi a schermo, in inglese come il README. {ritardo}: secondi fra il rilascio e il pressing.
TESTI = {
    "step out": dict(
        lead=("", ""),
        zona=("Where can he get in time?", "His reach, from his position and speed as the pass leaves"),
        soglia=("He could step out", "1.8 s to the receiver: under the 2.18 s threshold"),
        volo=("He steps out", "SkillCorner records a pressing {ritardo:.1f} s after the release"),
    ),
    "hold": dict(
        lead=("Another pass", ""),
        zona=("The same chance", "1.8 s to the receiver: under the 2.18 s threshold"),
        soglia=("The same chance", "1.8 s to the receiver: under the 2.18 s threshold"),
        volo=("He holds", "He keeps his position: nobody steps out"),
    ),
}
FONTE = "SkillCorner open data · A-League 2024/25"

# Clip per le slide: ognuna finisce su un fotogramma fermo, che resta a schermo finché si
# parla. (nome, esempio, primo segmento, ultimo segmento). Le dissolvenze dal nero e verso la
# figura restano fuori: le fa la transizione fra le slide. La sesta "clip" è la figura stessa.
CLIP = [
    ("1-azione", "step out", "apertura", "ferma"),
    ("2-zona", "step out", "zona", "soglia"),
    ("3-esce", "step out", "volo", "fine"),
    ("4-secondo-passaggio", "hold", "lead", "soglia"),
    ("5-tiene", "hold", "volo", "fine"),
]

LARGHEZZA, ALTEZZA = 1920, 1080     # pixel del video finale; misure in pixel riferite a questa scala
DPI_BASE = 100                     # figura di 19.2 x 10.8 pollici: 1920 x 1080 a 100 dpi
DPI = DPI_BASE                     # 50 in anteprima: tutto scala insieme


# --- dati di un esempio -----------------------------------------------------------------

@dataclass
class Esempio:
    gruppo: str
    s: float                    # +1 se la squadra attacca da sinistra a destra, -1 altrimenti
    release: int
    reception: int
    exit_frame: float | None    # inizio del pressing (solo per l'uscita)
    arrivo: float               # tempo di arrivo del difensore sul ricevitore, s
    f0: int                     # primo frame dei dati caricati
    ids: np.ndarray
    colori: list
    difensore: int              # indice del difensore evidenziato in ids
    pos: CubicSpline            # frame -> (n_giocatori, 2)
    rilevato: np.ndarray        # (n_frame, n_giocatori), bool
    palla: CubicSpline          # frame -> (2,)
    passatore: tuple
    bersaglio: tuple
    gx: np.ndarray
    gy: np.ndarray
    T: np.ndarray               # tempo di arrivo sulla griglia
    camera_azione: tuple        # (cx, cy, larghezza)
    camera_campo: tuple
    lunghezza: float
    larghezza: float

    def posizioni(self, f):
        return self.pos(f).reshape(len(self.ids), 2)

    def rilevati(self, f):
        i = int(np.clip(round(f) - self.f0, 0, len(self.rilevato) - 1))
        return self.rilevato[i]


def prepara(gruppo: str, lead_s: float, dopo_s: float) -> Esempio:
    mid, eid = EXAMPLES[gruppo]
    m = load_match(mid)
    P = exit_opportunities(m)
    rows = P[P.event_id == eid]
    r0 = rows.iloc[0]
    c = rows.loc[rows.arrival_time.idxmin()]
    s = 1.0 if r0.attacking_side == "left_to_right" else -1.0
    release, reception = int(r0.release_frame), int(r0.reception_frame)
    f0 = release - int(round(lead_s * FPS_TRACKING)) - 8
    f1 = reception + int(np.ceil(dopo_s * FPS_TRACKING)) + 4

    pl = m.players[(m.players.frame >= f0) & (m.players.frame <= f1)]
    X = pl.pivot(index="frame", columns="player_id", values="x").sort_index()
    Y = pl.pivot(index="frame", columns="player_id", values="y").sort_index()
    D = pl.pivot(index="frame", columns="player_id", values="is_detected").sort_index()
    X, Y = X.interpolate(limit_direction="both"), Y.interpolate(limit_direction="both")
    ids = X.columns.to_numpy()
    frames = X.index.to_numpy()
    if frames[0] != f0 or frames[-1] != f1 or len(frames) != f1 - f0 + 1:
        raise ValueError(f"frame mancanti fra {f0} e {f1} nella partita {mid}")
    xy = np.stack([s * X.to_numpy(), s * Y.to_numpy()], axis=2).reshape(len(frames), -1)
    pos = CubicSpline(frames, xy, axis=0)
    rilevato = D.fillna(False).to_numpy(bool)

    b = m.ball[(m.ball.frame >= f0) & (m.ball.frame <= f1)].set_index("frame").sort_index()
    b = b[["x", "y"]].interpolate(limit_direction="both")
    palla = CubicSpline(b.index.to_numpy(), s * b.to_numpy(), axis=0)

    team = {p["id"]: p["team_id"] for p in m.meta["players"]}
    colori = [_DEFENDER if team.get(int(i)) != r0.attacking_team_id else _ATTACKER for i in ids]
    difensore = int(np.flatnonzero(ids == c.defender_id)[0])

    # zona: tempo di arrivo del difensore su una griglia attorno a lui (come nella figura C)
    cx, cy = s * c.x, s * c.y
    gx = np.linspace(cx - 26, cx + 26, 420)
    gy = np.linspace(cy - 26, cy + 26, 420)
    GX, GY = np.meshgrid(gx, gy)
    T = arrival_time(np.array([cx, cy]), np.array([s * c.vx, s * c.vy]),
                     np.column_stack([GX.ravel(), GY.ravel()])).reshape(GX.shape)

    passatore = (s * r0.passer_x, s * r0.passer_y)
    bersaglio = (s * r0.target_x, s * r0.target_y)
    dentro = T <= SOGLIA
    punti_x = np.r_[GX[dentro], passatore[0], bersaglio[0], cx]
    punti_y = np.r_[GY[dentro], passatore[1], bersaglio[1], cy]
    lunghezza, larghezza = float(m.meta["pitch_length"]), float(m.meta["pitch_width"])
    camera_azione = inquadra(punti_x, punti_y)
    camera_campo = (0.0, 0.0, max(lunghezza + 10, (larghezza + 10) * 16 / 9))

    exit_frame = float(c.exit_start_frame) if c.exits_in_flight else None
    return Esempio(gruppo, s, release, reception, exit_frame, float(c.arrival_time), f0, ids, colori,
                   difensore, pos, rilevato, palla, passatore, bersaglio, gx, gy, T, camera_azione,
                   camera_campo, lunghezza, larghezza)


def inquadra(xs, ys, margine=2.5, minimo=58.0):
    """Camera 16:9 che contiene i punti fra il 9% (legenda) e il 79% (titoli) dell'altezza."""
    x0, x1 = xs.min() - margine, xs.max() + margine
    y0, y1 = ys.min() - margine, ys.max() + margine
    w = max(x1 - x0, (y1 - y0) / 0.70 * 16 / 9, minimo)
    h = w * 9 / 16
    return ((x0 + x1) / 2, (y0 + y1) / 2 + (0.5 - 0.44) * h, w)


# --- linea del tempo --------------------------------------------------------------------

def liscio(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


def morbido(u):
    """Ease in-out più dolce di liscio, per la camera."""
    u = np.clip(u, 0.0, 1.0)
    return u * u * u * (u * (6 * u - 15) + 10)


@dataclass
class Segmento:
    inizio: float
    fine: float
    esempio: str | None     # "step out", "hold" o None (figura)
    tipo: str


def linea_del_tempo():
    segmenti, t = [], 0.0
    for gruppo in ("step out", "hold"):
        d = DURATE[gruppo]
        for tipo in ("apertura", "lead", "ferma", "zona", "soglia", "volo", "dopo", "fine", "dissolvenza"):
            if d[tipo] > 0:
                segmenti.append(Segmento(t, t + d[tipo], gruppo, tipo))
                t += d[tipo]
    for tipo in ("dissolvenza", "fermo"):
        segmenti.append(Segmento(t, t + DURATE["figura"][tipo], None, "figura-" + tipo))
        t += DURATE["figura"][tipo]
    return segmenti, t


# --- disegno ------------------------------------------------------------------------------

def px_in_punti(px):
    """Pixel del video a 1920 x 1080 in punti tipografici (indipendente dal dpi di uscita)."""
    return px * 72 / DPI_BASE


class Scena:
    """Gli artisti di un esempio sul suo asse, aggiornati fotogramma per fotogramma."""

    def __init__(self, fig, es: Esempio):
        self.es = es
        self.ax = fig.add_axes([0, 0, 1, 1], zorder=0)
        Pitch(pitch_type="skillcorner", pitch_length=es.lunghezza, pitch_width=es.larghezza,
              pitch_color=_BG, line_color=_LINES, linewidth=1.6, goal_type="box",
              line_zorder=1).draw(ax=self.ax)
        self.ax.set_aspect("auto")
        self.ax.set_facecolor(_BG)
        halo = [patheffects.withStroke(linewidth=4, foreground=_BG)]
        self.halo = halo

        self.zona = self.ax.imshow(np.zeros((len(es.gy), len(es.gx), 4)), origin="lower", zorder=2,
                                   extent=(es.gx[0], es.gx[-1], es.gy[0], es.gy[-1]),
                                   interpolation="bilinear")
        self.generatore = contourpy.contour_generator(es.gx, es.gy, es.T)
        self.contorni = [LineCollection([], colors=_HIGHLIGHT, linewidths=px_in_punti(lw), alpha=al,
                                        capstyle="round", joinstyle="round", zorder=2.5)
                         for lw, al in ((14, 0.16), (7, 0.22), (3, 1.0))]
        self.alfa_contorni = [0.16, 0.22, 1.0]
        for lc in self.contorni:
            self.ax.add_collection(lc)
        self.code = LineCollection([], linewidths=px_in_punti(4), capstyle="round", zorder=4)
        self.ax.add_collection(self.code)
        (self.corsa,) = self.ax.plot([], [], color=_HIGHLIGHT, lw=px_in_punti(6), solid_capstyle="round",
                                     zorder=5)
        self.rilevati = self.ax.scatter([], [], zorder=6, linewidths=px_in_punti(2.5), edgecolors=_BG)
        self.stimati = self.ax.scatter([], [], zorder=6, linewidths=px_in_punti(2.5), linestyles="--")
        self.alone = self.ax.scatter([], [], zorder=6.5, color=_HIGHLIGHT, linewidths=0)
        self.evidenziato = self.ax.scatter([], [], zorder=7, linewidths=px_in_punti(3), edgecolors=_BG)
        self.scia_palla = LineCollection([], zorder=7.8, capstyle="butt")
        self.ax.add_collection(self.scia_palla)
        self.impulso = self.ax.scatter([], [], zorder=6, facecolors="none", edgecolors=_HIGHLIGHT)
        self.palla = self.ax.scatter([], [], zorder=8, color=_FG, edgecolors=_BG, linewidths=px_in_punti(2))

        px, py = es.passatore
        tx, ty = es.bersaglio
        self.freccia = self.ax.annotate(
            "", xy=(tx, ty), xytext=(px, py), zorder=3,
            arrowprops=dict(arrowstyle="-|>", color=_FG, lw=px_in_punti(3), ls=(0, (4, 3)),
                            mutation_scale=22, shrinkA=10, shrinkB=14))
        self.anello = self.ax.scatter([tx], [ty], zorder=7, facecolors="none", edgecolors=_FG,
                                      linewidths=px_in_punti(3.5))
        self.ricevitore = self.ax.text(tx - 2.0, ty - 0.4, "receiver", color=_FG, fontsize=17, ha="right",
                                       va="top", path_effects=halo, zorder=9)
        dx, dy = es.posizioni(es.release)[es.difensore]
        sopra = es.gruppo == "step out"
        self.etichetta_arrivo = self.ax.text(dx, dy + (2.2 if sopra else -2.6),
                                             f"{es.arrivo:.1f} s to the receiver", ha="center", va="center",
                                             color=_HIGHLIGHT, fontsize=19, weight="bold", path_effects=halo,
                                             zorder=9)
        self.etichetta_soglia = self.ax.text(0, 0, f"{SOGLIA:.2f} s", color=_HIGHLIGHT, fontsize=16,
                                             ha="left", va="center", path_effects=halo, zorder=9)
        self.segno_evento = self.ax.scatter([], [], zorder=7.5, facecolors=_BG, edgecolors=_FG,
                                            linewidths=px_in_punti(3), marker="D")
        if es.exit_frame is not None:
            ex, ey = es.posizioni(es.exit_frame)[es.difensore]
        else:
            ex, ey = 0.0, 0.0
        self.punto_evento = (ex, ey)
        self.etichetta_evento = self.ax.text(ex + 1.3, ey + 1.3, "pressing recorded", color=_FG, fontsize=17,
                                             ha="left", va="bottom", path_effects=halo, zorder=9,
                                             weight="bold")
        self.punto_soglia = self._punto_destro(SOGLIA)

    def _punto_destro(self, livello):
        """Punto più a destra del bordo della zona a quel livello, per l'etichetta della soglia."""
        es = self.es
        dentro = es.T <= livello
        j = np.flatnonzero(dentro.any(axis=0)).max()
        i = np.flatnonzero(dentro[:, j])
        return es.gx[j], es.gy[int(i.mean())]

    def mostra(self, visibile: bool):
        self.ax.set_visible(visibile)

    def aggiorna(self, st: dict):
        es, ax = self.es, self.ax
        cx, cy, w = st["camera"]
        h = w * ALTEZZA / LARGHEZZA
        ax.set_xlim(cx - w / 2, cx + w / 2)
        ax.set_ylim(cy - h / 2, cy + h / 2)
        px_per_m = LARGHEZZA / w
        diam = float(np.clip(0.95 * px_per_m, 15, 30))         # pixel
        size = px_in_punti(diam) ** 2

        f = st["frame"]
        P = es.posizioni(f)
        det = es.rilevati(f)
        idx = np.arange(len(es.ids))
        hl = st["evidenzia"]
        altri = idx != es.difensore if hl > 0 else np.ones(len(idx), bool)
        colori = np.array([to_rgb(c) for c in es.colori])

        a = altri & det
        self.rilevati.set_offsets(P[a])
        self.rilevati.set_facecolors(colori[a])
        self.rilevati.set_sizes(np.full(a.sum(), size))
        b = altri & ~det
        self.stimati.set_offsets(P[b])
        self.stimati.set_facecolors([(*c, 0.35) for c in colori[b]])
        self.stimati.set_edgecolors([(*c, 0.9) for c in colori[b]])
        self.stimati.set_sizes(np.full(b.sum(), size))
        if hl > 0:
            c0, c1 = np.array(to_rgb(_DEFENDER)), np.array(to_rgb(_HIGHLIGHT))
            self.evidenziato.set_offsets(P[[es.difensore]])
            self.evidenziato.set_facecolors([tuple(c0 + (c1 - c0) * hl)])
            self.evidenziato.set_sizes([px_in_punti(diam * (1 + 0.3 * hl)) ** 2])
            self.alone.set_offsets(P[[es.difensore]])
            self.alone.set_sizes([px_in_punti(diam * 2.6) ** 2])
            self.alone.set_alpha(0.20 * hl)
        else:
            self.evidenziato.set_offsets(np.empty((0, 2)))
            self.alone.set_offsets(np.empty((0, 2)))

        # code: ultimi 0.5 s di movimento di ogni giocatore (come nella figura C)
        ff = np.linspace(f - 5, f, 9)
        ff = np.clip(ff, es.f0, None)
        traccia = np.stack([es.posizioni(x) for x in ff], axis=1)       # (n, 9, 2)
        colori_coda = [(*to_rgb(_HIGHLIGHT if (i == es.difensore and hl > 0) else es.colori[i]), 0.35)
                       for i in idx]
        self.code.set_segments(list(traccia))
        self.code.set_color(colori_coda)
        self.code.set_linewidths(px_in_punti(max(3.0, diam * 0.22)))

        # corsa del difensore dal rilascio
        if st["corsa"] and f > es.release:
            fc = np.linspace(es.release, f, max(2, int((f - es.release) * 4) + 2))
            xy = np.array([es.posizioni(x)[es.difensore] for x in fc])
            self.corsa.set_data(xy[:, 0], xy[:, 1])
        else:
            self.corsa.set_data([], [])

        if st["impulso"] is not None:
            u = st["impulso"]
            self.impulso.set_offsets(P[[es.difensore]])
            self.impulso.set_sizes([px_in_punti(diam * (1.2 + 3.5 * u)) ** 2])
            self.impulso.set_linewidths([px_in_punti(4 * (1 - u) + 0.5)])
            self.impulso.set_alpha(float(1 - u))
        else:
            self.impulso.set_offsets(np.empty((0, 2)))

        pb = es.palla(f)
        self.palla.set_offsets([pb])
        self.palla.set_sizes([px_in_punti(diam * 0.62) ** 2])
        if st["scia_palla"] > 0:
            fb = np.linspace(max(es.release, f - 3.5), f, 10)
            xy = np.array([es.palla(x) for x in fb])
            seg = np.stack([xy[:-1], xy[1:]], axis=1)
            alfa = np.linspace(0.0, 0.75, len(seg)) * st["scia_palla"]
            self.scia_palla.set_segments(list(seg))
            self.scia_palla.set_color([(1, 1, 1, a) for a in alfa])
            self.scia_palla.set_linewidths(px_in_punti(diam * 0.45))
        else:
            self.scia_palla.set_segments([])

        # passaggio e ricevitore
        a = st["passaggio"]
        self.freccia.arrow_patch.set_alpha(0.85 * a)
        self.anello.set_alpha(a)
        self.anello.set_sizes([px_in_punti(diam * 2.1 * (1 + 0.35 * st["lampo"])) ** 2])
        self.ricevitore.set_alpha(a)

        # zona
        tau, luce = st["tau"], st["luce_zona"]
        if tau is not None and tau > 0.02 and luce > 0:
            T = es.T
            alfa = 0.30 + (0.054 - 0.30) * np.clip(T / SOGLIA, 0, 1)
            bordo = np.clip((tau - T) / 0.04, 0, 1)
            img = np.zeros((*T.shape, 4))
            img[..., :3] = _ZONE
            img[..., 3] = alfa * bordo * luce
            self.zona.set_data(img)
            self.zona.set_visible(True)
            linee = self.generatore.lines(tau) if np.nanmin(T) < tau else []
            for lc, al in zip(self.contorni, self.alfa_contorni):
                lc.set_segments(linee)
                lc.set_alpha(al * luce)
        else:
            self.zona.set_visible(False)
            for lc in self.contorni:
                lc.set_segments([])

        self.etichetta_arrivo.set_alpha(st["arrivo"])
        sx, sy = self.punto_soglia
        self.etichetta_soglia.set_position((sx + 1.0, sy))
        self.etichetta_soglia.set_alpha(st["soglia"])
        if st["evento"] > 0:
            self.segno_evento.set_offsets([self.punto_evento])
            self.segno_evento.set_sizes([px_in_punti(diam * 0.75 * (1 + 0.6 * (1 - st["evento"]))) ** 2])
            self.segno_evento.set_alpha(st["evento"])
            self.etichetta_evento.set_alpha(st["evento"])
        else:
            self.segno_evento.set_offsets(np.empty((0, 2)))
            self.etichetta_evento.set_alpha(0)


class _ManigliaCerchio(HandlerPatch):
    """Cerchio (tratteggiato) nella legenda, per le posizioni stimate."""

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        c = Circle((width / 2 - xdescent, height / 2 - ydescent), 0.42 * height)
        self.update_prop(c, orig_handle, legend)
        c.set_transform(trans)
        return [c]


class Video:
    def __init__(self, esempi: dict[str, Esempio]):
        use_font()
        self.fig = plt.figure(figsize=(LARGHEZZA / DPI_BASE, ALTEZZA / DPI_BASE), dpi=DPI, facecolor=_BG)
        self.esempi = esempi
        self.scene = {g: Scena(self.fig, es) for g, es in esempi.items()}

        # fascia scura in alto, per leggere i titoli sopra il campo
        band = self.fig.add_axes([0, 0.70, 1, 0.30], zorder=1)
        grad = np.zeros((100, 2, 4))
        grad[..., :3] = to_rgb(_BG)
        grad[..., 3] = np.linspace(0, 0.92, 100)[:, None] ** 1.4
        band.imshow(grad, aspect="auto", origin="lower", extent=(0, 1, 0, 1))
        band.set_axis_off()
        self.band = band
        band_low = self.fig.add_axes([0, 0, 1, 0.12], zorder=1)
        grad2 = grad.copy()
        grad2[..., 3] = np.linspace(0.85, 0, 100)[:, None] ** 1.4
        band_low.imshow(grad2, aspect="auto", origin="lower", extent=(0, 1, 0, 1))
        band_low.set_axis_off()
        self.band_low = band_low

        self.titolo = self.fig.text(0.035, 0.935, "", color=_FG, fontsize=40, weight="bold", va="top")
        self.sottotitolo = self.fig.text(0.035, 0.855, "", color=_SOFT, fontsize=21, va="top")
        self.orologio = self.fig.text(0.965, 0.945, "", color=_HIGHLIGHT, fontsize=50, weight="bold",
                                      ha="right", va="top")
        self.didascalia = self.fig.text(0.965, 0.872, "", color=_SOFT, fontsize=17, ha="right", va="top")
        self.fonte = self.fig.text(0.965, 0.03, FONTE, color=_SOFT, fontsize=13, ha="right", va="bottom")
        handles = [Line2D([], [], ls="", marker="o", ms=11, color=_DEFENDER, mec=_BG, label="defenders"),
                   Line2D([], [], ls="", marker="o", ms=11, color=_ATTACKER, mec=_BG, label="attackers"),
                   Line2D([], [], ls="", marker="o", ms=12, color=_HIGHLIGHT, mec=_BG,
                          label="defender who could step out"),
                   Line2D([], [], ls="", marker="o", ms=7, color=_FG, mec=_BG, label="ball"),
                   Circle((0, 0), 1, facecolor=(*to_rgb(_SOFT), 0.3), edgecolor=_SOFT, linestyle="--",
                          linewidth=1.4, label="position estimated off camera")]
        self.legenda = self.fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.03, 0.015),
                                       ncol=5, frameon=False, labelcolor=_SOFT, fontsize=14,
                                       handletextpad=0.4, columnspacing=1.8,
                                       handler_map={Circle: _ManigliaCerchio()})

        self.ax_figura = self.fig.add_axes([0, 0, 1, 1], zorder=10)
        img = plt.imread(FIGURA_C)
        h, w = img.shape[:2]
        self.ax_figura.imshow(img, extent=(0, w, h, 0))
        # stessa proporzione del video, con bande del colore di fondo (la figura ha lo stesso fondo)
        H = w * ALTEZZA / LARGHEZZA
        self.ax_figura.set_xlim(0, w)
        self.ax_figura.set_ylim(h / 2 + H / 2, h / 2 - H / 2)
        self.ax_figura.set_axis_off()
        self.immagine_figura = self.ax_figura.images[0]

        self.velo = Rectangle((0, 0), 1, 1, transform=self.fig.transFigure, color=_BG, zorder=20)
        self.fig.add_artist(self.velo)

        self.segmenti, self.durata = linea_del_tempo()

    # stato al tempo t ----------------------------------------------------------------------
    def stato(self, t):
        seg = next((s for s in self.segmenti if s.inizio <= t < s.fine), self.segmenti[-1])
        u = (t - seg.inizio) / (seg.fine - seg.inizio)
        if seg.esempio is None:
            return dict(esempio=None, figura=1.0 if seg.tipo == "figura-fermo" else liscio(u))
        st = self._stato_esempio(seg.esempio, seg.tipo, u, t - seg.inizio)
        st["esempio"] = seg.esempio
        st["figura"] = 0.0
        return st

    def _stato_esempio(self, g, tipo, u, dt=0.0):
        es = self.esempi[g]
        d = DURATE[g]
        testi = TESTI[g]
        ritardo = (es.exit_frame - es.release) / FPS_TRACKING if es.exit_frame else 0.0
        lead_frames = d["lead"] * FPS_TRACKING
        volo_frames = es.reception - es.release
        dopo_frames = d["dopo"] * RALLENTI_DOPO * FPS_TRACKING
        st = dict(frame=float(es.release), camera=es.camera_azione, evidenzia=1.0, impulso=None,
                  passaggio=1.0, lampo=0.0, tau=None, luce_zona=1.0, arrivo=0.0, soglia=0.0, evento=0.0,
                  corsa=False, velo=0.0, titolo=("", ""), alfa_titolo=1.0, orologio=None, scia_palla=0.0)
        cx, cy, w = es.camera_azione
        SPINTA = 0.07                      # la camera stringe del 7% durante il volo

        # camera di partenza: campo intero per il primo esempio, a metà strada per il secondo
        if g == "step out":
            partenza = es.camera_campo
        else:
            cx, cy, w = es.camera_azione
            partenza = (cx * 0.6, cy * 0.6, w * 1.45)

        def camera(v):
            a, b = partenza, es.camera_azione
            k = morbido(v)
            return (a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k, float(np.exp(np.log(a[2]) + (np.log(b[2]) - np.log(a[2])) * k)))

        if tipo == "apertura":
            st.update(frame=es.release - lead_frames, camera=partenza, evidenzia=0.0, passaggio=0.0,
                      velo=1 - liscio(u * 1.6), titolo=testi["lead"])
        elif tipo == "lead":
            st.update(frame=es.release - lead_frames * (1 - u), camera=camera(u), evidenzia=0.0, passaggio=0.0,
                      titolo=testi["lead"])
            if g == "hold":
                st["velo"] = 1 - liscio(u * 3)
        elif tipo == "ferma":
            st.update(evidenzia=liscio(u * 2), impulso=min(1.0, u * 1.3), passaggio=liscio(u * 1.5),
                      titolo=testi["zona"], alfa_titolo=liscio(u * 2.5))
        elif tipo == "zona":
            tau = SOGLIA * u
            passato = max(0.0, tau - es.arrivo)
            st.update(tau=tau, arrivo=liscio(passato / 0.15), lampo=float(np.exp(-passato * 6)) if tau >= es.arrivo else 0.0,
                      titolo=testi["zona"], orologio=(f"{tau:.1f} s", "time to get there", _HIGHLIGHT))
        elif tipo == "soglia":
            st.update(tau=SOGLIA, arrivo=1.0, soglia=liscio(u * 3), titolo=testi["soglia"],
                      alfa_titolo=liscio(u * 3) if testi["soglia"] != testi["zona"] else 1.0,
                      orologio=(f"{SOGLIA:.2f} s", "threshold", _HIGHLIGHT))
        elif tipo == "volo":
            f = es.release + volo_frames * u
            st.update(frame=f, tau=SOGLIA, scia_palla=1.0, camera=(cx, cy, w * (1 - SPINTA * morbido(u))), luce_zona=1 - 0.5 * liscio(u * 4), arrivo=1 - liscio(u * 5),
                      soglia=1 - liscio(u * 4), corsa=True, titolo=testi["volo"],
                      orologio=(f"{(f - es.release) / FPS_TRACKING:.1f} s", "ball in flight", _FG))
            st["titolo"] = (testi["volo"][0], testi["volo"][1].format(ritardo=ritardo))
            st["alfa_titolo"] = liscio(u * 4)
            if es.exit_frame is not None:
                st["evento"] = liscio((f - es.exit_frame) / 1.5)
        elif tipo in ("dopo", "fine", "dissolvenza"):
            v = u if tipo == "dopo" else 1.0
            f = es.reception + dopo_frames * v
            st.update(frame=f, tau=SOGLIA, luce_zona=0.5, corsa=True, camera=(cx, cy, w * (1 - SPINTA)),
                      scia_palla=1 - liscio(dt / 0.5) if tipo == "dopo" else 0.0,
                      lampo=float(np.exp(-dt * 4)) if tipo == "dopo" else 0.0,
                      titolo=(testi["volo"][0], testi["volo"][1].format(ritardo=ritardo)),
                      orologio=(f"{volo_frames / FPS_TRACKING:.1f} s", "pass received", _FG))
            if es.exit_frame is not None:
                st["evento"] = 1.0
            if tipo == "dissolvenza":
                st["velo"] = liscio(u)
        return st

    # disegno ---------------------------------------------------------------------------------
    def disegna(self, t):
        st = self.stato(t)
        for g, sc in self.scene.items():
            sc.mostra(g == st["esempio"])
        in_campo = st["esempio"] is not None
        for artista in (self.band, self.band_low, self.legenda, self.fonte, self.titolo, self.sottotitolo,
                        self.orologio, self.didascalia):
            artista.set_visible(in_campo)
        a = st["figura"]
        self.ax_figura.set_visible(a > 0)
        self.immagine_figura.set_alpha(a)
        if not in_campo:
            self.velo.set_alpha(0.0)
            self.fig.canvas.draw()
            return np.asarray(self.fig.canvas.buffer_rgba())
        self.scene[st["esempio"]].aggiorna(st)
        titolo, sotto = st["titolo"]
        self.titolo.set_text(titolo)
        self.sottotitolo.set_text(sotto)
        self.titolo.set_alpha(st["alfa_titolo"])
        self.sottotitolo.set_alpha(st["alfa_titolo"])
        if st["orologio"]:
            testo, didascalia, colore = st["orologio"]
            self.orologio.set_text(testo)
            self.orologio.set_color(colore)
            self.didascalia.set_text(didascalia)
        else:
            self.orologio.set_text("")
            self.didascalia.set_text("")
        self.velo.set_alpha(st["velo"])
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba())


def ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def main(argv=None):
    global DPI
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--anteprima", action="store_true", help="960x540 a 15 fps")
    parser.add_argument("--fotogrammi", type=float, nargs="*", help="salva solo questi istanti (s) in PNG")
    parser.add_argument("--da", type=float, default=0.0, help="primo secondo da rendere")
    parser.add_argument("--a", type=float, default=None, help="ultimo secondo da rendere")
    parser.add_argument("--uscita", type=Path, default=None)
    parser.add_argument("--clip", action="store_true", help="le clip per le slide, in figures/video/clip/")
    args = parser.parse_args(argv)
    fps = 30
    if args.anteprima:
        DPI, fps = 50, 15
    uscita = args.uscita or USCITA / ("esce-o-tiene-anteprima.mp4" if args.anteprima else "esce-o-tiene.mp4")

    t0 = time.time()
    esempi = {g: prepara(g, DURATE[g]["lead"], DURATE[g]["dopo"] * RALLENTI_DOPO) for g in ("step out", "hold")}
    print(f"dati pronti in {time.time() - t0:.0f} s")
    video = Video(esempi)
    print(f"durata {video.durata:.1f} s")

    USCITA.mkdir(parents=True, exist_ok=True)
    if args.fotogrammi:
        cartella = USCITA / "fotogrammi"
        cartella.mkdir(exist_ok=True)
        for t in args.fotogrammi:
            rgba = video.disegna(t)
            out = cartella / f"t{t:05.1f}.png"
            plt.imsave(out, rgba)
            print(out)
        return

    if args.clip:
        cartella = USCITA / "clip"
        cartella.mkdir(exist_ok=True)
        for nome, gruppo, primo, ultimo in CLIP:
            da = next(s.inizio for s in video.segmenti if s.esempio == gruppo and s.tipo == primo)
            a = next(s.fine for s in video.segmenti if s.esempio == gruppo and s.tipo == ultimo)
            rendi(video, da, a, fps, cartella / f"{nome}.mp4", t0)
        shutil.copy(FIGURA_C, cartella / "6-figura.png")
        return

    fine = video.durata if args.a is None else min(args.a, video.durata)
    rendi(video, args.da, fine, fps, uscita, t0)


def rendi(video: Video, da: float, a: float, fps: int, uscita: Path, t0: float) -> None:
    """MP4 dei fotogrammi fra da e a (secondi della linea del tempo); l'ultimo è quello di a."""
    tempi = np.r_[np.arange(da, a - 0.5 / fps, 1 / fps), a - 1e-6]
    w, h = LARGHEZZA * DPI // DPI_BASE, ALTEZZA * DPI // DPI_BASE
    cmd = [ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16",
           "-preset", "medium", "-movflags", "+faststart", str(uscita)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for k, t in enumerate(tempi):
        proc.stdin.write(video.disegna(t).tobytes())
        if k % (fps * 5) == 0:
            print(f"  {t:5.1f} s / {a:.1f}  ({time.time() - t0:.0f} s)", flush=True)
    proc.stdin.close()
    proc.wait()
    print(f"{uscita}  {len(tempi)} fotogrammi, {len(tempi) / fps:.1f} s")


if __name__ == "__main__":
    main()
