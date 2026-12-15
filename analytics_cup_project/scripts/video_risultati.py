"""Clip dei risultati per il video: la figura del README (docs/effects.png) che si costruisce, con gli zoom.

La figura è disegnata da effects_figure del pacchetto, con la palette scura delle clip
dell'animazione: stessi numeri e stessa impaginazione del README. Prima di disegnare,
verifica() ridisegna la versione chiara dagli stessi CSV e la confronta pixel per pixel con
docs/effects.png: se non è identica lo script si ferma.

Una clip sola, figures/video/clip/7-risultati.mp4, in cinque battute. Ognuna finisce su qualche
secondo fermo: in montaggio un fermo si accorcia o si allunga senza che il taglio si veda, e la
voce si sistema sopra.

    domanda      la figura senza dati, con la domanda al posto del titolo
    territorio   zoom su "By area": i metri negati partono da zero e arrivano alle stime
    centrale     zoom sul pannello di sinistra: il punto centrale, poi i suoi due numeri, uno per volta
    fascia       il punto in fascia: i suoi intervalli attraversano lo zero
    messaggio    la figura intera e completa; il titolo prende il posto della domanda

Il pannello sul movimento del ricevitore non ha zoom: compare alla fine, come nel README.

I numeri vengono da figures/video/risultati/ (effects.csv e summary.csv del run della
submission, prova pulita del 12/12). Per rigenerarli:

    PYTHONPATH=submission/src .venv/bin/python -m step_out_or_hold run --out figures/video/risultati

Uso:

    .venv/bin/python scripts/video_risultati.py --fotogrammi 1 5 9   # PNG a quei secondi
    .venv/bin/python scripts/video_risultati.py --anteprima          # 960x540, 15 fps
    .venv/bin/python scripts/video_risultati.py                      # la clip, 1920x1080
    .venv/bin/python scripts/video_risultati.py --fermi              # battute e secondi fermi
"""
from __future__ import annotations

import argparse
import io
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import video_animazione as va  # noqa: E402  (backend Agg, path della submission, palette, easing)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import patheffects  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

import step_out_or_hold.figures as F  # noqa: E402
from step_out_or_hold.estimate import Effects  # noqa: E402

RISULTATI = va.USCITA / "risultati"
FIGURA_README = va.ROOT / "submission" / "docs" / "effects.png"
N_PARTITE = 20
# effects_figure misura il testo in pixel per sistemare la parentesi dei metri. Il README è
# stato impaginato su uno schermo retina (backend macosx, densità 2), cioè a 200 dpi: con Agg
# a 100 dpi la scala dei metri arriverebbe a 11.6 invece di 11.1. verifica() lo controlla.
DPI_LAYOUT = 200
DPI_ALTA = 400          # dpi del raster da cui la camera ritaglia: nitido fino a zoom 2.4
BORDO = 1.0             # pollici di fondo attorno alla tela: la camera può centrare i pannelli ai lati

# INK e i verdi della figura, tradotti sul fondo scuro: centrale acceso (_HIGHLIGHT, come il
# difensore evidenziato), fascia spento (_DEFENDER), tutti i passaggi bianco tenue.
PALETTE_SCURA = {"INK": va._FG, "MUTED": va._SOFT, "GREEN": va._HIGHLIGHT, "GREEN_TEXT": va._HIGHLIGHT,
                 "GREEN_DARK": "#DDE5DE", "GREEN_LIGHT": va._DEFENDER, "GREEN_TINT": "#0F5A24"}
OMBRA = 0.22            # luce delle parti fuori fuoco, mentre la camera è sui metri
OMBRA_FORTE = 0.0       # sul pannello di sinistra: ai bordi resterebbero parole tagliate

# battute: durata in secondi, compreso il fermo finale (stampato da main)
DURATE = {"domanda": 5.0, "territorio": 10.0, "centrale": 13.0, "fascia": 10.0, "messaggio": 13.0}
INIZIO = dict(zip(DURATE, np.cumsum([0.0, *DURATE.values()])[:-1]))
DURATA = float(sum(DURATE.values()))
DOMANDA = "Does stepping out pay off?"
CLIP = va.USCITA / "clip" / "7-risultati.mp4"

# camera: (battuta, inizio, durata, da, a), inquadrature calcolate sulla figura
MOSSE = [("territorio", 0.0, 2.6, "intera", "territorio"),
         ("centrale", 0.0, 2.6, "territorio", "sinistra"),
         ("messaggio", 0.3, 3.0, "sinistra", "intera")]
REGIONI = ("testa", "sinistra", "territorio", "movimento", "piede")
# luci: (battuta, inizio, durata, {regione: luce finale}); all'inizio tutto è spento
LUCI = [*(("domanda", 0.25 * k, 1.0, {regione: 1.0}) for k, regione in enumerate(REGIONI)),
        ("territorio", 0.2, 1.8, {"testa": OMBRA, "sinistra": OMBRA, "movimento": OMBRA, "piede": OMBRA}),
        ("centrale", 0.2, 2.0, {"sinistra": 1.0, **dict.fromkeys(("testa", "territorio", "movimento", "piede"),
                                                                  OMBRA_FORTE)}),
        ("messaggio", 0.5, 2.2, dict.fromkeys(REGIONI, 1.0))]


# --- la figura ----------------------------------------------------------------------------

@contextmanager
def palette(colori: dict):
    """La palette di figures.py sostituita per la durata del blocco, anche dentro _STYLE."""
    vecchi = {k: getattr(F, k) for k in colori}
    stile = F._STYLE
    traduci = {vecchi[k]: v for k, v in colori.items()}
    try:
        for k, v in colori.items():
            setattr(F, k, v)
        F._STYLE = {g: (traduci.get(m, m), traduci.get(e, e)) for g, (m, e) in stile.items()}
        yield
    finally:
        for k, v in vecchi.items():
            setattr(F, k, v)
        F._STYLE = stile


def carica_effetti() -> Effects:
    return Effects(effects=pd.read_csv(RISULTATI / "effects.csv"), summary=pd.read_csv(RISULTATI / "summary.csv"))


def effetti_figura(eff: Effects, colori: dict | None = None) -> plt.Figure:
    """effects_figure impaginata come il README (DPI_LAYOUT), con la palette data."""
    va.use_font()
    dpi = plt.rcParams["figure.dpi"]
    plt.rcParams["figure.dpi"] = DPI_LAYOUT
    try:
        with palette(colori or {}):
            return F.effects_figure(eff, n_matches=N_PARTITE)
    finally:
        plt.rcParams["figure.dpi"] = dpi


def verifica(eff: Effects) -> None:
    """La versione chiara, dagli stessi CSV, deve essere identica a docs/effects.png."""
    fig = effetti_figura(eff)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, facecolor=fig.get_facecolor())     # come run()
    plt.close(fig)
    buf.seek(0)
    a, b = plt.imread(buf), plt.imread(FIGURA_README)
    if a.shape != b.shape or (a != b).any():
        raise SystemExit("la figura ridisegnata dai CSV non è docs/effects.png: numeri o impaginazione diversi")


def figura_scura(eff: Effects) -> plt.Figure:
    fig = effetti_figura(eff, PALETTE_SCURA)
    fig.set_facecolor(va._BG)
    for ax in fig.axes:
        ax.set_facecolor("none")
        for c in ax.collections:
            c.set_edgecolor(va._BG)     # nel README il bordo bianco stacca il punto dalla linea
    return fig


def _linea(ax, xs, ys):
    for linea in ax.lines:
        x, y = linea.get_xdata(), linea.get_ydata()
        if len(x) == 2 and np.allclose(x, xs) and np.allclose(y, ys):
            return linea
    raise LookupError(f"nessuna linea {xs} {ys}")


def _punto(ax, x, y):
    for c in ax.collections:
        if np.allclose(c.get_offsets(), [[x, y]]):
            return c
    raise LookupError(f"nessun punto in {x}, {y}")


def _testo(contenitore, testo):
    return next(t for t in contenitore.texts if t.get_text() == testo)


def alfa(artista, a: float, base: float = 1.0) -> None:
    artista.set_visible(a > 0)
    artista.set_alpha(base * a)


def interpola(a, b, k):
    """Camera (cx, cy, larghezza): centro lineare, larghezza in scala logaritmica."""
    return (a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k,
            float(np.exp(np.log(a[2]) + (np.log(b[2]) - np.log(a[2])) * k)))


# --- la scena -----------------------------------------------------------------------------

class Risultati:
    def __init__(self, dpi_alta: int = DPI_ALTA, uscita: tuple[int, int] = (va.LARGHEZZA, va.ALTEZZA)):
        eff = carica_effetti()
        verifica(eff)
        self.uscita = uscita
        fig = self.fig = figura_scura(eff)
        self.s, self.t, self.m = fig.axes        # possesso, "By area", "By the receiver's movement"
        E = eff.effects.set_index(["outcome", "group"])

        def get(outcome, group, sign=1, scale=1):             # come in effects_figure
            r = E.loc[(outcome, group)]
            lo, hi = sorted(sign * scale * np.array([r.ci_low, r.ci_high]))
            return sign * scale * r.estimate, lo, hi

        # pannello di sinistra: punto, croce degli intervalli e nome di ogni gruppo
        self.croci = {}
        for g in ("wide", "all", "central"):
            x, xl, xh = get("loses ball", g, 1, 100)
            y, yl, yh = get("forward", g, -1, 100)
            self.croci[g] = dict(v=(x, xl, xh, y, yl, yh), h=_linea(self.s, [xl, xh], [y, y]),
                                 vert=_linea(self.s, [x, x], [yl, yh]), punto=_punto(self.s, x, y),
                                 nome=_testo(self.s, F._NAMES[g]))
        self.quadrante = self.s.patches[0]
        self.paga = _testo(self.s, "Stepping out\npays off")
        self.ritorce = _testo(self.s, "Stepping out\nbackfires")
        self.nota_s = _testo(self.s, "Central and wide differ beyond noise on both axes")

        # pannelli dei metri: una riga per gruppo
        self.righe = {}
        for ax, gruppi in ((self.t, ("all", "central", "wide")), (self.m, ("retreating", "static", "advancing"))):
            for k, g in enumerate(gruppi):
                y = len(gruppi) - 1 - k
                m, lo, hi = get("metres", g, -1)
                etichetta = next(t for t in ax.texts if t.get_position()[1] == y and t.get_text().endswith(" m"))
                self.righe[g] = dict(v=(m, lo, hi), y=y, ax=ax, linea=_linea(ax, [lo, hi], [y, y]),
                                     punto=_punto(ax, m, y), etichetta=etichetta)
        self.parentesi = next(linea for linea in self.m.lines if len(linea.get_xdata()) == 4)
        self.nota_parentesi = next(t for t in self.m.texts if "retreating" in t.get_text())
        testi = {t.get_text(): t for t in fig.texts}
        self.territorio = testi["Territory"]
        self.nota_t = testi["Every estimate above zero, every interval too"]
        self.titolo = max(fig.texts, key=lambda t: t.get_fontsize())
        self.sottotitolo = next(t for k, t in testi.items() if k.startswith("Effect of a defender"))
        self.piede = next(t for k, t in testi.items() if k.startswith("Dot: estimate"))

        # la domanda al posto del titolo, finché il titolo non arriva come risposta
        self.y_titolo = self.titolo.get_position()[1]
        self.domanda = fig.text(*self.titolo.get_position(), DOMANDA, color=va._FG, va="top",
                                fontproperties=self.titolo.get_fontproperties().copy())

        # il punto centrale: bagliore, impulso all'arrivo, i suoi due numeri sulle linee dello zero
        halo = [patheffects.withStroke(linewidth=4, foreground=va._BG)]
        self.bagliore = [(self.s.plot([], [], color=va._HIGHLIGHT, lw=lw, solid_capstyle="round", zorder=1.9)[0], a)
                         for lw, a in ((14, 0.09), (8, 0.16)) for _ in range(2)]
        self.alone = self.s.scatter([], [], s=760, color=va._HIGHLIGHT, linewidths=0, zorder=2.9)
        self.impulso = self.s.scatter([], [], s=190, facecolors="none", edgecolors=va._HIGHLIGHT,
                                      linewidths=2.5, zorder=3.5)
        self.guide = [self.s.plot([], [], color=va._HIGHLIGHT, lw=1.6, ls=(0, (3, 3)), zorder=1.8)[0]
                      for _ in range(2)]
        x, _, _, y, _, _ = self.croci["central"]["v"]
        stile = dict(color=va._HIGHLIGHT, fontsize=13, weight="bold", textcoords="offset points",
                     path_effects=halo, zorder=4)
        self.cartellini = [self.s.annotate(F._signed(x), (x, 0), xytext=(0, -8), ha="center", va="top", **stile),
                           self.s.annotate(F._signed(y), (0, y), xytext=(-8, 0), ha="right", va="center", **stile)]
        # in fascia: dove gli intervalli attraversano lo zero
        x, xl, xh, y, yl, yh = self.croci["wide"]["v"]
        assert xl < 0 < xh and yl < 0 < yh, "in fascia gli intervalli non contengono lo zero: rivedere la clip"
        self.zeri = [(0.0, y), (x, 0.0)]
        self.anelli = self.s.scatter([], [], s=150, facecolors="none", edgecolors=va._FG, linewidths=2, zorder=3.5)

        # misure sul disegno ad alta risoluzione
        fig.set_dpi(dpi_alta)
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        self.W, self.H = fig.canvas.get_width_height()
        # distanza fra punto ed etichetta dei metri mentre l'intervallo è chiuso: raggio del punto
        # (in metri) più lo stesso 0.3 del README
        punto_pt = np.sqrt(150) / 2 + 1
        ax_pt = self.t.get_window_extent(r).width * 72 / dpi_alta
        self.distanza = 0.3 + punto_pt * (np.diff(self.t.get_xlim())[0]) / ax_pt

        bb = {"sottotitolo": self.sottotitolo.get_window_extent(r), "piede": self.piede.get_window_extent(r),
              "territorio": self.territorio.get_window_extent(r), "nota_t": self.nota_t.get_window_extent(r),
              "s": self.s.get_tightbbox(r), "t": self.t.get_tightbbox(r), "m": self.m.get_tightbbox(r)}
        self._regioni(bb)
        self._camere(bb)

        self.tela = Image.new("RGBA", (self.Wt + 2 * self.B, self.H + 2 * self.B), va._BG)
        self._precedente = None

    def _regioni(self, bb):
        """Cinque zone della figura, senza sovrapposizioni, ognuna con il suo velo per la luce."""
        W, H = self.W, self.H
        y_testa = (bb["sottotitolo"].y0 + max(bb["s"].y1, bb["territorio"].y1)) / 2 / H
        y_piede = (bb["piede"].y1 + min(bb["s"].y0, bb["m"].y0)) / 2 / H
        x_mezzo = (bb["s"].x1 + min(bb["t"].x0, bb["m"].x0, bb["territorio"].x0)) / 2 / W
        y_terr = (bb["t"].y0 + bb["m"].y1) / 2 / H
        assert 0 < y_piede < y_terr < y_testa < 1 and 0 < x_mezzo < 1, "zone della figura incoerenti"
        zone = {"testa": (0, y_testa, 1, 1), "piede": (0, 0, 1, y_piede),
                "sinistra": (0, y_piede, x_mezzo, y_testa), "territorio": (x_mezzo, y_terr, 1, y_testa),
                "movimento": (x_mezzo, y_piede, 1, y_terr)}
        self.ombre = {}
        for nome, (x0, y0, x1, y1) in zone.items():
            self.ombre[nome] = Rectangle((x0, y0), x1 - x0, y1 - y0, transform=self.fig.transFigure,
                                         color=va._BG, lw=0, zorder=50)
            self.fig.add_artist(self.ombre[nome])

    def _camere(self, bb):
        """Le tre inquadrature, in pixel della tela (16:9 attorno alla figura, y verso il basso)."""
        self.B = int(round(BORDO * self.fig.dpi))
        self.Wt = int(round(self.H * 16 / 9))
        self.x_fig = self.B + (self.Wt - self.W) // 2

        def in_tela(b):
            return b.x0 + self.x_fig, self.B + self.H - b.y1, b.x1 + self.x_fig, self.B + self.H - b.y0

        def attorno(x0, y0, x1, y1, margine):
            w = max(x1 - x0, (y1 - y0) * 16 / 9) * (1 + 2 * margine)
            return ((x0 + x1) / 2, (y0 + y1) / 2, w)

        terr = [in_tela(bb[k]) for k in ("territorio", "nota_t", "t")]
        territorio = attorno(min(b[0] for b in terr), min(b[1] for b in terr), max(b[2] for b in terr),
                             max(b[3] for b in terr), 0.07)
        # pannello di sinistra: in altezza fra il sottotitolo e il piede, centrato in orizzontale
        s = in_tela(bb["s"])
        alto = in_tela(bb["sottotitolo"])[3] + 0.02 * self.H
        basso = in_tela(bb["piede"])[1] - 0.01 * self.H
        sinistra = ((s[0] + s[2]) / 2, (alto + basso) / 2, (basso - alto) * 16 / 9 * 1.08)
        self.camere = {"intera": (self.B + self.Wt / 2, self.B + self.H / 2, float(self.Wt)),
                       "territorio": territorio, "sinistra": sinistra}

    # stato al tempo t ----------------------------------------------------------------------
    def stato(self, t: float) -> dict:
        def ev(battuta, da, durata, curva=va.liscio):
            return float(curva((t - INIZIO[battuta] - da) / durata))

        S = {"domanda": ev("domanda", 0.9, 1.0), "via domanda": ev("messaggio", 6.0, 0.6),
             "risposta": ev("messaggio", 6.8, 1.0)}
        camera = self.camere["intera"]
        for battuta, da, durata, a, b in MOSSE:
            if t >= INIZIO[battuta] + da:
                camera = interpola(self.camere[a], self.camere[b], ev(battuta, da, durata, va.morbido))
        S["camera"] = tuple(round(v, 2) for v in camera)
        for regione in REGIONI:
            luce = 0.0
            for battuta, da, durata, bersagli in LUCI:
                if regione in bersagli:
                    luce += (bersagli[regione] - luce) * ev(battuta, da, durata)
            S["luce " + regione] = luce

        # territorio: i metri negati, per area, uno dopo l'altro
        for k, g in enumerate(("all", "central", "wide")):
            S["punto " + g] = ev("territorio", 2.2 + 0.7 * k, 1.4, va.morbido)
            S["intervallo " + g] = ev("territorio", 3.2 + 0.7 * k, 0.8)
        S["nota_t"] = ev("territorio", 6.0, 0.8)
        # centrale: il quadrante, il punto, poi i suoi due numeri nell'ordine della voce
        S["quadrante"] = ev("centrale", 2.2, 1.0)
        S["croce central"] = (ev("centrale", 3.0, 1.5, va.morbido), ev("centrale", 4.2, 0.8),
                              ev("centrale", 4.8, 0.6))
        S["bagliore"] = ev("centrale", 4.4, 0.9)
        S["impulso"] = float(np.clip((t - INIZIO["centrale"] - 4.5) / 1.2, 0, 1))
        S["guida x"] = ev("centrale", 6.2, 0.7)           # palloni vinti: giù fino allo zero
        S["cartellino x"] = ev("centrale", 6.8, 0.5)
        S["guida y"] = ev("centrale", 8.0, 0.7)           # giocate in avanti: a sinistra fino allo zero
        S["cartellino y"] = ev("centrale", 8.6, 0.5)
        # fascia: il punto e gli zeri che i suoi intervalli attraversano
        S["croce wide"] = (ev("fascia", 0.6, 1.5, va.morbido), ev("fascia", 1.8, 0.8), ev("fascia", 2.4, 0.6))
        S["anelli"] = ev("fascia", 3.4, 0.8)
        S["nota_s"] = ev("fascia", 5.4, 0.8)
        # messaggio: tutto il resto, mentre la camera torna sulla figura intera
        S["via"] = ev("messaggio", 0.0, 0.8)
        S["croce all"] = (ev("messaggio", 1.4, 1.4, va.morbido), ev("messaggio", 2.5, 0.7),
                          ev("messaggio", 3.0, 0.6))
        for k, g in enumerate(("retreating", "static", "advancing")):
            S["punto " + g] = ev("messaggio", 1.8 + 0.5 * k, 1.3, va.morbido)
            S["intervallo " + g] = ev("messaggio", 2.8 + 0.5 * k, 0.7)
        S["parentesi"] = ev("messaggio", 4.8, 0.8)
        return S

    # disegno -------------------------------------------------------------------------------
    def _riga(self, g, p, q):
        """Riga dei metri: il punto parte da zero, poi l'intervallo si apre attorno alla stima."""
        R = self.righe[g]
        m, lo, hi = R["v"]
        x, y = m * p, R["y"]
        a = min(1.0, p / 0.15)
        R["punto"].set_offsets([[x, y]])
        alfa(R["punto"], a)
        R["linea"].set_data([x - (m - lo) * q, x + (hi - m) * q], [y, y])
        alfa(R["linea"], 1.0 if q > 0 else 0.0)
        R["etichetta"].set_text(f"{F._signed(x)} m")
        R["etichetta"].set_x(hi + 0.3 if q >= 1 else max(x + self.distanza, x + (hi - m) * q + 0.3))
        alfa(R["etichetta"], a)

    def _croce(self, g, p, q, n):
        """Punto del pannello di sinistra: parte dall'origine, poi si apre la croce degli intervalli."""
        C = self.croci[g]
        x, xl, xh, y, yl, yh = C["v"]
        px, py = x * p, y * p
        C["punto"].set_offsets([[px, py]])
        alfa(C["punto"], min(1.0, p / 0.15))
        C["h"].set_data([px - (x - xl) * q, px + (xh - x) * q], [py, py])
        C["vert"].set_data([px, px], [py - (y - yl) * q, py + (yh - y) * q])
        for linea in (C["h"], C["vert"]):
            alfa(linea, 1.0 if q > 0 else 0.0)
        alfa(C["nome"], n)
        return C

    def applica(self, S: dict) -> None:
        for nome, ombra in self.ombre.items():
            alfa(ombra, 1 - S["luce " + nome])
        # testata: la domanda sale ed entra; alla fine esce salendo e poi entra il titolo
        d, v, r = S["domanda"], S["via domanda"], S["risposta"]
        self.domanda.set_y(self.y_titolo - 0.012 * (1 - d) + 0.012 * v)
        alfa(self.domanda, d * (1 - v))
        self.titolo.set_y(self.y_titolo - 0.010 * (1 - r))
        alfa(self.titolo, r)

        for g in ("all", "central", "wide", "retreating", "static", "advancing"):
            self._riga(g, S["punto " + g], S["intervallo " + g])
        alfa(self.nota_t, S["nota_t"])
        alfa(self.parentesi, S["parentesi"])
        alfa(self.nota_parentesi, S["parentesi"])

        alfa(self.quadrante, S["quadrante"], 0.45)
        alfa(self.paga, S["quadrante"])
        alfa(self.ritorce, S["quadrante"], 0.8)
        for g in ("wide", "all", "central"):
            self._croce(g, *S["croce " + g])
        alfa(self.nota_s, S["nota_s"])

        # il punto centrale
        C = self.croci["central"]
        for (linea, a), sorgente in zip(self.bagliore, (C["h"], C["vert"], C["h"], C["vert"])):
            linea.set_data(sorgente.get_xdata(), sorgente.get_ydata())
            alfa(linea, S["bagliore"], a)
        self.alone.set_offsets(C["punto"].get_offsets())
        alfa(self.alone, S["bagliore"], 0.22)
        u = S["impulso"]
        self.impulso.set_offsets(C["punto"].get_offsets())
        self.impulso.set_sizes([190 * (1 + 7 * u)])
        alfa(self.impulso, 0.8 * (1 - u) ** 1.6 if 0 < u < 1 else 0.0)
        x, _, _, y, _, _ = C["v"]
        gx, gy, via = S["guida x"], S["guida y"], S["via"]
        self.guide[0].set_data([x, x], [y, y * (1 - gx)])        # giù fino all'asse dei palloni vinti
        self.guide[1].set_data([x, x * (1 - gy)], [y, y])        # a sinistra fino all'asse delle giocate
        for guida, g in zip(self.guide, (gx, gy)):
            alfa(guida, (1.0 if g > 0 else 0.0) * (1 - via), 0.8)
        for c, k in zip(self.cartellini, ("cartellino x", "cartellino y")):
            alfa(c, S[k] * (1 - via))
        # in fascia
        a = S["anelli"]
        self.anelli.set_offsets(self.zeri)
        self.anelli.set_sizes([150 * (1 + 1.5 * (1 - a))] * 2)
        alfa(self.anelli, a * (1 - via), 0.9)

    def disegna(self, t: float) -> np.ndarray:
        S = self.stato(t)
        firma = tuple((k, tuple(np.round(v, 5)) if isinstance(v, tuple) else round(v, 5)) for k, v in S.items())
        if self._precedente and self._precedente[0] == firma:
            return self._precedente[1]
        self.applica(S)
        self.fig.canvas.draw()
        img = Image.frombuffer("RGBA", (self.W, self.H), self.fig.canvas.buffer_rgba(), "raw", "RGBA", 0, 1)
        self.tela.paste(img, (self.x_fig, self.B))
        cx, cy, w = S["camera"]
        h = w * 9 / 16
        cx = min(max(cx, w / 2), self.tela.width - w / 2)
        cy = min(max(cy, h / 2), self.tela.height - h / 2)
        out = self.tela.resize(self.uscita, Image.LANCZOS, box=(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
        frame = np.asarray(out.convert("RGBA"))
        self._precedente = (firma, frame)
        return frame


# --- uscita -------------------------------------------------------------------------------

def rendi(video: Risultati, da: float, a: float, fps: int, uscita: Path, t0: float) -> None:
    """MP4 dei fotogrammi fra da e a; l'ultimo è quello di a (fermo, per la slide)."""
    tempi = np.r_[np.arange(da, a - 0.5 / fps, 1 / fps), a - 1e-6]
    w, h = video.uscita
    cmd = [va.ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16",
           "-preset", "medium", "-movflags", "+faststart", str(uscita)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for k, t in enumerate(tempi):
        proc.stdin.write(video.disegna(t).tobytes())
        if k % (fps * 2) == 0:
            print(f"  {t:5.1f} s / {a:.1f}  ({time.time() - t0:.0f} s)", flush=True)
    proc.stdin.close()
    proc.wait()
    print(f"{uscita}  {len(tempi)} fotogrammi, {len(tempi) / fps:.1f} s")


def fermi(video: Risultati, fps: int = 30) -> list[tuple[str, float, float, float]]:
    """Per ogni battuta: inizio, da quando è ferma, fine (secondi della clip)."""
    righe = []
    for nome, durata in DURATE.items():
        a, b = INIZIO[nome], INIZIO[nome] + durata
        tempi = np.arange(a, b - 1e-9, 1 / fps)
        firme = [repr(video.stato(t)) for t in tempi]
        k = len(firme) - 1
        while k > 0 and firme[k - 1] == firme[-1]:      # indietro finché lo stato non cambia
            k -= 1
        righe.append((nome, a, float(tempi[k]), b))
    return righe


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--anteprima", action="store_true", help="960x540 a 15 fps")
    parser.add_argument("--fotogrammi", type=float, nargs="*", help="salva solo questi istanti (s) in PNG")
    parser.add_argument("--fermi", action="store_true", help="stampa solo le battute e i loro fermi")
    args = parser.parse_args(argv)
    t0 = time.time()
    if args.anteprima:
        video, fps = Risultati(dpi_alta=200, uscita=(960, 540)), 15
    else:
        video, fps = Risultati(), 30
    print(f"figura verificata e pronta in {time.time() - t0:.0f} s; durata {DURATA:.1f} s")
    if args.fermi:
        for nome, a, ferma, b in fermi(video):
            print(f"  {nome:<11} {a:5.1f}  ferma da {ferma:5.1f}  fino a {b:5.1f}  ({b - ferma:.1f} s fermi)")
        return

    if args.fotogrammi:
        cartella = va.USCITA / "fotogrammi-risultati"
        cartella.mkdir(parents=True, exist_ok=True)
        for t in args.fotogrammi:
            out = cartella / f"t{t:05.2f}.png"
            Image.fromarray(video.disegna(t)).save(out)
            print(out)
        return
    uscita = va.USCITA / "risultati-anteprima.mp4" if args.anteprima else CLIP
    uscita.parent.mkdir(parents=True, exist_ok=True)
    rendi(video, 0.0, DURATA, fps, uscita, t0)


if __name__ == "__main__":
    main()
