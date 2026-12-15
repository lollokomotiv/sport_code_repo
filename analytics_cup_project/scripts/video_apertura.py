"""Apertura del video: la faccia nel cerchio della slide 0-apertura, poi dissolvenza sul titolo.

La registrazione (QuickTime, figures/video/finale/intro_final.mov) si taglia da INIZIO, quando
si comincia a parlare, si ritaglia quadrata attorno al viso, si scala sul diametro del cerchio
della zona e si maschera tonda. A FADE, appena finito il parlato, la scena sfuma in
0a-titolo.png, che resta a schermo TITOLO secondi in silenzio: in Keynote apertura e titolo
sono una clip sola. INIZIO e FADE sono secondi della registrazione.

    .venv/bin/python scripts/video_apertura.py                       # figures/video/clip/0-apertura.mp4
    .venv/bin/python scripts/video_apertura.py --registrazione altra.mov --ritaglio 640 330 20
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import video_animazione as va  # noqa: E402  (cartelle e ffmpeg)

from PIL import Image, ImageDraw  # noqa: E402

SLIDE = va.USCITA / "slide"
REGISTRAZIONE = va.USCITA / "finale" / "intro_final.mov"
USCITA = va.USCITA / "clip" / "0-apertura.mp4"
# cerchio della zona in 0-apertura.png, misurato sui pixel dell'anello: centro e diametro della
# faccia, poco dentro l'anello (diametro esterno ~567 px) perché resti visibile attorno
CENTRO, DIAMETRO = (960, 579), 530
DISSOLVENZA, TITOLO = 0.7, 3.0          # secondi
INIZIO, FADE = 1.0, 19.0                # secondi della registrazione: primo parlato, fine parlato


def maschera(file: Path, d: int) -> Path:
    """Cerchio bianco antialiasato su nero, d x d pixel (disegnato 4 volte più grande)."""
    k = 4
    im = Image.new("L", (d * k, d * k), 0)
    ImageDraw.Draw(im).ellipse((0, 0, d * k - 1, d * k - 1), fill=255)
    im.resize((d, d), Image.LANCZOS).save(file)
    return file


def durata(file: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                          str(file)], capture_output=True, text=True, check=True).stdout
    return float(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--registrazione", type=Path, default=REGISTRAZIONE)
    parser.add_argument("--ritaglio", type=int, nargs=3, default=(660, 310, 20), metavar=("LATO", "X", "Y"),
                        help="quadrato attorno al viso, in pixel della registrazione")
    parser.add_argument("--inizio", type=float, default=INIZIO, help="secondo della registrazione da cui partire")
    parser.add_argument("--fade", type=float, default=FADE, help="secondo della registrazione in cui parte la dissolvenza")
    args = parser.parse_args(argv)
    lato, x, y = args.ritaglio
    d = args.fade + DISSOLVENZA - args.inizio      # tratto con la faccia, dissolvenza compresa
    assert 0 < d and args.fade + DISSOLVENZA <= durata(args.registrazione), "inizio/fade fuori dalla registrazione"
    m = maschera(va.USCITA / "finale" / "maschera.png", DIAMETRO)
    px, py = CENTRO[0] - DIAMETRO // 2, CENTRO[1] - DIAMETRO // 2
    totale = d + TITOLO
    filtro = (
        f"[1:v]fps=30,crop={lato}:{lato}:{x}:{y},scale={DIAMETRO}:{DIAMETRO},format=rgba[f];"
        f"[3:v]format=gray[m];[f][m]alphamerge[fm];"
        f"[0:v][fm]overlay={px}:{py}:shortest=1,format=yuv420p,setsar=1[a];"
        f"[2:v]format=yuv420p,setsar=1[t];"
        f"[a][t]xfade=transition=fade:duration={DISSOLVENZA}:offset={d - DISSOLVENZA:.3f},format=yuv420p[v];"
        f"[1:a]aformat=channel_layouts=stereo,afade=t=out:st={d - DISSOLVENZA:.3f}:d={DISSOLVENZA},"
        f"apad=whole_dur={totale:.3f}[au]"
    )
    cmd = [va.ffmpeg(), "-y", "-v", "error",
           "-loop", "1", "-framerate", "30", "-t", f"{d:.3f}", "-i", str(SLIDE / "0-apertura.png"),
           "-ss", f"{args.inizio:.3f}", "-t", f"{d:.3f}", "-i", str(args.registrazione),
           "-loop", "1", "-framerate", "30", "-t", f"{TITOLO + DISSOLVENZA:.3f}", "-i", str(SLIDE / "0a-titolo.png"),
           "-i", str(m),
           "-filter_complex", filtro, "-map", "[v]", "-map", "[au]",
           "-c:v", "libx264", "-crf", "16", "-preset", "medium", "-pix_fmt", "yuv420p", "-r", "30",
           "-c:a", "aac", "-b:a", "192k", "-t", f"{totale:.3f}", "-movflags", "+faststart", str(USCITA)]
    subprocess.run(cmd, check=True)
    print(f"{USCITA}  {durata(USCITA):.1f} s (registrazione {args.inizio:.1f}-{args.fade:.1f} s, "
          f"dissolvenza {DISSOLVENZA} s, titolo {TITOLO:.0f} s)")


if __name__ == "__main__":
    main()
