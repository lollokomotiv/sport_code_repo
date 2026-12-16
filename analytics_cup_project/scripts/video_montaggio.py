"""Montaggio del video dalla slide 0b alla slide 8: clip e slide in fila, ognuna con la sua frase.

Ogni pezzo dura il più lungo fra l'animazione fino al fermo e la frase più RESPIRO secondi. La
frase si misura sulla registrazione in figures/video/finale/voce/<nome>.m4a se c'è, altrimenti
si stima dalle parole a WPM parole al minuto. Se la frase è più corta della clip il fermo finale
si taglia, se è più lunga l'ultimo fotogramma resta a schermo. La clip dei risultati si divide
nelle sue cinque battute, una per frase.

Senza registrazioni esce un video muto con i tempi stimati, per regolarsi; con le registrazioni
la voce si mette sotto ogni pezzo, dall'inizio del pezzo.

    .venv/bin/python scripts/video_montaggio.py              # figures/video/finale/montaggio.mp4
    .venv/bin/python scripts/video_montaggio.py --wpm 150
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import video_animazione as va  # noqa: E402  (cartelle e ffmpeg)

CLIP, SLIDE = va.USCITA / "clip", va.USCITA / "slide"
VOCE = va.USCITA / "finale" / "voce"
USCITA = va.USCITA / "finale" / "montaggio.mp4"
WPM, RESPIRO, FPS = 140, 0.6, 30
SFONDO = "0x001400"
# parole come si pronunciano: 1,893 è "one thousand eight hundred ninety-three"
PRON = {"1,893": 6, "3,490": 5, "2.18": 4, "1.8": 3, "AIPW": 4, "A-League": 2}

# nome (file della voce), immagine, da-a nella clip in secondi, fermo (secondi dall'inizio del
# pezzo in cui l'animazione si ferma), testo. Le slide non hanno da-a né fermo.
PEZZI = [
    ("01-regola", SLIDE / "0b-regola.png", None, 0,
     "A common defending rule says: step out centrally and show the attacker wide. In order to test it, "
     "we need both decisions, but SkillCorner only records who presses, not who could have pressed and held."),
    ("02-azione", CLIP / "1-azione.mp4", (0, 5.833), 5.4,
     "So I find them myself. Take this pass: the moment it leaves, I freeze the play."),
    ("03-zona", CLIP / "2-zona.mp4", (0, 10.033), 7.67,
     "From his position and speed, a motion model shows where he can get in time: 1.8 seconds to the receiver. "
     "Nine in ten defenders who stepped out needed under 2.18, so he could step out."),
    ("04-esce", CLIP / "3-esce.mp4", (0, 9.733), 7.73,
     "And he does: SkillCorner records a pressing four tenths of a second after the pass."),
    ("05-secondo", CLIP / "4-secondo-passaggio.mp4", (0, 7.433), 5.63,
     "Another pass, the same chance: 1.8 seconds to the receiver."),
    ("06-tiene", CLIP / "5-tiene.mp4", (0, 9.233), 7.23,
     "This time, he holds. Same chance, two decisions: the comparison the data was missing."),
    ("07-figura", CLIP / "6-figura.png", None, 0,
     "Over twenty A-League matches: 1,893 step outs, 3,490 holds. Step outs aren't random, so an AIPW "
     "estimator compares each one with holds in similar situations."),
    ("08a-domanda", CLIP / "7-risultati.mp4", (0, 5), 2.0, "Does stepping out pay off?"),
    ("08b-territorio", CLIP / "7-risultati.mp4", (5, 15), 6.8,
     "For territory, everywhere: stepping out denies the attack about four metres, centrally and out wide."),
    ("08c-centrale", CLIP / "7-risultati.mp4", (15, 28), 9.1,
     "How the possession ends depends on the area. Centrally, stepping out wins the ball about four "
     "percentage points more often, and stops six and a half points of forward plays."),
    ("08d-fascia", CLIP / "7-risultati.mp4", (28, 38), 6.2,
     "Out wide, neither effect can be told from zero. The gap between the areas holds in every robustness variant."),
    ("08e-risposta", CLIP / "7-risultati.mp4", (38, 51.033), 7.8,
     "So the rule holds, with a nuance: stepping out gains ground everywhere, but wins the ball only centrally. "
     "Twenty matches leave the sizes uncertain, but the difference between the areas is a strong indication."),
    ("09-open-source", SLIDE / "8-open-source.png", None, 0,
     "It's all an open-source Python package: two commands reproduce every number. The arrival-time model "
     "works with any tracking data, and one function lists every defender who could step out, on every pass: "
     "clips ready for a video session."),
]


def parole(testo: str) -> int:
    return sum(PRON.get(re.sub(r"[.,:;?!]+$", "", w), 1) for w in testo.split())


def durata(file: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                          str(file)], capture_output=True, text=True, check=True).stdout
    return float(out)


def registrazione(nome: str) -> Path | None:
    trovati = sorted(VOCE.glob(nome + ".*")) if VOCE.exists() else []
    return trovati[0] if trovati else None


def pezzo(immagine: Path, tratto, dur: float, voce: Path | None, file: Path):
    """Un pezzo a 1920x1080, 30 fps, audio stereo (la voce o silenzio), lungo dur secondi."""
    cmd = [va.ffmpeg(), "-y", "-v", "error"]
    if tratto is None:          # slide: immagine ferma, adattata al 16:9 sul colore di sfondo
        cmd += ["-loop", "1", "-framerate", str(FPS), "-t", f"{dur:.3f}", "-i", str(immagine)]
        video = (f"[0:v]scale=1920:1080:force_original_aspect_ratio=decrease,"
                 f"pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color={SFONDO},fps={FPS},format=yuv420p,setsar=1[v]")
    else:                       # clip: il tratto, tagliato o allungato sull'ultimo fotogramma
        da, a = tratto
        usa = min(dur, a - da)
        cmd += ["-ss", f"{da:.3f}", "-t", f"{usa:.3f}", "-i", str(immagine)]
        video = (f"[0:v]fps={FPS},tpad=stop_mode=clone:stop_duration={max(0.0, dur - usa) + 0.1:.3f},"
                 f"format=yuv420p,setsar=1[v]")
    if voce is not None:
        cmd += ["-i", str(voce)]
        audio = f"[1:a]aresample=48000,aformat=channel_layouts=stereo,apad[au]"
    else:
        cmd += ["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000"]
        audio = "[1:a]anull[au]"
    cmd += ["-filter_complex", f"{video};{audio}", "-map", "[v]", "-map", "[au]", "-t", f"{dur:.3f}",
            "-c:v", "libx264", "-crf", "16", "-preset", "medium", "-pix_fmt", "yuv420p", "-r", str(FPS),
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", str(file)]
    subprocess.run(cmd, check=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--wpm", type=float, default=WPM, help="ritmo stimato dove manca la registrazione")
    args = parser.parse_args(argv)

    righe, t = [], 0.0
    with tempfile.TemporaryDirectory() as tmp:
        lista = Path(tmp) / "lista.txt"
        with lista.open("w") as elenco:
            for i, (nome, immagine, tratto, fermo, testo) in enumerate(PEZZI):
                voce = registrazione(nome)
                parla = durata(voce) if voce else parole(testo) / args.wpm * 60
                dur = max(fermo, parla + RESPIRO)
                file = Path(tmp) / f"{i:02d}.mp4"
                pezzo(immagine, tratto, dur, voce, file)
                elenco.write(f"file '{file}'\n")
                righe.append((t, nome, dur, parla, "registrata" if voce else "stimata"))
                t += dur
        subprocess.run([va.ffmpeg(), "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lista),
                        "-c", "copy", "-movflags", "+faststart", str(USCITA)], check=True)

    for inizio, nome, dur, parla, fonte in righe:
        print(f"{int(inizio // 60)}:{inizio % 60:04.1f}  {nome:<16} {dur:5.1f} s  (voce {parla:4.1f} s, {fonte})")
    print(f"{USCITA}  {durata(USCITA):.1f} s")


if __name__ == "__main__":
    main()
