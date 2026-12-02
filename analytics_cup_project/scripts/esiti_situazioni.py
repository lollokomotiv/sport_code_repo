"""Esiti della pista esce o tiene: una riga per situazione (il possesso del ricevitore).

Due esiti, fissati il 01/12/2026 prima di confrontare i gruppi (plans/01, punto 2):
- esito: come finisce il possesso del ricevitore, in tre categorie più "fallo subito";
- avanzamento: metri guadagnati dall'attacco verso la porta avversaria fra la ricezione
  e il primo di tre momenti: 5 s dopo, il gioco fermo, la perdita della palla. La perdita
  è la fine del primo possesso dell'attacco che finisce perdendo palla (possesso perso,
  passaggio sbagliato o in fuorigioco, rinvio), oppure la fine del suo ultimo possesso
  prima che l'avversario prenda palla, se viene prima. Così un passaggio intercettato non
  conta i metri del suo volo, e nemmeno quelli del pallone vagante dopo
  (deciso il 01/12/2026, explorations/08 §3).

Le situazioni sono quelle di reports/situazioni_rilascio.csv (tutte, non solo il
confronto principale). Uso: python scripts/esiti_situazioni.py -> reports/esiti_situazioni.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lib import data  # noqa: E402

SITUAZIONI = ROOT / "reports" / "situazioni_rilascio.csv"
OUT = ROOT / "reports" / "esiti_situazioni.csv"
FINESTRA = 50  # frame: 5 s a 10 fps


def esito(r):
    if r.end_type in ("possession_loss", "clearance") or (
            r.end_type == "pass" and r.pass_outcome in ("unsuccessful", "offside")):
        return "perde palla"
    if r.end_type == "shot" or (r.end_type == "pass" and r.pass_direction == "forward"):
        return "gioca in avanti"
    if r.end_type == "pass" and r.pass_outcome == "successful":
        return "gioca indietro o di lato"
    if r.end_type == "foul_suffered":
        return "fallo subito"
    return "escluso"


def partita(match_id, ricezioni):
    de = data.load_dynamic_events(match_id)
    pp = de[de.event_type == "player_possession"].set_index("event_id")
    tutti = pp.sort_values("frame_start")[["team_id", "frame_start", "frame_end", "end_type", "pass_outcome"]]
    tutti["perde"] = tutti.end_type.isin(["possession_loss", "clearance"]) | (
        (tutti.end_type == "pass") & tutti.pass_outcome.isin(["unsuccessful", "offside"]))
    stop = np.sort(de.loc[de.game_interruption_after.notna(), "frame_end"].to_numpy())
    palla = {}
    for f in data.iter_tracking(match_id):
        b = f.get("ball_data") or {}
        palla[f["frame"]] = (b.get("x"), b.get("is_detected"))

    righe = []
    for r in ricezioni.itertuples():
        q = pp.loc[r.event_id]
        limite = r.ricezione + FINESTRA
        k = np.searchsorted(stop, r.ricezione)
        f_stop = int(stop[k]) if k < len(stop) and stop[k] <= limite else None
        # perdita: primo possesso avversario dopo la ricezione, se parte entro la finestra
        dopo = tutti[tutti.frame_start > r.ricezione]
        avv = dopo[dopo.team_id != q.team_id]
        perdite = []
        # 1) il primo possesso dell'attacco (dal ricevitore in poi) che finisce perdendo palla
        catena = tutti[(tutti.frame_start >= r.ricezione) & (tutti.team_id == q.team_id)]
        if len(avv):
            catena = catena[catena.frame_start < avv.frame_start.iloc[0]]
        persi = catena[catena.perde]
        if len(persi) and persi.frame_end.iloc[0] <= limite:
            perdite.append(int(persi.frame_end.iloc[0]))
        # 2) l'avversario prende palla: fine dell'ultimo possesso dell'attacco prima di lui
        if len(avv) and avv.frame_start.iloc[0] <= limite:
            propri = dopo[(dopo.team_id == q.team_id) & (dopo.frame_end < avv.frame_start.iloc[0])]
            perdite.append(int(max([q.frame_end] + propri.frame_end.tolist())))
        f_perdita = min(perdite) if perdite else None
        candidati = {"5 s": limite, "gioco fermo": f_stop, "perdita": f_perdita}
        motivo, fine = min(((m, f) for m, f in candidati.items() if f is not None), key=lambda c: c[1])
        interrotto = f_stop is not None
        x0, _ = palla.get(r.ricezione, (None, None))
        x1, oss1 = palla.get(fine, (None, None))
        verso = 1 if q.attacking_side == "left_to_right" else -1  # verso della squadra del ricevitore
        righe.append(dict(
            match_id=match_id, event_id=r.event_id, end_type=q.end_type, pass_outcome=q.pass_outcome,
            pass_direction=q.pass_direction, esito=esito(q),
            avanzamento=verso * (x1 - x0) if x0 is not None and x1 is not None else np.nan,
            gioco_fermo_entro_5s=interrotto, perdita_entro_5s=f_perdita is not None,
            fine_misura=motivo, secondi_misurati=(fine - r.ricezione) / 10,
            palla_osservata_fine=bool(oss1), lead_to_shot=q.lead_to_shot,
            possession_epv_delta_for=q.possession_epv_delta_for))
    return righe


def main():
    sit = pd.read_csv(SITUAZIONI, usecols=["match_id", "event_id", "ricezione"]).drop_duplicates(["match_id", "event_id"])
    righe = []
    for i, (m, g) in enumerate(sit.groupby("match_id"), 1):
        righe += partita(m, g)
        print(f"{i:2d}/{sit.match_id.nunique()} partita {m}", flush=True)
    E = pd.DataFrame(righe)
    E.to_csv(OUT, index=False)
    print(f"scritto {OUT.relative_to(ROOT)}: {len(E)} situazioni")


if __name__ == "__main__":
    main()
