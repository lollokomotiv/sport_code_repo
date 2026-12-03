"""Tabella per situazione della pista esce o tiene: gruppo, confondenti, tipi di situazione.

Una riga per situazione con almeno un difensore sotto soglia. Non contiene esiti: quelli
stanno in reports/esiti_situazioni.csv e si uniscono solo al momento del confronto.

Regole (plans/01, decise fra il 30/11 e il 02/12/2026):
- soglia "poteva uscire": τ_p < 90° percentile di τ_p fra le uscite pressure/pressing
  partite entro la ricezione (2,18 s);
- uscita nuova: prima uscita nel volo pressure/pressing, partita oltre 2 frame dal rilascio;
- gruppo: esce = almeno un'uscita nuova sotto soglia e nessun'altra uscita nel volo;
  tiene = nel volo non esce nessuno; mista = uscita nuova sotto soglia più un'altra uscita;
  fuori = il resto (solo uscite già in corso, solo rincorse o contropressioni, solo uscite
  di difensori sopra soglia).

Uso: python scripts/tabella_situazioni.py -> reports/tabella_situazioni.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lib import data  # noqa: E402

SITUAZIONI = ROOT / "reports" / "situazioni_rilascio.csv"
OUT = ROOT / "reports" / "tabella_situazioni.csv"
FASI_RARE = {"chaotic", "direct", "disruption", "set_play", "transition", "quick_break"}
SOGLIA_RICEVITORE = 1.0  # m/s lungo l'asse della porta: sotto -1 arretra, sopra +1 avanza


USCITE_PRINCIPALI = ("pressure", "pressing")
DIST_METRI = 15.8   # variante A della robustezza: soglia in metri al posto di τ_p


def soglia_tau(R):
    """90° percentile di τ_p fra le uscite pressure/pressing partite entro la ricezione."""
    rif = R.esce_volo & R.uscita_tipo.isin(USCITE_PRINCIPALI)
    return R.loc[rif, "tau"].quantile(0.9)


def soglia_relativa(R):
    """Variante G: 90° percentile di τ_p - volo sulle stesse uscite di soglia_tau."""
    rif = R.esce_volo & R.uscita_tipo.isin(USCITE_PRINCIPALI)
    return (R.tau - R.volo)[rif].quantile(0.9)


def costruisci(R, soglia, in_metri=False, tipi=USCITE_PRINCIPALI, gia_conta=False, relativa=False):
    """Tabella per situazione. I parametri diversi dal default sono le varianti della robustezza.

    in_metri: "poteva uscire" = distanza dal punto di ricezione < DIST_METRI (variante A);
    relativa: "poteva uscire" = τ_p - volo < soglia, con soglia da soglia_relativa (variante G);
    gia_conta: un'uscita già in corso dei tipi scelti conta come uscita (variante B);
    tipi: quali sottotipi contano come uscita (variante D: tutti e quattro).
    """
    R = R.copy()
    gia = R.esce_volo & (R.uscita_inizio - R.rilascio <= 2)
    del_tipo = R.esce_volo & R.uscita_tipo.isin(tipi)
    nuova = del_tipo if gia_conta else del_tipo & ~gia
    R["tipo_uscita"] = np.select([nuova, gia, R.esce_volo], ["nuova", "già in corso", "altra"], "nessuna")
    if in_metri:
        R["sotto"] = R.dist_bersaglio < DIST_METRI
    elif relativa:
        R["sotto"] = R.tau - R.volo < soglia
    else:
        R["sotto"] = R.tau < soglia
    R["nuova_sotto"] = (R.tipo_uscita == "nuova") & R.sotto
    R["altra_uscita"] = R.tipo_uscita.isin(["già in corso", "altra"])
    R["nuova_sopra"] = (R.tipo_uscita == "nuova") & ~R.sotto
    R["osservato_sotto"] = R.osservato | ~R.sotto

    g = R.groupby(["match_id", "event_id"])
    T = g.agg(squadra_difesa=("squadra_difesa", "first"), nuova_sotto=("nuova_sotto", "any"),
              altra_uscita=("altra_uscita", "any"), nuova_sopra=("nuova_sopra", "any"),
              qualcuno_sotto=("sotto", "any"), tau_min=("tau", "min"), n_sotto=("sotto", "sum"),
              bx=("bx", "first"), by=("by", "first"), px=("px", "first"), py=("py", "first"),
              rx=("rx", "first"), ry=("ry", "first"), rvx=("rvx", "first"), rvy=("rvy", "first"),
              ricevitore_osservato=("r_osservato", "first"), volo=("volo", "first"),
              difensori_osservati=("osservato", "mean"),
              sotto_tutti_osservati=("osservato_sotto", "all")).reset_index()
    T = T[T.qualcuno_sotto].drop(columns="qualcuno_sotto")
    T["gruppo"] = np.select(
        [T.nuova_sotto & ~T.altra_uscita, T.nuova_sotto & T.altra_uscita, ~T.altra_uscita & ~T.nuova_sopra],
        ["esce", "mista", "tiene"], "fuori")

    cols = ["match_id", "event_id", "team_id", "attacking_side", "channel_start", "third_start",
            "pass_direction_received", "team_in_possession_phase_type", "game_state", "minute_start"]
    P = pd.concat([data.load_dynamic_events(m).query("event_type == 'player_possession'")[cols]
                   for m in T.match_id.unique()])
    T = T.merge(P, on=["match_id", "event_id"], how="left").rename(columns={"team_id": "squadra_attacco"})

    verso = np.where(T.attacking_side == "left_to_right", 1, -1)
    T["profondita"] = verso * T.bx                 # + = verso la porta difesa dalla squadra senza palla
    T["distanza_dal_centro"] = T.by.abs()
    T["lunghezza_passaggio"] = np.hypot(T.bx - T.px, T.by - T.py)
    d_pass = np.hypot(T.px - T.rx, T.py - T.ry)
    T["ric_velocita"] = np.hypot(T.rvx, T.rvy)
    T["ric_verso_la_palla"] = (T.rvx * (T.px - T.rx) + T.rvy * (T.py - T.ry)) / d_pass
    T["ric_verso_la_porta"] = verso * T.rvx
    T["ric_distanza_dal_punto"] = np.hypot(T.bx - T.rx, T.by - T.ry)
    T["fase"] = T.team_in_possession_phase_type.where(~T.team_in_possession_phase_type.isin(FASI_RARE), "altra")
    T["stato_difesa"] = T.game_state.map({"winning": "svantaggio", "losing": "vantaggio", "drawing": "pari"})

    # tipi di situazione (plans/01, punto 4)
    T["tipo_ricevitore"] = np.select(
        [T.ric_verso_la_porta < -SOGLIA_RICEVITORE, T.ric_verso_la_porta > SOGLIA_RICEVITORE],
        ["arretra", "avanza"], "fermo")
    T["tipo_corridoio"] = np.where(T.channel_start.str.startswith("wide"), "fascia", "dentro")
    T["tipo_fase"] = np.where(T.team_in_possession_phase_type == "build_up", "costruzione bassa", "altre fasi")
    return T


def main():
    R = pd.read_csv(SITUAZIONI)
    soglia = soglia_tau(R)
    T = costruisci(R, soglia)
    T.to_csv(OUT, index=False)
    print(f"soglia {soglia:.4f} s | scritto {OUT.relative_to(ROOT)}: {len(T)} situazioni")
    print(T.gruppo.value_counts().to_string())


if __name__ == "__main__":
    main()
