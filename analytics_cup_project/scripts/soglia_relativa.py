"""Variante G della robustezza, a posteriori (plans/01, 03/12/2026, dopo il congelamento).

"Poteva uscire" = τ_p - volo < 90° percentile di τ_p - volo fra le uscite pressure/pressing
partite entro la ricezione: lo stesso margine dopo l'arrivo del pallone per voli corti e
lunghi, al posto della soglia fissa di 2,18 s. Tutto il resto come in scripts/robustezza.py.
In un file a parte per non toccare i numeri congelati di reports/robustezza.csv.

Uso: python scripts/soglia_relativa.py -> reports/robustezza_soglia_relativa.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import robustezza as rb  # noqa: E402
import tabella_situazioni as ts  # noqa: E402

OUT = ROOT / "reports" / "robustezza_soglia_relativa.csv"


def popolazioni(T0, TG):
    """Quante situazioni del confronto (esce, tiene) restano, entrano, escono, e con che volo."""
    chiave = ["match_id", "event_id"]
    a = T0[T0.gruppo.isin(["esce", "tiene"])][chiave + ["gruppo", "volo"]]
    b = TG[TG.gruppo.isin(["esce", "tiene"])][chiave + ["gruppo", "volo"]]
    M = a.merge(b, on=chiave, how="outer", suffixes=("_fissa", "_rel"), indicator=True)
    q = [0.1, 0.5, 0.9]
    entrambe = M[M._merge == "both"]
    print(f"confronto: fissa {len(a)}, relativa {len(b)} | in entrambe {len(entrambe)}, "
          f"solo fissa {(M._merge == 'left_only').sum()}, solo relativa {(M._merge == 'right_only').sum()}, "
          f"cambiano gruppo {(entrambe.gruppo_fissa != entrambe.gruppo_rel).sum()}")
    print("volo (s) 10/50/90°: solo fissa", M.loc[M._merge == "left_only", "volo_fissa"].quantile(q).round(2).tolist(),
          "| solo relativa", M.loc[M._merge == "right_only", "volo_rel"].quantile(q).round(2).tolist(),
          "| in entrambe", entrambe.volo_fissa.quantile(q).round(2).tolist())


def main():
    R = pd.read_csv(ts.SITUAZIONI)
    s_fissa, s_rel = ts.soglia_tau(R), ts.soglia_relativa(R)
    print(f"soglia fissa {s_fissa:.3f} s | soglia relativa (τ_p - volo) {s_rel:.3f} s")
    T0 = ts.costruisci(R, s_fissa)
    TG = ts.costruisci(R, s_rel, relativa=True)
    popolazioni(T0, TG)
    rng = np.random.default_rng(20261208)
    pd.DataFrame(rb.variante("G soglia relativa al pallone", TG, rng)).to_csv(OUT, index=False)
    print(f"scritto {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
