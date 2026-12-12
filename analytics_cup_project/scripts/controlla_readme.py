"""Controllo del README della consegna contro i risultati del pacchetto (plans/02, 12/12/2026).

Due tipi di controllo:
- numeri: ogni numero del README che viene dal pacchetto deve comparire scritto esattamente
  come lo darebbero effects.csv, robustness.csv e il log di `run`;
- frasi: le affermazioni qualitative ("non distinguibile da zero", "regge togliendo una
  partita", "in ogni variante") devono essere vere sugli intervalli.

I numeri che vengono dal workbench (intercetti, potenza, tempi del primo run) non si
possono ricavare dal pacchetto: lo script li elenca da controllare a mano.

Uso, da submission/:
    python -m step_out_or_hold run 2> results/run.log
    python -m step_out_or_hold robustness
    python ../scripts/controlla_readme.py [README.md] [results/]
"""
import re
import sys
from pathlib import Path

import pandas as pd

MINUS = "−"
PERCENT = {"loses ball": 100, "forward": 100, "metres": 1}


def fmt(v, signed=False):
    s = f"{abs(v):.1f}"
    if not signed:
        return s
    return ("+" if v >= 0 else MINUS) + s


def main(readme: Path, results: Path) -> int:
    text = readme.read_text()
    E = pd.read_csv(results / "effects.csv").set_index(["outcome", "group"])
    R = pd.read_csv(results / "robustness.csv")
    log = (results / "run.log").read_text()

    def get(outcome, group, sign=1):
        r = E.loc[(outcome, group)]
        k = PERCENT[outcome] * sign
        lo, hi = sorted([r.ci_low * k, r.ci_high * k])
        return r.estimate * k, lo, hi

    checks = []

    def number(label, expected):
        checks.append((label, expected in text, f'"{expected}"'))

    def claim(label, ok, detail):
        checks.append((label, bool(ok), detail))

    # numeri dal log di run
    m = re.search(r"threshold ([\d.]+) s; step out (\d+), hold (\d+)", log)
    n_matches = len(re.findall(r"^match \d+/", log, flags=re.M))
    boot = re.search(r"estimating: (\d+) bootstrap", log)
    number("soglia", f"{float(m.group(1)):.2f} s")
    number("passaggi esce", f"({int(m.group(2)):,} passes)")
    number("passaggi tiene", f"({int(m.group(3)):,})")
    number("partite", f"over {n_matches} A-League matches")
    number("repliche bootstrap", f"{int(boot.group(1)):,} bootstrap")

    # numeri da effects.csv, scritti come nel README
    v, lo, hi = get("metres", "all", -1)
    number("metri tolti, totale", f"{fmt(v)} m [{fmt(lo)}, {fmt(hi)}]")
    v, lo, hi = get("metres", "retreating - advancing")
    number("metri, avanza contro arretra", f"{fmt(v)} m [{fmt(lo)}, {fmt(hi)}]")
    v, lo, hi = get("loses ball", "central")
    number("palle vinte, dentro", f"{fmt(v)} percentage points more often [{fmt(lo, True)}, {fmt(hi, True)}]")
    number("palle vinte, dentro, nei limiti", f"Central balls won ({fmt(v)})")
    v, lo, hi = get("forward", "all", -1)
    number("giocate in avanti, totale", f"{fmt(v)} points of forward plays [{fmt(lo)}, {fmt(hi)}]")
    v, lo, hi = get("forward", "central", -1)
    number("giocate in avanti, dentro", f"{fmt(v)} points of forward plays [{fmt(lo)}, {fmt(hi)}]")
    v, lo, hi = get("loses ball", "wide - central", -1)
    number("palle vinte, fascia - dentro", f"{fmt(v)} points [{fmt(lo)}, {fmt(hi)}] on balls won")
    v, lo, hi = get("forward", "wide - central")
    number("giocate in avanti, fascia - dentro", f"{fmt(v)} [{fmt(lo)}, {fmt(hi)}] on forward plays")
    v, lo, hi = get("loses ball", "all")
    number("palle vinte, totale", f"{fmt(v, True)} [{fmt(lo, True)}, {fmt(hi, True)}]")

    # passaggi con tutti i confondenti, fuori dalla sovrapposizione, quota stimata (robustness.csv, summary.csv)
    n = R.groupby("variant")[["n_step_out", "n_hold"]].first().sum(axis=1)
    number("passaggi con tutti i confondenti", f"{n['base']:,} of {int(m.group(2)) + int(m.group(3)):,} passes")
    outside = pd.read_csv(results / "summary.csv").outside_overlap
    claim("fuori sovrapposizione, uguale per ogni esito", outside.nunique() == 1, f"{outside.tolist()}")
    number("fuori sovrapposizione", f"{outside.iloc[0]} with a step-out probability outside 0.05–0.95")
    number("quota stimata", f"{round(100 * (1 - n['E detected'] / n['base'])):.0f}%")

    # frasi
    def excludes_zero(lo, hi):
        return lo > 0 or hi < 0

    for g in ["central", "wide"]:
        claim(f"metri tolti fuori da zero, {g}", excludes_zero(*get("metres", g)[1:]), "intervallo")
    claim("metri: dentro e fascia non distinguibili", not excludes_zero(*get("metres", "wide - central")[1:]),
          "intervallo fascia - dentro")
    for o in ["loses ball", "forward"]:
        claim(f"{o}: dentro fuori da zero", excludes_zero(*get(o, "central")[1:]), "intervallo")
        claim(f"{o}: fascia non distinguibile da zero", not excludes_zero(*get(o, "wide")[1:]), "intervallo")
        claim(f"{o}: fascia - dentro fuori da zero", excludes_zero(*get(o, "wide - central")[1:]), "intervallo")
    claim("palle vinte, totale non stabilito", not excludes_zero(*get("loses ball", "all")[1:]), "intervallo")
    for o in ["loses ball", "forward"]:
        for g in ["central", "wide - central"]:
            r = E.loc[(o, g)]
            claim(f"togliendo una partita, {o} {g}", (r.loo_min > 0) == (r.loo_max > 0) == (r.estimate > 0),
                  f"loo [{r.loo_min:.3f}, {r.loo_max:.3f}]")
    contrast = R[(R.group == "wide - central") & R.outcome.isin(["loses ball", "forward"])]
    holds = contrast.assign(ok=(contrast.ci_low > 0) | (contrast.ci_high < 0)).groupby("variant").ok.all()
    others = holds.drop(["E extrapolated", "E detected - extrapolated"])
    claim("contrasto fuori da zero in ogni variante", others.all(), ", ".join(others[~others].index) or "tutte")
    claim("solo le stimate non separano le aree", not holds["E extrapolated"], "E extrapolated")
    diff = R[R.variant == "E detected - extrapolated"]
    beyond = int(((diff.ci_low > 0) | (diff.ci_high < 0)).sum())
    number("osservate contro stimate, confronti oltre il rumore", f"differ beyond noise in {beyond} of {len(diff)} comparisons")

    width = max(len(c[0]) for c in checks)
    for label, ok, detail in checks:
        print(f"{'ok  ' if ok else 'NO  '} {label:<{width}}  {detail}")
    print("\nDa controllare a mano (fonte: workbench): 1.5 volte (intercetti, explorations/13), "
          "3 e 5 punti (potenza, explorations/10), 2.3% (explorations/17), 1.8 s e 1.3 s (figura C), "
          "2 GB, 15 minuti e 5 minuti (prove del 10/12 e 12/12), 90th percentile (calibrate_threshold).")
    failed = sum(not ok for _, ok, _ in checks)
    print(f"\n{len(checks) - failed}/{len(checks)} controlli passati")
    return 1 if failed else 0


if __name__ == "__main__":
    args = sys.argv[1:]
    readme = Path(args[0]) if args else Path("README.md")
    results = Path(args[1]) if len(args) > 1 else Path("results")
    sys.exit(main(readme, results))
