# 02 — Costruire la submission

**Pista scelta il 30/11/2026: esce o tiene** ([01](01-scegliere-la-domanda.md)).
Analisi congelata il 03/12/2026. Consegna entro il **19/12/2026 00:01 UTC** (01:01 ora
italiana), su [pretalx](https://pretalx.pysport.org/analytics-cup-2/cfp).

## Decisioni (08/12/2026)

| | Deciso |
|---|---|
| **Nome** | repo `step-out-or-hold`, pacchetto `step_out_or_hold`. "Step out" è il difensore che lascia la linea, "hold" chi tiene la posizione |
| **Licenza** | MIT, in `LICENSE.md` |
| **Perimetro** | analisi principale (soglia, gruppi, esiti, confondenti e tipi, AIPW con bootstrap per partita) più la robustezza, varianti A–G e osservate contro stimate, come comando separato. Potenza (10), intercetti e k (13–14), fascia (15) e verifica col tracking (17) restano nel workbench, citati nel README |
| **Dati** | loader nostro, una funzione sola, che legge da GitHub a un commit fissato, con cache locale, i tre file che servono: tracking, eventi dinamici, `match.json` (le fasi di gioco arrivano già negli eventi). Niente kloppy: vedi sotto |

## Il racconto (08/12/2026)

**La domanda di README e video:**

> *When a pass is in flight and a defender can reach the receiver, should he step out or
> hold his position? And where on the pitch does stepping out pay off?*

È la domanda di `plans/01`, detta per chi guarda. "Should" è l'aggancio; la risposta è un
effetto medio, osservazionale, in pochi tipi fissati prima (dentro/fascia, ricevitore che
arretra/fermo/avanza), non una regola per la singola azione.

**Ogni modulo risponde a un anello della catena.** Quello che non serve alla risposta resta
nel workbench.

| # | Ragionamento | Serve | Modulo |
|---|---|---|---|
| 0 | la domanda | i dati | `data` |
| 1 | confrontare chi esce con chi **poteva uscire e non l'ha fatto**: SkillCorner registra chi pressa, non chi poteva | chi poteva uscire | `arrival`, `opportunities` |
| 2 | com'è finita l'azione | palle perse, giocate in avanti, metri | `outcomes` |
| 3 | non si esce a caso | confronto a parità di situazione | `estimate` |
| 4 | regge se cambio le regole? | varianti | `robustness` |
| 5 | mostrarlo in 2 figure | figure | `figures` |

### Perché non kloppy

Verificato il 07/12/2026 su kloppy 3.19.0 (ultima su PyPI: 3.19.1) e su main:

- `skillcorner.load_open_data` **non conserva `is_detected`**: `PlayerData.other_data` è
  vuoto. La PR che lo aggiunge ([PySport/kloppy#668](https://github.com/PySport/kloppy/pull/668))
  è approvata ma non inclusa in un rilascio;
- `load_open_data` legge sempre il branch `master`: **non si può fissare il commit**;
- kloppy **non legge gli eventi dinamici** SkillCorner: quelli si leggono comunque con pandas.

I file si scaricano senza git-lfs, a un commit fissato, con lo stesso
schema (GitHub reindirizza i file LFS a `media.githubusercontent.com`):

```
https://github.com/SkillCorner/opendata/raw/{SHA}/data/matches/{id}/{id}{suffisso}
suffissi: _tracking_extrapolated.jsonl (≈ 89 MB), _dynamic_events.csv (≈ 5 MB),
          _phases_of_play.csv, _match.json
SHA al 07/12/2026: 4340d274572876239c154c90bc507a9b3250a656
```

Download di una partita ≈ 18 s, parsing ≈ 1 s. Venti partite ≈ 2 GB: la cache evita di
riscaricarle. Frase per il README: *kloppy drops `is_detected` (open PR #668) and
`load_open_data` cannot pin a data commit, so we read the same files with pandas at a
fixed commit.*

## Calendario

| Date | Cosa | Uscita |
|---|---|---|
| 30/11–7/12 | protocollo, analisi, robustezza, variante G, verifiche (notebook 06–17) | fatto |
| 8/12 | passo 0 (questo piano), repo creato, scheletro (`pyproject.toml`, `LICENSE.md`, pacchetto vuoto), loader dati con test | `load_match` che gira da remoto |
| 9–10/12 | port dei moduli 1–6, uno per volta, ciascuno spiegato all'utente | numeri del pacchetto = numeri del workbench |
| 11/12 | robustezza, le 2 figure, comando unico, prova in un venv pulito | repo che gira da zero |
| 12–15/12 | README, testo del video, registrazione | README e video |
| 16/12 | consegna | — |
| 17–18/12 | margine | — |

## Struttura proposta del pacchetto

Da confermare al primo modulo, con la skill `mattpocock-skills:codebase-design`: il
criterio "potenziale open source" chiede moduli con un'interfaccia piccola e leggibile.

```
step-out-or-hold/
  README.md, LICENSE.md, pyproject.toml
  src/step_out_or_hold/
    data.py           load_match(match_id): tracking, eventi, match.json; commit fissato, cache
    arrival.py        tempo di arrivo τ_p (lib/pressione.py)
    opportunities.py  exit_opportunities: difensore × passaggio al rilascio; situations:
                      soglia, gruppi esce/tiene, confondenti, zone, varianti come parametri
                      (scripts/situazioni_rilascio.py, tabella_situazioni.py) — fatto 08/12
    outcomes.py       esito del possesso e metri (scripts/esiti_situazioni.py) — fatto 09/12;
                      l'EPV, solo controllo nell'11, resta fuori
    estimate.py       AIPW, bootstrap per partita, effetti per zona (lib/confronto.py,
                      scripts/risultati.py) — fatto 09/12; categorie di riferimento
                      fissate come nella tesi (con la ridge spostano fino a 0,02)
    robustness.py     varianti A–G, osservate contro stimate (scripts/robustezza.py,
                      soglia_relativa.py) — fatto 09/12; G marcata post hoc nel nome;
                      i mancanti delle categoriche sono una categoria "missing" (prima
                      None e NaN davano riferimenti diversi)
    figures.py        le 2 figure del README — fatto 10/12: effects_figure (bozza A4) e
                      opportunity_figure (bozza C2 scura, "Same chance, two decisions");
                      numeri e frasi dai dati, identiche alle bozze approvate
    __main__.py       python -m step_out_or_hold run | robustness — fatto 10/12; run
                      ridà reports/risultati.csv entro 3e-15, file delle figure per
                      contenuto (who_could_step_out.png, effects.png)
  tests/
```

## Ordine del port

Un modulo per volta: tradotto in inglese, test scritti prima (skill
`mattpocock-skills:tdd`), spiegato all'utente prima di passare al successivo.

1. `data.py`: loader remoto. Test: una partita scaricata ha le colonne attese e
   `is_detected`, e coincide con il clone locale.
2. `arrival.py`: test su casi noti (difensore fermo, in corsa verso il punto, in corsa
   opposta), già in `tests/test_tempo_arrivo.py`.
3. `opportunities.py`: test di equivalenza con `reports/situazioni_rilascio.csv` e
   `reports/tabella_situazioni.csv` (113.220 coppie; esce 1.893, tiene 3.490, mista 192,
   fuori 3.000).
4. `outcomes.py`: equivalenza con `reports/esiti_situazioni.csv`.
5. `estimate.py`: stesse stime e intervalli di `scripts/risultati.py` con lo stesso seme.
6. `robustness.py`: stesse righe di `reports/robustezza.csv` e
   `reports/robustezza_soglia_relativa.csv`.
7. `figures.py` e `__main__.py`.

I test di equivalenza girano **nel workbench**, perché i `reports/` non vanno nel repo
pubblico. Nel repo vanno i test unitari e una prova su una partita. Quando un test di
equivalenza ha un criterio deterministico ("le righe coincidono"), il port del modulo si
può affidare a un `/goal` (CLAUDE.md §1).

Da sistemare durante il port: la docstring di `lib/data.py` dice ancora che la consegna
userà `load_open_data()`.

## Checklist dei requisiti formali

Dal [regolamento 2.0](https://pysport.org/analytics-cup/editions/analytics-cup2/rules)
e dalla pagina di consegna, letti il 30/11/2026. Dettagli in
[`notes/challenge.md`](../notes/challenge.md).

- [ ] **Video YouTube** pubblico, **max 3 minuti**, con la voce dell'utente:
      cosa, perché, come, implicazioni e potenziale open source
- [ ] **Repo GitHub pubblico** con tutto il codice (dati esclusi)
- [ ] **`LICENSE.md`** con licenza MIT
- [ ] **`README.md` max 1000 parole**, **max 2 figure o tabelle in totale**,
      coerente con il video
- [ ] Il README contiene le istruzioni per riprodurre i risultati in un
      **ambiente pulito**
- [x] Il progetto **gira out of the box**, testato da zero e non sul venv del
      workbench (codice che non gira = squalifica) — 10/12, vedi sotto
- [ ] **Nessun file di dati** nel repo: i dati si scaricano da
      [SkillCorner/opendata](https://github.com/SkillCorner/opendata), al commit fissato
- [ ] Solo dati SkillCorner della gara (niente video, niente altre partite)
- [ ] Nessun software proprietario
- [ ] Tutto in **inglese**
- [ ] Consegna su pretalx, nella regione scelta

## Criteri di giudizio

Cinque criteri, 20% ciascuno: rilevanza, metodo, originalità, comunicazione,
**potenziale open source**. L'ultimo pesa quanto il metodo: la consegna è un
pacchetto installabile con un'API leggibile, non un notebook con funzioni
dentro.

## Repo separato

`submission/` sta dentro questa cartella ma è un repo git a sé, in `.gitignore` di
`sport_code_repo` (CLAUDE.md §2). Il repo GitHub pubblico lo crea l'utente, o Claude
dopo un ok esplicito. I commit li fa l'utente.

## Verifica finale dell'ambiente pulito

Non basta che giri sul tuo venv: quello ha dentro mezzo workbench.

**Fatta il 10/12** dall'utente, fuori dalle cartelle git: clone da GitHub (repo privata),
venv nuovo con Python 3.12, `pip install`, cache dei dati nuova
(`STEP_OUT_OR_HOLD_CACHE`), `python -m step_out_or_hold run`. Esito: soglia 2,18 s, esce
1.893, tiene 3.490, i quattro file in `results/`. **884 s in tutto**, quasi tutti di
download delle 20 partite (circa 2 GB); il calcolo vero è circa 1 minuto (66 s di CPU),
come sulla cache già piena. Per il README: Python ≥ 3.10 (il `python3` di sistema del Mac
è il 3.9 e pip lo rifiuta), circa 15 minuti e 2 GB al primo run, circa 1 minuto dopo.

```bash
python3 -m venv /tmp/ac-clean
/tmp/ac-clean/bin/pip install .
# poi i comandi del README, nell'ordine in cui li scrive
```

Se fallisce, manca una dipendenza o c'è un percorso locale rimasto nel codice.

## Conteggio parole

I limiti (1000 parole nel README, 3 minuti di video) vanno verificati, non
stimati a occhio. Per il video, 3 minuti sono circa 380–400 parole di testo
parlato.

```bash
python3 -c "
import re
print(len(re.findall(r'\S+', open('README.md').read())), 'parole nel README')
"
```

Il conteggio comprende titoli, didascalie e istruzioni: se il regolamento non
dice cosa escludere, si conta tutto.
