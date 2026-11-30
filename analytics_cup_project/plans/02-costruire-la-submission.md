# 02 — Costruire la submission

**Pista scelta il 30/11/2026: esce o tiene** ([01](01-scegliere-la-domanda.md)).
Consegna entro il **19/12/2026 00:01 UTC** (01:01 ora italiana), su
[pretalx](https://pretalx.pysport.org/analytics-cup-2/cfp).

## Calendario

| Date | Cosa | Uscita |
|---|---|---|
| 30/11–1/12 | chiudere la #6, aggiornare le regole, **fissare il protocollo prima dei risultati**; verificare come leggere `is_detected` da remoto | protocollo in [01](01-scegliere-la-domanda.md) |
| 2–7/12 | analisi: le tre condizioni della #9, esiti dalle code leggere, confronto aggiustato, bootstrap per partita, robustezza | numeri, letti insieme |
| 8–11/12 | repo pubblico: pacchetto, test, script che rigenera le figure, prova in un venv pulito | repo che gira da zero |
| 12–15/12 | README, testo del video, registrazione | README e video |
| 16/12 | consegna | — |
| 17–18/12 | margine | — |

## Checklist dei requisiti formali

Dal [regolamento 2.0](https://pysport.org/analytics-cup/editions/analytics-cup2/rules)
e dalla pagina di consegna, letti il 30/11/2026. Dettagli in
[`notes/challenge.md`](../notes/challenge.md).

- [ ] **Video YouTube** pubblico, **max 3 minuti**, con la voce dell'utente:
      cosa, perché, come, implicazioni e potenziale open source
- [ ] **Repo GitHub pubblico** con tutto il codice (dati esclusi)
- [ ] **`LICENSE.md`** con licenza open source (MIT o Apache 2.0)
- [ ] **`README.md` max 1000 parole**, **max 2 figure o tabelle in totale**,
      coerente con il video
- [ ] Il README contiene le istruzioni per riprodurre i risultati in un
      **ambiente pulito**
- [ ] Il progetto **gira out of the box**, testato da zero e non sul venv del
      workbench (codice che non gira = squalifica)
- [ ] **Nessun file di dati** nel repo: i dati si scaricano da
      [SkillCorner/opendata](https://github.com/SkillCorner/opendata), a un
      commit fissato
- [ ] Solo dati SkillCorner della gara (niente video, niente altre partite)
- [ ] Nessun software proprietario
- [ ] Tutto in **inglese**
- [ ] Consegna su pretalx, nella regione scelta

## Criteri di giudizio

Cinque criteri, 20% ciascuno: rilevanza, metodo, originalità, comunicazione,
**potenziale open source**. L'ultimo pesa quanto il metodo: la consegna è un
pacchetto installabile con un'API leggibile, non un notebook con funzioni
dentro.

## Il passaggio dal workbench alla submission

Il codice nasce in `explorations/` e `lib/` e si trasferisce nel pacchetto della
consegna quando è maturo, tradotto in inglese. **Il caricamento dati va
riscritto di proposito:**

```python
# workbench — clone locale, veloce
pd.read_json(DATA / "matches" / str(mid) / f"{mid}_tracking_extrapolated.jsonl", lines=True)

# submission — da GitHub, riproducibile ovunque
skillcorner.load_open_data(match_id=mid, coordinates="skillcorner")
```

Isolalo in una funzione sola invece di spargere percorsi nel codice: così la
riscrittura tocca un punto solo.

**Da verificare per primo:** kloppy non espone `is_detected`, che serve al
controllo di robustezza. Se resta così, il caricatore della consegna deve
leggere il JSONL grezzo da remoto.

## Verifica finale dell'ambiente pulito

Non basta che giri sul tuo venv: quello ha dentro mezzo workbench.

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
