# Analytics Cup — workbench

Spazio di preparazione alla **SkillCorner X PySport Analytics Cup**, su dati di
tracking broadcast open source.

Questa cartella non è la submission: è il workbench, cioè esplorazioni, piani e
ipotesi scartate. La submission è un repo pubblico separato, sta in
`submission/` ed è esclusa da questo repo. Vedi [CLAUDE.md](CLAUDE.md).

## Stato

| | |
|---|---|
| Edizione | **Analytics Cup 2.0**, calcio, tema *Defensive Positioning*. Iscrizione fatta |
| Consegna | entro il **19/12/2026 00:01 UTC** su [pretalx](https://pretalx.pysport.org/analytics-cup-2/cfp): video da max 3 minuti, repo pubblico, README da max 1000 parole. Regole in [`notes/challenge.md`](notes/challenge.md) |
| Pista | **Esce o tiene**: quando un difensore può arrivare sul ricevitore durante il volo del passaggio, conviene uscire o tenere la posizione? Scelta il 30/11/2026, vedi [`plans/01`](plans/01-scegliere-la-domanda.md) |
| Repo di submission | *da creare* (non è più un fork: la 2.0 non ha template) |
| Dati | clonati in `sport_data/skillcorner-opendata/` |

## Come si è arrivati alla pista

Le decisioni stanno nelle issue della mappa
[Analytics Cup: scegliere la pista per la 2.0](https://github.com/lollokomotiv/sport_code_repo/issues/1):

1. cosa è già stato presentato sulla difesa (#2) e cosa propongono i paper (#3);
2. sei piste grezze (#4), poi una shortlist di tre (#5);
3. cosa offrono i vendor (#7);
4. due verifiche sui dati: valore concesso per difensore (#8) ed esce o tiene (#9);
5. la scelta (#6), dopo aver visto i repo 2.0 già pubblici: le altre due piste
   della shortlist hanno già concorrenti diretti, "esce o tiene" no.

## Struttura

```
plans/          filoni di lavoro, numerati per priorità
explorations/   notebook esplorativi, una domanda ciascuno
notes/          risorse, glossari, letteratura
submission/     repo della consegna (gitignored, non ancora creato)
```

## Setup

```bash
python3 -m venv ~/Documents/Projects/sport_venvs/analytics_cup_project
source ~/Documents/Projects/sport_venvs/analytics_cup_project/bin/activate
pip install -r requirements.txt
```

## I dati

20 partite della **A-League australiana 2024/25**, tracking broadcast a 10 fps,
più eventi dinamici, fasi di gioco e aggregati stagionali.

```bash
git clone https://github.com/SkillCorner/opendata.git \
  ~/Documents/Projects/sport_data/skillcorner-opendata
```

I file di tracking sono su **Git LFS** (~90 MB ciascuno): servono `git lfs install`
e `git lfs pull` per scaricarli davvero. Senza, sul disco trovi solo dei puntatori
da 133 byte.

In alternativa, e nella submission (che deve girare su una macchina pulita), `kloppy` scarica una partita
alla volta direttamente da GitHub:

```python
from kloppy import skillcorner
dataset = skillcorner.load_open_data(match_id=1886347, coordinates="skillcorner")
```

## Riferimenti

- [Analytics Cup](https://pysport.org/analytics-cup) · [regolamento 2.0](https://pysport.org/analytics-cup/editions/analytics-cup2/rules) · [consegna su pretalx](https://pretalx.pysport.org/analytics-cup-2/cfp)
- [SkillCorner/opendata](https://github.com/SkillCorner/opendata) — dati, 17 notebook tutorial, viz tools
- Submission dell'edizione 1.0 (2026): [presentazioni](https://skillcorner.com/event-2026/analytics-cup-2026-presentations), template [Research](https://github.com/PySport/analytics_cup_research) · [Analyst](https://github.com/PySport/analytics_cup_analyst) (non valgono per la 2.0)
- Risorse e librerie: [notes/risorse.md](notes/risorse.md)
