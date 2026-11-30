# La challenge: Analytics Cup 2.0

Cosa sappiamo dell'edizione in corso e cosa cambia rispetto alla 2026. Le regole
formali della 2.0 sono qui sotto, in «Regole della consegna» (lette il
30/11/2026); la checklist operativa sta in
[`plans/02`](../plans/02-costruire-la-submission.md).

## Fonte

Screenshot della sezione *"Choose your challenge"* del sito della gara, fornito il
04/10/2026. La pagina [pysport.org/analytics-cup](https://pysport.org/analytics-cup)
si carica via JavaScript e da riga di comando non se ne legge il contenuto: per i
dettagli resta da riaprirla nel browser.

![Choose your challenge — Analytics Cup 2.0](img/analytics-cup-2-temi.png)

## Cosa dice

- **Niente track fissi.** *"There are no fixed tracks in Analytics Cup 2.0."* Si
  può consegnare *"an original piece of analysis, research, methodology,
  visualisation or practical tool"*.
- **Domanda libera, con un tema per sport** scelto *"to encourage projects with
  practical value for teams and practitioners"*.
- **Calcio — Defensive Positioning.** *"How can tracking and contextual data help
  us better understand the way players and teams defend?"* Esempi citati: *team
  shape, spacing, pressure, compactness, marking, defensive decision-making*,
  oppure *"another question that could help analysts and coaches evaluate
  defensive performance"*.
- **Basket — Shot Quality.** *"What makes one shot better than another?"*, con
  posizionamento, pressione difensiva, movimento, spaziatura e contesto.
- **Due dataset, due competizioni regionali.** *"Either dataset can be entered in
  either regional competition. Your sport does not determine your region."*

## Cosa cambia per il workbench

- **La scelta Research / Analyst del piano 01 non esiste più.** La tabella in
  [`plans/01`](../plans/01-scegliere-la-domanda.md) resta come traccia, ma la
  decisione da prendere è un'altra: che tipo di contributo consegnare (analisi,
  metodo, visualizzazione, tool).
- **Il tema del calcio è la difesa**, e nomina esplicitamente pressione e
  decisione difensiva: le stesse famiglie delle piste A e B.
- **"Practical value for teams and practitioners"** diventa un criterio da
  aggiungere ai filtri delle piste.
- **Il template non c'è più.** *Aggiornamento del 30/11/2026:* la 2.0 chiede un
  repo pubblico qualsiasi, un README e un video, non un fork di
  `PySport/analytics_cup_<track>`. Vedi sotto.

## Regole della consegna

Lette il 30/11/2026 dalla [pagina di consegna su
pretalx](https://pretalx.pysport.org/analytics-cup-2/cfp) e dal [regolamento
2.0](https://pysport.org/analytics-cup/editions/analytics-cup2/rules). La pagina
di PySport si carica via JavaScript: il testo è stato estratto dal bundle del
sito.

**Cosa si consegna:**

1. un **video YouTube** pubblico di **max 3 minuti**, presentato e con la voce
   di chi partecipa: cosa si è fatto, perché, come, e le implicazioni e il
   potenziale open source. *La pagina pretalx parla anche di "one-minute
   pitch": è una svista, il regolamento dice tre minuti;*
2. un **repo GitHub pubblico** con tutto il codice (dati esclusi), con licenza
   open source e file `LICENSE.md`. Deve *"work out of the box"*;
3. un **`README.md` di max 1000 parole**, con **max 2 figure o tabelle in
   totale**, scritto "in your own words" e coerente con il video. Deve contenere
   le istruzioni per riprodurre i risultati in un ambiente pulito.

**Vincoli:**

- solo il dataset SkillCorner della gara, o delle edizioni precedenti. Video o
  altre partite = squalifica immediata;
- niente software proprietario (Excel, Tableau, Power BI);
- lavoro nuovo, fatto per la gara: librerie esistenti ammesse se dichiarate;
- individuale o in coppia; una sola regione (Europa o USA);
- squalifica anche per consegna in ritardo e per codice che non gira.

**Giudizio**, cinque criteri al 20%: rilevanza, metodo, originalità,
comunicazione, potenziale open source (*"Can others reproduce, reuse or develop
the work further?"*).

**Premi:** sei finalisti per regione, 500 € ciascuno; al vincitore regionale una
borsa di 1500 € per trasformare il progetto in un pacchetto Python o in una pull
request a un pacchetto esistente.

## Date

*Confermate il 30/11/2026.*

| Data | Cosa |
|---|---|
| **19/12/2026 00:01 UTC** | chiusura delle consegne su pretalx (01:01 ora italiana) |
| 08/01/2027 | annuncio dei finalisti |
| 17/02/2027 | finale europea a Parigi, solo in presenza. *L'abbinamento 17/02 Parigi e 24/02 Boston è dedotto dall'ordine delle date sul sito* |

Le iscrizioni sono chiuse; l'utente è iscritto.

Cosa è già stato presentato nell'edizione precedente, e i repo 2.0 già visibili:
[`gia-presentato.md`](gia-presentato.md).
