# Esplorazioni

Notebook esplorativi, numerati, **una domanda ciascuno**. Possono essere sporchi —
è il loro scopo. Ma ognuno deve avere in cima una cella markdown che dice quale
domanda sta ponendo, perché fra due mesi non te lo ricordi.

Quello che matura qui viene poi portato in `submission/src/`, riscrivendo il
caricamento dati (vedi [`../plans/02-costruire-la-submission.md`](../plans/02-costruire-la-submission.md)).

Dal 06 in poi i notebook sono la pista *esce o tiene*. L'ordine di lettura consigliato
per capire la tesi, con le sezioni corrispondenti, è nella pagina del percorso
([`../notes/percorso-esce-o-tiene.html`](../notes/percorso-esce-o-tiene.html), §14).

| # | Domanda | Risposta breve |
|---|---|---|
| [00](00-quanto-e-osservato.ipynb) | Quanto di questo tracking è davvero osservato e non estrapolato? | **59%** su una partita intera. 87% vicino alla palla, 18% oltre i 40 m, 15% per il portiere. |
| [01](01-struttura-dei-file-match.ipynb) | Cosa contengono i quattro file di una partita e come si collegano? | `frame` è la chiave universale. Documentato file per file in [`notes/dati/`](../notes/dati/). |
| [02](02-body-pose.ipynb) | Quanto del body pose è davvero utilizzabile? | **45,7%** dei giocatori in campo (non 31%: conta il denominatore). 77% vicino alla palla, 10% oltre i 40 m. Busto preciso a 6 cm, estremità a 21. |
| [03](03-calcolo-tau-opp.ipynb) | Come si calcola τ_opp (Narizuka et al.) sui dati SkillCorner, passo per passo? | Modello, primo attraversamento, velocità per derivata centrale, un possesso spiegato. Coincide con `scripts/calcola_tau.py` e con `reports/tau_opp.csv`. §10: confronto con `time_to_impact`. |
| [04](04-pressing-intensity-unravel.ipynb) | La Pressing Intensity di unravelsports gira sui nostri dati, e sul portatore dice la stessa cosa di τ_opp? | Gira via kloppy. Su una partita il TTI minimo sul portatore concorda poco con τ_opp (ρ = 0,65) e con `time_to_impact` (−0,67, contro −0,86 di τ_opp). Soglia di 0,7 s; nel 16% dei possessi la squadra in possesso non coincide con quella SkillCorner. |
| [05](05-valore-concesso-verifica.ipynb) | La regola di coinvolgimento di *Blame* regge sui nostri dati come valore concesso per difensore? | Geometria sì: 97–99% dei difensori coinvolti osservati, coinvolgimento grezzo stabile fra metà delle partite (r = 0,69). Classifica per valore no (r = 0,03), per le code pesanti del valore e non per l'EPV chiuso: con Δ distanza r = 0,36. |
| [06](06-esce-o-tiene-verifica.ipynb) | Il gruppo di trattamento di *esce o tiene* è stabile, e il gruppo "tiene" si costruisce dal tracking? | Sì come insieme sotto soglia al rilascio (S90 = 2,51 s): azzerando le velocità resta l'87% delle coppie, il difensore più rapido invece cambia nel 22%. "Tiene": 25.085 coppie, `other` ne copre il 4%; il 71% è copertura con un compagno che esce. Il 62% delle uscite parte durante il volo del pallone. |
| [07](07-soglia-poteva-uscire.ipynb) | Quali difensori "potevano uscire" sul ricevitore? | τ_p sotto **2,18 s**, il 90° percentile fra le uscite pressure/pressing partite nel volo (in metri, 15,8 m, resta come controllo). Le uscite già in corso al rilascio e le rincorse/contropressioni stanno fuori dal confronto. |
| [08](08-esito.ipynb) | Con quale esito si confrontano esce e tiene? | Due, affiancati e senza pesi: come finisce il possesso del ricevitore (perde palla, gioca indietro o di lato, gioca in avanti) e i metri guadagnati fino al primo fra 5 s, gioco fermo e perdita. La misura dei metri ora si ferma alla perdita. |
| [09](09-confondenti-e-tipi.ipynb) | Chi esce e chi tiene si trovano già in situazioni diverse al rilascio? | Sì: lo sbilanciamento più forte è il ricevitore che va verso la propria porta (**−0,31** standardizzato). Confondenti nel modello; tipi di situazione: ricevitore (arretra, fermo, avanza) e corridoio (dentro, fascia); costruzione bassa esplorativa. |
| [10](10-potenza.ipynb) | Quanto deve essere grande un effetto perché lo stimatore lo veda? | Sul totale **3,2 punti** di palle perse e 1,2 m; nei tipi 4,5–5,7 punti; fra due tipi circa **9**. Senza correzione si sbaglierebbe di 5,1 punti, con l'AIPW di 0,3–0,4. Intervalli un po' ottimisti (93,5% invece di 95%). |
| [11](11-risultati.ipynb) | Uscire durante il volo cambia come finisce l'azione? E dove? | Toglie **4,1 m** all'attacco e riduce le giocate in avanti (−2,8 punti). Dentro al campo ruba palloni (**+4,3**) e toglie giocate in avanti (**−6,5**); in fascia non si vede. Lo scambio atteso non c'è. |
| [12](12-robustezza.ipynb) | Le letture reggono cambiando una regola alla volta? | In tutte le varianti A–E reggono i metri, "dentro conviene", "non si vede" in fascia e il contrasto fascia − dentro; osservate e stimate non si distinguono (20 confronti su 21). Regge meno "conviene" sul totale. |
| [13](13-intercetti.ipynb) | Quanto pesa contare solo i passaggi arrivati? | Il **12,8%** dei passaggi in cui qualcuno poteva uscire viene intercettato. "Dentro conviene" regge finché chi tiene non intercetta più di **1,5 volte** chi esce (k); il contrasto fascia − dentro sulle giocate in avanti regge per ogni k. |
| [14](14-stima-k.ipynb) | Quanto vale k nei dati? | Non si sa: la regola dal tracking ha AUC **0,73**, sotto lo 0,80 fissato prima, quindi stop e k resta un limite. Solo come indicazione, k ≈ 1,4. |
| [15](15-fascia.ipynb) | Perché in fascia uscire non serve? | Esplorativa, a posteriori. L'uscita è la stessa; in fascia il ricevitore gioca di prima (+9,2 punti) e il passaggio dopo va meno verso il centro (−7,0). Un'ipotesi, non un risultato. |
| [16](16-soglia-relativa.ipynb) | E se "poteva uscire" fosse relativo al pallone (τ_p − volo)? | Variante G, a posteriori: margine di **0,67 s** dopo il pallone, cambia un quarto delle situazioni. Il nucleo regge; la fascia passa da "non si vede" a "non conviene", al limite. Da qui la frase sulla fascia nella tesi. |
| [17](17-esce-nel-tracking.ipynb) | "Esce nel volo" (etichetta SkillCorner) si vede nel tracking? | Sì: chi esce accelera verso il ricevitore nel volo (**+1,6 m/s**, arriva a 5,7 m), chi tiene no (9,1 m). Meno dell'1% delle situazioni *tiene* ha un difensore che accelera come chi esce. Il `frame_start` arriva circa **0,5 s** dopo lo scatto: 3,9% delle *tiene* ha un'uscita con lo sforzo nel volo, e nel 29% delle uscite lo sforzo era già in corso al rilascio. |

## Come eseguirli

```bash
source .venv/bin/activate          # dalla cartella analytics_cup_project/
jupyter lab
```

I notebook aggiungono `..` a `sys.path` per importare `lib/`.
