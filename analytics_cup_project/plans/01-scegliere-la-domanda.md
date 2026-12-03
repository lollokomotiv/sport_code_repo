# 01 — Scegliere track e domanda

## Decisione del 30/11/2026: esce o tiene

**La domanda:** quando un difensore può arrivare sul ricevitore durante il volo
del passaggio, conviene uscire o tenere la posizione, e in quali situazioni?

- **Livello 1**, sulle 20 partite, è la consegna. Il body pose (livello 2, 2
  partite) resta come **analisi aggiuntiva, solo se resta tempo** dopo che il
  livello 1 è chiuso e il repo gira da zero. Ci sono già quattro repo 2.0 sul
  pose: se entra, entra come dimostrazione di metodo, non come risultato.
- **Tipo di contributo:** metodo più tool. Le situazioni di scelta si devono
  poter costruire da qualsiasi partita in formato SkillCorner.
- **Perché questa:** è l'unica pista della shortlist senza un concorrente
  visibile ([`notes/gia-presentato.md`](../notes/gia-presentato.md),
  aggiornamento del 30/11). SkillCorner misura lo stile e l'esito delle uscite
  avvenute, non il confronto con il tenere
  ([`notes/vendor-difesa.md`](../notes/vendor-difesa.md) §4). La verifica sui dati
  è fatta ([#9](https://github.com/lollokomotiv/sport_code_repo/issues/9),
  [`explorations/06`](../explorations/06-esce-o-tiene-verifica.ipynb)).
- **Le tre condizioni della #9** valgono: separare la copertura (esce un
  compagno) dal mantenimento (non esce nessuno); restringere "poteva uscire" con
  la distanza al rilascio; finestra di decisione uguale al volo del pallone.

**Prossimo passo: il protocollo, fissato prima di guardare i risultati.** Da
decidere insieme:

1. la soglia di distanza al rilascio che restringe "poteva uscire".
   *Numeri del 30/11/2026* (`scripts/situazioni_rilascio.py` →
   `reports/situazioni_rilascio.csv`, stessi numeri del notebook 06):
   - sotto S90 la distanza dal punto di ricezione è già limitata (90° percentile
     16,3 m). A velocità zero τ_p è la distanza riscritta in secondi (Spearman
     1,000; con le velocità 0,990). Una soglia di distanza equivale a τ_p con
     velocità azzerate;
   - ricalcolata sulle uscite `pressure`/`pressing` partite entro la ricezione
     (4.056), la soglia scende da 2,51 a **2,18 s** (distanza: **15,8 m**). Le
     coppie sotto soglia passano da 34.084 a 24.377, il 91% delle uscite nel volo
     resta dentro;
   - il 36,8% di quelle uscite parte esattamente 2 frame dopo il rilascio: era già
     in corso quando il pallone è partito. Senza di loro la soglia sale a 2,32 s
     (17,1 m).

   **Deciso il 30/11/2026** ([`explorations/07`](../explorations/07-soglia-poteva-uscire.ipynb)):
   "poteva uscire" = **τ_p < 2,18 s** (90° percentile sulle uscite nel volo); la
   distanza < 15,8 m resta come controllo di robustezza. Le uscite partite entro 2
   frame dal rilascio sono un terzo gruppo, **"già in uscita"**, fuori dal
   confronto principale. Gruppi: esce nel volo 3.298 coppie, già in uscita 2.375,
   copertura 9.967, mantenimento 8.737.

   **Aperto:** il 26% delle uscite nuove è `recovery_press` (rincorsa da dietro) e
   il 9% `counter_press`. Va deciso se restano nel trattamento;
2. l'esito, con code leggere (lezione della #8): candidati il recupero o
   l'interruzione entro 5 s e l'avanzamento del ricevitore.
   **Deciso il 01/12/2026** ([`explorations/08`](../explorations/08-esito.ipynb),
   `scripts/esiti_situazioni.py`):
   - **principale:** come finisce il possesso del ricevitore: perde palla 20,8%,
     gioca indietro o di lato 57,5%, gioca in avanti 20,3% (8.300 situazioni);
     falli subiti (1,4%) a parte;
   - **secondario:** metri guadagnati dall'attacco verso la porta fra la ricezione
     e il primo fra 5 s, gioco fermo e perdita della palla (si ferma a 5 s nel 60%
     dei casi, alla perdita nel 26%, al gioco fermo nel 14%). Code leggere: il 10%
     più grande porta il 30% del totale, contro il 64% dell'EPV. Mediane: gioca in
     avanti +12,8 m, perde palla +1,1 m, indietro o di lato 0,0 m.

   La prima versione seguiva il pallone anche dopo la perdita (perde palla:
   mediana +4,3 m). Corretta il 01/12 su decisione dell'utente;
3. **il confronto si fa fra situazioni, non fra coppie** (deciso il 01/12): l'esito
   è uno per situazione, quindi chi esce e chi copre nella stessa situazione hanno
   lo stesso esito. Si confrontano le situazioni in cui qualcuno esce (1.893; le 192 miste solo come controllo) con
   quelle in cui non esce nessuno (3.490);
4. i confondenti dell'aggiustamento: zona, τ_p, compagni sotto soglia, lunghezza
   del passaggio.
   **Deciso il 02/12/2026:** gruppi per situazione come qui sotto, con le 192
   miste usate solo come controllo; i due esiti si presentano **affiancati, senza
   pesi**: combinarli richiederebbe pesi arbitrari o un modello di valore (l'EPV
   scartato), e sceglierli dopo aver visto il confronto non è ammesso.
   *Primo controllo del 01/12/2026.* Gruppi per situazione:
   **esce** = almeno un'uscita nuova `pressure`/`pressing` sotto soglia e nessun'altra
   uscita (1.893); **tiene** = nel volo non esce nessuno (3.490); fuori le 192
   miste. Differenze standardizzate (esce − tiene), tutte misurate al rilascio:
   distanza dal centro +0,23, lunghezza del passaggio +0,20, profondità −0,15,
   difensori sotto soglia −0,15, τ_p minimo +0,06, volo −0,03. Fase `build_up`
   17,2% contro 8,3%. Da valutare: squadra in difesa, movimento del ricevitore al
   rilascio, stato della partita.
   *Secondo controllo del 02/12/2026* (ricevitore al rilascio aggiunto a
   `scripts/situazioni_rilascio.py`):
   - squadra in difesa: quota di situazioni "esce" dal 28% (Brisbane) al 46%
     (Melbourne City), complessiva 35%; squadra in attacco: dal 29% al 43%;
   - ricevitore al rilascio: velocità −0,05, verso il passatore −0,06, distanza dal
     punto di ricezione −0,08, ma **componente verso la porta avversaria −0,31**
     (esce: mediana −0,65 m/s, cioè il ricevitore va verso la propria porta;
     tiene: −0,10). È lo sbilanciamento più forte trovato;
   - stato della partita: differenze di 1–2 punti; minuto +0,02. `game_state`
     coerente con la differenza reti; in 1899585 manca un gol negli eventi (il
     punteggio si ferma all'1-1, il finale è 2-1).

   **Deciso il 02/12/2026** ([`explorations/09`](../explorations/09-confondenti-e-tipi.ipynb),
   `scripts/tabella_situazioni.py`):
   - confondenti nel modello: profondità, distanza dal centro, τ_p minimo,
     difensori sotto soglia, lunghezza del passaggio, durata del volo, direzione
     del passaggio ricevuto, fase (fasi rare accorpate in "altra"), ricevitore al
     rilascio (verso la porta, verso il passatore, velocità), squadra in difesa,
     squadra in attacco, stato della partita. Escluso il minuto (+0,02). Controllo:
     la partita al posto delle due squadre. Limite dichiarato: l'orientamento del
     corpo del ricevitore;
   - **tipi di situazione**, fissati prima dei risultati: **ricevitore** al
     rilascio lungo l'asse della porta (arretra sotto −1 m/s 786 esce / 1.095
     tiene, fermo 695 / 1.310, avanza sopra +1 m/s 412 / 1.085) e **corridoio**
     (`channel_start` wide: fascia 982 / 1.507, dentro 911 / 1.983). La
     costruzione bassa (326 / 289) è **esplorativa**. I tipi non si incrociano fra
     loro, e si riportano tutti;
5. l'incertezza.
   **Deciso il 02/12/2026:**
   - stima: per ogni esito la differenza fra "in tutte le situazioni qualcuno
     esce" e "in tutte nessuno esce", a parità di confondenti, sulle situazioni
     esce + tiene e dentro ogni tipo;
   - stimatore AIPW (doubly robust): modello della scelta logistico, modello
     dell'esito separato per esce e tiene (logistico per le quote, lineare per i
     metri), regressioni con una penalità ridge leggera, scritte in numpy
     (`lib/confronto.py`). Fuori le situazioni con probabilità di uscita sotto il
     5% o sopra il 95%, contate e dichiarate;
   - intervalli al 95% con bootstrap per partita (20 partite estratte con
     reinserimento, tutto rifatto, 2.000 repliche, soglia di 2,18 s fissa) e le
     20 stime togliendo una partita alla volta. Le differenze fra tipi escono
     dallo stesso bootstrap;
   - lettura. "Aumenta" vuol dire intervallo sopra zero: **conviene** se le palle
     perse aumentano e le giocate in avanti no; **non conviene** se le giocate in
     avanti aumentano e le palle perse no; **scambio** se aumentano tutte e due;
     **non si vede** se gli intervalli comprendono lo zero. I metri si riportano
     accanto, come controllo;
   - **completamento della regola (confermato il 02/12/2026):** per chi
     difende sono favorevoli più palle perse e meno giocate in avanti. Conviene se
     almeno un esito è favorevole e nessuno sfavorevole; non conviene al contrario;
     scambio se uno è favorevole e l'altro sfavorevole; non si vede se tutti e due
     comprendono lo zero. Copre le tre combinazioni rimaste fuori;
   - **EPV come esito di controllo** (confermato il 02/12/2026, dopo la specifica
     SkillCorner, Dynamic Events CSV Specifications p. 11 e README del repo dei
     dati): EPV della squadra in attacco alla fine del possesso del ricevitore meno
     EPV alla fine del possesso del passatore, cioè al rilascio. Non
     `possession_epv_delta_for`, che parte dalla ricezione e sottrarrebbe l'effetto
     dell'uscita. Limite dichiarato: il modello (GNN-LSTM sul tracking) vede le
     posizioni dei difensori, quindi un difensore vicino abbassa il valore per
     costruzione. Non entra nella regola di lettura: si riporta accanto;
6. la robustezza: confronto a parità di posizione della palla fra situazioni
   osservate e non (il metodo di `backline`, non la semplice restrizione alle
   osservate); le uscite già in corso al rilascio (36,8% delle uscite nel volo,
   notebook 07 §6), che i gruppi escludono già dal confronto principale: il
   controllo va ridefinito prima di farlo, come quello sulle 192 miste;
7. una simulazione di potenza al campione reale, per leggere un eventuale
   risultato nullo. **Anticipata prima dei risultati** (deciso il 02/12/2026):
   fatta dopo, avendo visto il risultato, varrebbe meno.
   **Fatta il 02/12/2026** ([`explorations/10`](../explorations/10-potenza.ipynb),
   `scripts/potenza.py`; esiti inventati sulle situazioni vere, dai dati veri solo
   grandezze di esce e tiene insieme). Effetto trovato 8 volte su 10:
   - palle perse (17,5% di partenza): 3,2 punti sul totale, 4,5–5,7 nei tipi
     principali; giocate in avanti (22,5%) circa un decimo in più; costruzione
     bassa al 65% anche con 8 punti;
   - metri: 1,2 m sul totale, 1,6–2,4 m nei tipi;
   - differenza fra due tipi: circa 9 punti;
   - lo stimatore sbaglia di 0,3–0,4 punti dove il confronto senza correzione
     sbaglia di 5,1; intervalli un po' ottimisti (copertura 92–94%, bootstrap per
     partita 93,5%; falsi allarmi 6–9%, bootstrap 6,5%). Da dichiarare.
   "Non si vede" si legge quindi come: sotto ~3 punti sul totale, sotto 5–6 in un
   tipo, sotto 9 fra due tipi.

**Risultati del 02/12/2026** ([`explorations/11`](../explorations/11-risultati.ipynb),
`scripts/risultati.py`), con il protocollo qui sopra senza modifiche. Differenza
esce − tiene, intervallo al 95% del bootstrap per partita:

| Tipo | Palle perse (punti) | Giocate in avanti (punti) | Lettura | Metri |
|---|---|---|---|---|
| totale | +1,6 [−0,5, +3,6] | −2,8 [−4,7, −0,7] | conviene | −4,1 [−5,0, −3,2] |
| ricevitore arretra | +1,5 [−1,6, +4,6] | −4,6 [−7,2, −1,4] | conviene | −3,0 |
| ricevitore fermo | +2,2 [−1,2, +5,6] | −1,2 [−3,6, +1,3] | non si vede | −4,0 |
| ricevitore avanza | +0,9 [−3,9, +5,3] | −2,6 [−7,1, +1,9] | non si vede | −5,7 |
| dentro | +4,3 [+1,9, +6,4] | −6,5 [−9,0, −3,4] | conviene | −4,0 |
| fascia | −1,6 [−4,4, +1,6] | +1,7 [−0,7, +4,1] | non si vede | −4,3 |
| costruzione bassa (esplorativa) | +1,5 [−3,8, +7,5] | −2,1 [−7,9, +4,3] | non si vede | −0,6 |

- fascia − dentro: palle perse −5,8 [−8,7, −2,1], giocate in avanti +8,2 [+4,2, +11,5];
- tipi di ricevitore: nessuna differenza fuori dal rumore sull'esito principale; metri
  arretra − avanza +2,7 [+0,8, +4,7];
- stabile togliendo una partita alla volta e con la partita al posto delle squadre;
  4 situazioni fuori per sovrapposizione;
- EPV (controllo, circolare): −0,48 punti di probabilità di segnare, stessa direzione;
- controlli a posteriori: le giocate di prima sono più frequenti quando si esce (21%
  contro 15%), non meno; i metri si spostano su tutta la distribuzione, non nelle code.

**Tesi aggiornata (provvisoria fino alla robustezza):** uscire non concede più giocate
in avanti, le riduce e toglie in media 4 m all'attacco; palloni rubati in più solo
dentro al campo, in fascia l'uscita non cambia come finisce il possesso. Lo scambio
atteso non si vede. **Prossimo passo:** robustezza (punto 6).

**Robustezza, varianti fissate il 02/12/2026 prima di calcolarle.** Ognuna cambia una
regola sola rispetto al confronto principale; la soglia di τ_p resta 2,18 s:
- A. soglia in metri: "poteva uscire" = entro 15,8 m dal punto di ricezione;
- B. uscite già in corso (pressure/pressing entro 2 frame dal rilascio) contate come
  uscita: le situazioni con sole uscite già in corso passano da fuori a esce;
- C. le 192 miste dentro il gruppo esce;
- D. tutti i tipi di uscita: anche `recovery_press` e `counter_press`;
- E. osservato contro stimato: stessa stima, separata, sulle situazioni con ricevitore
  e difensori sotto soglia tutti osservati al rilascio e sulle altre, con la posizione
  della palla già nei confondenti; si riporta la differenza fra le due;
- F. partita al posto delle squadre: fatto con i risultati.
Esiti: palle perse, giocate in avanti, metri. Si guarda se cambia la lettura sul
totale, dentro, fascia e nella differenza fascia − dentro.

**Robustezza fatta il 02/12/2026** ([`explorations/12`](../explorations/12-robustezza.ipynb),
`scripts/robustezza.py`):
- reggono in tutte le varianti: metri negativi ovunque (da −2,9 m in D a −4,4 m in B);
  dentro conviene (palle perse da +3,9 a +5,3 punti, giocate in avanti da −5,7 a −8,1);
  fascia non si vede; differenza fascia − dentro fuori dal rumore su tutti e due gli
  esiti; osservate contro stimate: 20 differenze su 21 comprendono lo zero;
- reggono meno: "conviene" sul totale (sulle sole osservate le giocate in avanti
  arrivano a +0,3) e "conviene" con ricevitore che arretra (cade in D).

**Tesi dopo la robustezza:** uscire durante il volo toglie terreno all'attacco ovunque
(circa 4 m); solo dentro al campo ruba anche palloni e toglie giocate in avanti; in
fascia non cambia come finisce il possesso.

**Prima del repo (deciso il 02/12/2026):** due analisi aggiuntive, poi l'analisi si
congela il 05/12. Primo, gli intercetti, qui sotto. Secondo, perché in fascia uscire
non serve: esplorativa, dichiarata come analisi a posteriori. Insieme si scrivono i
limiti. Calendario: repo 6–10/12, README e figure 11–13/12, video 14–15/12, consegna 16/12.

**Intercetti, protocollo fissato il 02/12/2026 prima di calcolare.** Il confronto conta
solo i passaggi arrivati, quindi la tesi vale "quando il passaggio arriva al ricevitore".
Non sappiamo in che direzione sbaglia: se uscire provoca intercetti, il vantaggio di
uscire è sottostimato; se intercetta soprattutto chi tiene, è sopravvalutato. Il
confronto principale non cambia; questo è un controllo dichiarato.
- *Perimetro.* Passaggio non riuscito, gioco in corso prima e dopo, possesso successivo
  della squadra senza palla e non del portiere; destinatario (`player_targeted_id`)
  noto, non portiere, visibile nel tracking al rilascio.
- *"Poteva uscire".* Il punto di ricezione per un intercetto non esiste
  (`player_targeted_x_reception` è vuoto su tutti i non riusciti). Al suo posto: la
  posizione del destinatario al rilascio. τ_p e soglia (2,18 s) come nel confronto. Lo
  stesso sostituto si calcola sui passaggi riusciti, dove si misura quanto sbaglia
  rispetto al punto vero. **Se riconosce meno dell'80% delle situazioni vere, ci si
  ferma e se ne discute.**
- *Corridoio.* Canale del destinatario al passaggio (`player_targeted_channel_pass`),
  confrontato con `channel_start` sui riusciti.
- *Quota di intercetti* r = intercettati / (riusciti + intercettati), fra i passaggi con
  almeno un difensore sotto soglia secondo il sostituto: totale, dentro, fascia.
- *Esito esteso.* Palla intercettata = palla persa e nessuna giocata in avanti. Con r1 e
  r0 le quote di intercetti quando qualcuno esce e quando nessuno esce, μ e q le stime
  AIPW di palle perse e giocate in avanti in ciascun gruppo:
  palle perse = r1 − r0 + (1 − r1)μ1 − (1 − r0)μ0; giocate in avanti = (1 − r1)q1 − (1 − r0)q0.
  Chi esce negli intercetti non si vede, quindi si fa variare k = r0 / r1 (quante volte
  più spesso si intercetta quando nessuno esce) da 1/4 a 4, tenendo fissa la quota
  osservata r = π r1 + (1 − π) r0, con π la quota di "esce" fra i riusciti.
- *Incertezza.* Bootstrap per partita, 2.000 repliche, riusciti e intercetti ricampionati
  insieme.
- *Lettura.* Per totale, dentro, fascia e fascia − dentro: il valore di k da cui cambia
  la lettura (regola del punto 5). Con k = 1 la lettura non può cambiare (le differenze
  si riducono di 1 − r): conta solo quanto deve essere sbilanciato k.
- *Descrittivo, fuori dalla stima:* quanti intercetti li fa un difensore che al rilascio
  era sotto soglia.
- *Metri esclusi:* l'avanzamento parte dalla ricezione, che qui non c'è.

**Intercetti, fatto il 02/12/2026** ([`explorations/13`](../explorations/13-intercetti.ipynb),
`scripts/intercetti.py`, `scripts/intercetti_sensibilita.py`):
- perimetro: 1.411 intercetti (su 2.556 non riusciti: 404 fuori o fallo, 323 recuperati
  dall'attacco, 296 da gioco fermo, 117 raccolti dal portiere, 5 altro);
- il sostituto riconosce il 97,4% delle situazioni vere (precisione 88,8%), corridoio
  giusto nel 92,7%: si prosegue;
- quota di intercetti r: 12,8% sul totale, 14,9% dentro, 9,5% in fascia;
- lettura secondo k = r0 / r1: dentro "conviene" fino a k ≈ 1,5, "scambio" 1,6–2,6, "non
  conviene" da 2,8; totale "conviene" fino a 1,15; fascia "non si vede" fra 0,6 e 1,15;
  fascia − dentro fuori dal rumore per ogni k sulle giocate in avanti, fino a 1,4 sulle
  palle perse;
- k non si conosce. L'82% degli intercetti lo fa un difensore sotto soglia, ma ogni
  situazione ne ha almeno uno, quindi non separa i gruppi. Intercettare è anch'esso
  un'azione nel volo: contarlo come uscita (k < 1) o come tenuta (k > 1) è una scelta
  di definizione.

**Tesi dopo gli intercetti:** quando il passaggio arriva al ricevitore, uscire durante
il volo toglie terreno all'attacco ovunque (circa 4 m); solo dentro al campo ruba anche
palloni e toglie giocate in avanti; in fascia non cambia come finisce il possesso.
Contando gli intercetti, "dentro conviene" regge finché chi tiene non intercetta più di
1,5 volte chi esce. **Aperto:** stimare k dal tracking, oppure dichiararlo e passare alla fascia.

**Punto fermo (03/12/2026).** La tesi qui sopra, dopo gli intercetti, è la versione a
cui si torna se la stima di k non regge. In git è il commit `ecdc33c`. La stima di k è
un'aggiunta: script, notebook e report nuovi, nessun file esistente sovrascritto.

**Stima di k dal tracking, protocollo fissato il 03/12/2026 prima di calcolare.**
Definizione (decisa con l'utente): chi si muove verso il pallone e lo prende è uscito;
chi se lo trova addosso restando sulla linea ha tenuto. La stessa regola vale per
riusciti e intercetti, e si tara sui riusciti, dove sappiamo da SkillCorner chi esce.
- *Fine del volo:* il primo frame, oltre 2 dal rilascio, con il pallone entro 1,5 m da
  chi lo prende (ricevitore o intercettore); se non c'è, l'inizio del suo possesso. Il
  possesso di chi intercetta parte quando controlla, spesso dopo una deviazione: la sua
  posizione a quel punto conterebbe la corsa dietro al pallone vagante.
- *Punto d'arrivo:* la posizione del pallone a fine volo.
- *Difensori valutati:* quelli sotto soglia secondo il sostituto (come per r), più
  sempre chi intercetta.
- *Velocità di avvicinamento* di un difensore: di quanto si riduce la sua distanza dal
  punto d'arrivo fra 2 frame dopo il rilascio e la fine del volo, divisa per il tempo.
  Finestre sotto 0,2 s escluse e contate. Punteggio della situazione: il massimo fra i
  difensori valutati.
- *Taratura:* sui riusciti del confronto (esce contro tiene di SkillCorner), soglia di
  velocità che massimizza sensibilità + specificità − 1. **Se l'AUC del punteggio è sotto
  0,80, ci si ferma e k resta un limite dichiarato.**
- *Stima:* tutti i passaggi con un difensore sotto soglia, riusciti e intercettati,
  classificati con la stessa regola. r1 = intercetti "esce" / passaggi "esce", r0 lo
  stesso per "tiene", k = r0 / r1: totale, dentro, fascia. Bootstrap per partita, 2.000
  repliche, con la soglia ritarata in ogni replica.
- *Varianti:* (a) senza aggiungere chi intercetta quando non era sotto soglia;
  (b) fine del volo all'inizio del possesso, senza il pallone.
- *Lettura:* dove cadono k e il suo intervallo sulle letture di explorations/13.
  "Dentro conviene" regge anche con gli intercetti se tutto l'intervallo di k sta sotto
  1,52, l'ultimo valore della griglia in cui regge.
- *Limite già noto:* per chi intercetta ogni spostamento verso il pallone conta, anche
  un aggiustamento di un passo; la soglia decide cosa è "muoversi verso il pallone".

**Stima di k, fatta il 03/12/2026: stop** ([`explorations/14`](../explorations/14-stima-k.ipynb),
`scripts/stima_k.py`):
- AUC 0,73 [0,71, 0,75], sotto lo 0,80 fissato (soglia 3,0 m/s, sensibilità 74%,
  specificità 62%): **ci si ferma, k resta un limite dichiarato**. Velocità di
  avvicinamento da sola: in molte situazioni "tiene" un difensore accorcia lo stesso;
- solo come indicazione: k ≈ 1,4 [1,2, 1,6] sul totale, dentro e in fascia, e nelle due
  varianti (1,57 in (a), 1,39 in (b)). Il 52% degli intercetti cade fra gli "esce", contro
  il 63% dei riusciti;
- contatto dal pallone trovato nel 49% degli intercetti e nel 71% dei riusciti.

**Si torna al punto fermo.** La tesi resta quella dopo gli intercetti. Nel README:
"dentro conviene" regge fino a k ≈ 1,5; una stima esplorativa indica k ≈ 1,4, vicino al
limite, con una regola che non supera il controllo fissato. **Prossimo passo:** perché in
fascia uscire non serve (esplorativa), poi i limiti scritti e il congelamento il 05/12.

**Metrica "occasioni di uscita" (versione B, decisa con l'utente il 03/12/2026).** Per
ogni `player_possession` che parte da una ricezione: c'era un'occasione di uscita (un
difensore poteva arrivare sul ricevitore)? Qualcuno è uscito? In che tipo di situazione?
Accanto il valore medio dell'uscita in quel tipo, dai risultati. Per squadra: occasioni,
quota di uscite dentro e in fascia, con l'intervallo. Una descrizione, non un voto; niente
classifiche di giocatori. Primo controllo: se le squadre si distinguono. Si costruisce
nel repo pubblico come funzione del pacchetto.

*Primo controllo, fatto il 03/12/2026* (`scripts/occasioni.py` → `reports/occasioni_possessi.csv`,
`reports/occasioni_squadre.csv`):
- 11.322 possessi da ricezione, 8.575 occasioni (76%), circa 214 per squadra e partita;
- la lega esce il 31,5% [29,0, 34,1] delle volte dentro e il 39,5% [37,2, 41,7] in fascia:
  −8,0 punti [−10,6, −5,7], stessa direzione per 12 squadre su 13. Non dipende dalla
  distanza del difensore (τ mediano 1,66 dentro, 1,72 in fascia; differenza in tutte le
  fasce di τ). Con un solo difensore sotto soglia: 31% dentro, 46% in fascia;
- fra squadre la quota di uscite varia di circa 5 punti oltre il caso (stima grezza: con
  2–3 partite il bootstrap per squadra stringe troppo). Valori per squadra indicativi.
- Lettura: le squadre escono di più dove l'analisi non trova vantaggio. Descrizione, non
  voto: tenere dentro può proteggere da rischi oltre i 5 s che gli esiti non vedono.

*Specifica, decisa con l'utente il 03/12/2026: "Exit Opportunities".* Colonne aggiunte
alle righe `player_possession` del file degli eventi SkillCorner, stessa chiave
(`match_id`, `event_id`), nomi nel loro stile:
- `exit_opportunity`: vero se alla ricezione almeno un difensore poteva arrivare sul
  ricevitore (τ_p < 2,18 s);
- `n_defenders_in_time`: quanti difensori potevano arrivare;
- `fastest_defender_arrival_time`: τ_p del più rapido, in secondi;
- `exit_choice`: `exit` / `hold` / `mixed` / `other`, vuoto senza occasione;
- `exit_context`: `central` / `wide`.
Per squadra: occasioni per partita, quota di uscite `central` e `wide`, differenza fra le
due. Il valore medio dell'uscita per contesto resta fuori dal file degli eventi: è una
stima sulla lega, va in una tabella a parte e nel README, con i limiti (dal 03/12: con la
soglia relativa al pallone il valore in fascia cambierebbe, limite 13). È il primo pezzo
del repo: una funzione che, data una partita SkillCorner, restituisce i possessi con
queste colonne.

**Perché in fascia uscire non serve: ipotesi scritte il 03/12/2026 prima di guardare.**
Analisi esplorativa e a posteriori (il risultato è già noto): può suggerire una
spiegazione, non dimostrarla. Per ogni misura, la differenza esce − tiene dentro, in
fascia e fascia − dentro, con lo stesso stimatore e lo stesso bootstrap per partita.
- H1, l'uscita arriva meno vicino: in fascia chi esce è più lontano dal ricevitore alla
  ricezione, o parte più tardi nel volo (solo gruppo esce, dentro contro fascia);
- H2, una via di fuga all'indietro: in fascia l'uscita sposta le giocate verso indietro o
  di lato invece che verso la palla persa;
- H3, il gioco di prima: in fascia l'uscita fa giocare di prima più che dentro;
- H4, le opzioni di passaggio: dentro l'uscita toglie opzioni al ricevitore, in fascia no
  (`n_passing_options_at_start`, misurata dopo la scelta: descrive, non spiega da sola);
- H5, il pallone torna dentro: in fascia, dopo un'uscita, il passaggio successivo va più
  spesso verso il centro.

**Fascia, fatto il 03/12/2026** ([`explorations/15`](../explorations/15-fascia.ipynb),
`scripts/fascia.py`), differenze esce − tiene salvo H1:
- H1 no: chi esce arriva a 5,7 m dal ricevitore dentro e 5,8 m in fascia, parte dopo 0,8
  e 0,9 s. L'uscita è la stessa;
- H2 no per la fascia: indietro o di lato +2,8 punti [+0,1, +5,9] dentro, −0,0 in fascia;
- H3 in parte: gioco di prima +5,0 dentro, +9,2 [+6,5, +11,6] in fascia, differenza +4,2
  [−0,0, +8,2], al limite; durata del possesso −0,65 e −0,74 s, uguale;
- H4 no: con l'uscita le opzioni salgono un po' (+0,17 e +0,13), uguali;
- H5 al contrario: in fascia il passaggio successivo va *meno* verso il centro (−7,0
  [−10,5, −3,3]; dentro +0,7), differenza −7,8 [−13,5, −1,7].

Spiegazione compatibile, non dimostrata: in fascia l'uscita fa giocare di prima con un
compagno sulla stessa fascia; il ricevitore perde l'opzione centrale, non il pallone. Una
differenza su 8 fuori dal rumore potrebbe essere caso: nel README come ipotesi, con i due
numeri.

**Limiti, lista unica (03/12/2026).** In ordine di peso. I primi sei vanno nel README
(circa 150 parole in inglese), gli altri nella documentazione del repo.
1. *Confronto osservazionale.* AIPW corregge per ciò che misuriamo: posizione, distanze e
   tempi dei difensori, movimento del ricevitore, passaggio, fase, punteggio, squadre.
   Istruzioni, stanchezza, qualità dei singoli e copertura alle spalle restano fuori. Si
   parla di differenze a parità di situazione misurata, non di effetto garantito.
2. *Solo passaggi arrivati.* Il 12,8% dei passaggi in cui qualcuno poteva uscire viene
   intercettato. "Dentro conviene" regge finché chi tiene non intercetta più di ~1,5 volte
   chi esce; una stima esplorativa dal tracking dà ~1,4, con una regola che non supera il
   controllo fissato (AUC 0,73, serviva 0,80).
3. *Esiti a breve.* Gli esiti si chiudono con il possesso del ricevitore (i metri entro 5 s).
   Un costo che arriva dopo, come essere saltati e subire un tiro, non si vede. L'EPV va
   nella stessa direzione ma è circolare.
4. *L'uscita sono gli eventi SkillCorner.* Pressure e pressing sono loro definizioni,
   derivate da modelli; il margine di 2 frame decide cosa è "già in corso". Il 37% delle
   occasioni (uscite già in corso, rincorse e contropressioni, uscite di difensori lontani,
   miste) è fuori dal confronto: la tesi riguarda l'uscita che parte durante il volo
   contro nessuna uscita.
5. *Poco campione, un campionato.* 20 partite di A-League 2024/25, squadre con 1–7
   partite. Si vedono effetti di ~3 punti sul totale, 5–6 in un tipo, ~9 fra due tipi:
   "non si vede" vuol dire sotto queste soglie. Intervalli un po' ottimisti (copertura del
   bootstrap 93,5% invece di 95%).
6. *Tracking da broadcast.* Fuori inquadratura le posizioni sono stimate. Fra i difensori
   sotto soglia è osservato il 90–91%; le stime su situazioni osservate e stimate non si
   distinguono (20 differenze su 21 nel rumore).

Nella documentazione del repo:
7. Soglia di τ_p (2,18 s) e parametri del modello di arrivo (α = 1, V_max = 10 m/s, da
   Narizuka): la variante con la soglia in metri dà le stesse letture.
8. Le parti meno solide: "conviene" sul totale (sulle sole situazioni osservate
   l'intervallo delle giocate in avanti tocca lo zero) e con il ricevitore che arretra
   (cade nella variante D).
9. Fascia: la spiegazione è un'ipotesi a posteriori (una differenza su 8 fuori dal rumore).
10. Metrica delle occasioni: per squadra è una descrizione con 1–7 partite, non un voto.
11. Orientamento del corpo non disponibile (body pose solo su 2 partite).
12. Partita 1899585: manca un gol negli eventi, punteggio sbagliato per una parte della partita.
13. Soglia relativa al pallone (variante G, a posteriori, sotto): con τ_p − volo < 0,67 s al
    posto di τ_p < 2,18 s cambia un quarto delle situazioni. Il nucleo regge; la fascia
    passa da "non si vede" a "non conviene" (giocate in avanti +3,3, limite inferiore
    +0,02). Per questo la tesi sulla fascia dice solo che uscire non ruba palloni e non
    toglie giocate in avanti.

**Analisi congelata il 03/12/2026**, due giorni prima del previsto. Da qui niente analisi
nuove: il pacchetto deve riprodurre questi numeri, README e video li raccontano. La
specifica della metrica (nomi delle colonne, definizioni in inglese) si fissa nel repo.
**Prossimo passo:** il repo pubblico.

**Eccezione al congelamento: variante G, a posteriori (03/12/2026).** Domanda emersa
studiando τ_p: la soglia di 2,18 s è fissa, non dipende dalla durata del volo. Con un volo
di 0,7 s entra un difensore che arriverebbe ~1,5 s dopo il pallone, con un volo di 1,7 s
solo se arriva entro ~0,5 s. Fissata prima di calcolarla:
- G. "poteva uscire" = τ_p − volo < 90° percentile di τ_p − volo fra le uscite
  pressure/pressing partite entro la ricezione (le stesse che fissano i 2,18 s): lo stesso
  margine dopo l'arrivo del pallone per voli corti e lunghi. Il resto come nel confronto
  principale.
- Lettura come per le altre varianti: se cambia la lettura su totale, dentro, fascia e
  fascia − dentro, per palle perse, giocate in avanti e metri.
- La definizione principale resta la soglia fissa, decisa prima dei risultati. Se le
  letture reggono: una riga nel limite 7. Se cambiano: un limite nuovo che dice quale
  lettura dipende dalla soglia.
- Perché non τ_p < volo: solo il 18% delle uscite reali nel volo arriverebbe prima del
  pallone (mediana 0,31 s dopo, 90° percentile 0,67 s). La domanda è arrivare sul
  ricevitore mentre ha la palla (la tiene in mediana 1,1 s dopo la ricezione), non
  anticipare.
- `scripts/soglia_relativa.py` → `reports/robustezza_soglia_relativa.csv`, in un file a
  parte per non toccare i numeri congelati di `reports/robustezza.csv`.

**Variante G fatta il 03/12/2026.** Soglia relativa 0,668 s. Il confronto passa da 5.383 a
5.450 situazioni, 4.144 in comune: escono 1.239 passaggi brevi (volo mediano 1,1 s),
entrano 1.306 passaggi lunghi (volo mediano 2,1 s); nessuna situazione cambia gruppo.
Esce 1.954, tiene 3.473. Base → G, in punti (metri in m):
- reggono: metri −4,5 [−5,4, −3,6] sul totale, −4,6 dentro, −4,4 in fascia; dentro
  conviene, palle perse +4,2 [+1,8, +5,9], giocate in avanti −8,9 [−11,5, −6,2] (base −6,5);
  totale conviene (giocate in avanti −3,2 [−5,3, −1,1]); differenza fascia − dentro fuori
  dal rumore su tutti e due gli esiti (palle perse −6,4, giocate in avanti +12,2);
  ricevitore che arretra conviene, fermo e avanza non si vede;
- cambia: **fascia da "non si vede" a "non conviene"**, giocate in avanti +3,3
  [+0,02, +6,5] (base +1,7 [−0,8, +4,3]); palle perse −2,2 [−6,3, +1,6]. Stessa direzione
  della base, intervallo che sfiora lo zero.
Lettura: il nucleo regge con un quarto delle situazioni diverse. La lettura in fascia
dipende dalla soglia: con quella fissa uscire non cambia come finisce il possesso, con
quella relativa al pallone concede qualche giocata in avanti in più, al limite del rumore.
In tutte e due, in fascia uscire non ruba palloni e non toglie giocate in avanti.
Notebook: [`explorations/16`](../explorations/16-soglia-relativa.ipynb).

**Tesi finale (03/12/2026, dopo la variante G, frase decisa con l'utente):** quando il
passaggio arriva al ricevitore, uscire durante il volo toglie all'attacco circa 4 metri,
ovunque. Solo dentro al campo ruba anche palloni e toglie giocate in avanti; in fascia
uscire non ruba palloni e non toglie giocate in avanti. Cambia solo la frase sulla fascia,
che ora dice ciò che vale con tutte e due le soglie. I numeri restano quelli della soglia
fissa.

Quanto segue è la storia della scelta, lasciata come traccia.

---

**Bloccato da [00](00-capire-i-dati.md).** Scegliere la domanda prima di sapere
cosa i dati reggono è il modo più comune di sprecare mesi.

## La scelta del track

| | Research | Analyst |
|---|---|---|
| Premia | metodo, domanda ben posta | tool usabile da uno staff tecnico |
| Deliverable 2026 | ~10 file, `submission.ipynb` + `src/` | pipeline ELT + app (43 file) |
| Rischio | domanda già esplorata da altri | tanta ingegneria, poca idea |
| Copre | ciò che `xgoals_project/` già mostra | il lato Data Engineering, meno rappresentato |

Nota per la 2027: è annunciata con *"due sport, due competizioni regionali, due
finali"*. La struttura dei track potrebbe cambiare — verificare all'annuncio.

**Aggiornamento del 04/10/2026: nell'edizione 2.0 i track non ci sono più**, e il
tema per il calcio è *Defensive Positioning*. La tabella qui sopra resta come
traccia. Dettagli e fonte in [`notes/challenge.md`](../notes/challenge.md).

## Il vincolo che stringe di più

**Max 2 figure** (o 2 tabelle, o 1+1) e **500 parole** di abstract.

Questo non è un vincolo di impaginazione, è un vincolo sul *tipo* di risultato.
Una domanda che ha bisogno di sei pannelli per essere capita non è presentabile.
Va usato come filtro fin dall'inizio: **se non riesci a immaginare la figura
finale, la domanda non è pronta.**

## Criteri per una buona domanda

1. **Regge su 20 partite?** Se la risposta richiede potenza statistica che non
   hai, la domanda è sbagliata a prescindere da quanto è interessante.
2. **Sfrutta il tracking?** Se si risponde con dati evento, il tracking non
   serviva — e i giudici lo noteranno.
3. **Sopravvive all'estrapolazione?** Vedi 00. Una domanda che dipende da
   traiettorie precise lontano dalla palla poggia su dati inventati.
4. **Sta in una figura?**
5. **È già stata presentata?** Leggere gli abstract dei finalisti 2026 e delle
   submission dell'edizione 1.0 prima di innamorarsi di un'idea.

## Cosa è già stato fatto (edizione 2026)

Da non rifare, e da usare come calibrazione del livello atteso:

- **Simulated annealing per il posizionamento difensivo** (Amar Shah, vincitore) —
  ottimizzazione di superfici arbitrarie senza dati di training
- **Positional scouting** (Hadi Sotudeh) — griglia 5×5 relativa ai compagni,
  position map per fase, nearest neighbour con distanza di Hellinger
- **Off-ball run decision making** (Zach Cochran)
- **Worst-case scenario running demands** (Emaly Vatne)
- **Dynamic Skills Finder** (Oscar Bartolome Pato, Analyst)
- **SkPy Analytics Platform** (Antoine Verdon, Analyst)

## Piste da valutare

Per ognuna: quale dato serve, quale limite la minaccia, che figura produce.

### A — Robustezza di `τ_opp` all'estrapolazione

**Da:** [`notes/letteratura/pressione-tempo-arrivo.md`](../notes/letteratura/pressione-tempo-arrivo.md)

Narizuka et al. misurano la pressione sul portatore come tempo minimo di arrivo
dell'avversario più vicino, su 306 partite di tracking pulito a 25 fps da
telecamere fisse. Non si chiedono cosa succeda alla misura quando le posizioni
sono ricostruite — che è la condizione di chiunque usi dati broadcast.

*La domanda:* quanto è robusto `τ_opp` all'estrapolazione?

- quante volte l'avversario **più vicino** al portatore è estrapolato invece che
  osservato (il tasso medio non basta: conta proprio quel giocatore lì)
- di quanto si sposta `τ_opp` ricalcolandolo sulle sole posizioni osservate
- se le relazioni del paper (pressione → avanzamento, pressione → perdita di
  palla) sopravvivono restringendosi ai possessi interamente osservati
- se l'errore è casuale o **sistematico**: l'estrapolazione sottostima o
  sovrastima la pressione?

| | |
|---|---|
| **Dato che serve** | tracking + `player_possession`, `is_detected`, velocità derivate |
| **Cosa la minaccia** | velocità a 10 fps invece di 25: stime rumorose, e il rumore entra nel modello del moto |
| **Perché regge** | dipende dai giocatori *vicini* alla palla, dove siamo all'87% osservato |
| **Figura** | una: `τ_opp` osservato contro `τ_opp` estrapolato, o lo scostamento in distribuzione |
| **Validazione gratis** | confronto con `time_to_impact` di SkillCorner |

Corrisponde alla direzione 5 («Qualità dei dati broadcast») delle Research
Directions, ma con un oggetto preciso invece che generico: non "le metriche
difensive" in astratto, ma **una misura pubblicata, interpretabile e già
validata altrove**, usata come banco di prova.

È anche l'unica pista che trasforma il limite principale dei nostri dati da
problema in oggetto di studio. Le altre lo subiscono.

#### Dopo la replica (30/09/2026)

`τ_opp` è calcolato su 17.674 possessi delle 20 partite
([`reports/tau_opp.md`](../reports/tau_opp.md),
[`explorations/03`](../explorations/03-calcolo-tau-opp.ipynb)). Come domanda a
sé, la pista A si è ristretta:

- **l'avversario decisivo è estrapolato solo nel 3,3% dei possessi** (573), e
  più spesso dove la pressione è bassa: 2,6% nel quartile più pressato, 5,0% nel
  meno pressato. La telecamera segue la pressione. Buona notizia per chi usa la
  misura, poca sostanza per una submission. La scheda si aspettava circa il 13%:
  la differenza è da capire;
- **"ricalcolare sulle sole posizioni osservate" è mal posto**: togliere un
  avversario può solo alzare τ, quindi lo scostamento è positivo per costruzione.
  E la posizione vera dell'estrapolato non la conosciamo. Serve un altro disegno,
  per esempio il salto di posizione quando un giocatore rientra in inquadratura;
- **pressione → perdita è debole e non monotona** già su tutti i dati (ρ = −0,05
  nei possession play). Chiedersi se "sopravvive" sugli osservati non ha senso
  finché non si capisce perché non si replica;
- **la velocità pesa quanto l'estrapolazione, forse di più**: nel possesso
  d'esempio sposta τ di circa 0,1 s e cambia l'avversario decisivo. Le velocità
  vengono da differenze a 10 fps, con picchi fino a 13,9 m/s;
- **il confronto con `time_to_impact` (ρ = −0,86) non è ancora una validazione
  esterna**: se anche il loro modello è un tempo di arrivo, le due misure non
  sono indipendenti. Da verificare nel glossario SkillCorner.

Conclusione: A resta come passo e validazione della B (vedi «A o B?» sotto), non
come domanda autonoma.


### B — «Esce o tiene?»: la scelta del difensore

**Da:** [`notes/letteratura/`](../notes/letteratura/README.md) e
[`explorations/02-body-pose.ipynb`](../explorations/02-body-pose.ipynb)

Quasi tutta la letteratura difensiva misura lo **stato** (pressione, spazio,
forma) o l'**esito** (valore concesso). La scelta è toccata solo dal ghosting —
Groom et al. sui corner, Yurko et al. nel football americano — che però chiede
*"quanto è diverso da un difensore medio?"*, non *"ha scelto bene fra le opzioni
che aveva?"*.

*La domanda:* quando un difensore esce sul portatore e quando tiene la
posizione, e la scelta era quella giusta? Si confronta l'esito atteso delle due
alternative, cioè il framing di VAEP applicato alla difesa.

#### Cosa esiste già (ricerca del 26/09/2026)

**Il "tipo di difensore" da solo non è una novità.** I provider lo fanno già:

| Chi | Cosa fa | Cosa non fa |
|---|---|---|
| **Hudl StatsBomb — [DefR](https://www.hudl.com/blog/defensive-responsibility-defr-statsbomb)** | per ogni azione avversaria stima quale difensore avrebbe dovuto intervenire; 4 archetipi da proattività × soppressione (Upamecano proattivo ed efficace, Rouault proattivo ma permissivo, Rüdiger passivo e permissivo, Delprato passivo ma efficace) | solo dati evento, metodo non pubblicato, nessuna valutazione della singola scelta. *Correzione dell'11/10/2026: la responsabilità è consegnata per evento (Events API v10), non solo per stagione; vedi [`notes/vendor-difesa.md`](../notes/vendor-difesa.md)* |
| **SkillCorner** | tassonomia degli ingaggi con *Jockeying / Holding Ground* distinto dalla pressione; profili dei centrali (stepping forward, covering space in behind, recovery runs) | profili come **frequenze in z-score**: dicono quanto spesso esce, non se ha fatto bene |
| **Opta Vision** | Pressure Intensity sui 3 difensori più vicini, corse difensive senza palla | misura la pressione, non la scelta |

**Il lavoro accademico più vicino è exPressV2** (Lee et al., MLSA 2025,
[scheda](../notes/letteratura/pressing-exPressV2.md)): 36 partite, GRU + GAT,
probabilità di recupero palla e merito individuale. Ma **seleziona sull'azione**
— analizza solo i momenti in cui il pressing c'è già — quindi non può dire nulla
sulla scelta di non pressare. È esattamente lo spazio della pista B.

Metodologicamente utile anche *Tackling Causality* (football americano, Sloan):
tratta l'azione del difensore come un **trattamento** e ne stima l'effetto con
stimatori *doubly robust*. Per "esce o tiene" è l'impostazione più solida, e
17.445 eventi sono il campione che le serve.

#### La riformulazione: decisione contro esecuzione

DefR dice che Rouault è *proattivo ma permissivo*, ma non perché. Può uscire nei
momenti sbagliati — problema di **decisione** — oppure uscire nei momenti giusti
e perdere il duello — problema di **esecuzione**. **Separare le due cose è il
contributo che manca**, e nessun provider lo offre.

#### Il disegno: selezionare sulla situazione, non sull'azione

1. **La situazione**: momenti in cui un difensore *avrebbe potuto* uscire, per
   esempio perché il **suo** tempo di arrivo sul portatore τ_p era sotto una
   soglia. Non basta `τ_opp`, che è il minimo sugli avversari e dice solo chi
   arriva primo: serve il τ di ogni difensore (`lib.pressione.tempi_arrivo`).
2. **Il trattamento**: è uscito (`pressure`, `pressing`) oppure ha tenuto.
3. **L'esito**: recupero, interruzione, pericolo ridotto, oppure battuto.
4. **Il confronto**: effetto dell'uscita a parità di situazione, con
   aggiustamento per ciò che rende una situazione più adatta a uscire.

**Il gruppo "tiene" potrebbe essere già etichettato.** Il sottotipo `other` degli
`on_ball_engagement` (3.251 eventi su 20 partite) ha il profilo atteso
dall'*Holding Ground*: è il più lento (velocità mediana 10,3 contro 14,0 di
`pressure`), quello in cui il difensore si muove meno (2,7 m contro 5,7), il più
breve (1,1 s), e parte già più vicino al portatore. **È una compatibilità, non
una conferma**: la documentazione non dice cosa ci sia dentro `other`.
*Correzione del 14/10/2026: lo dice, nella specifica dei dynamic events (p. 21–22).
`other` è il difensore che non mette pressione diretta: resta in posizione mentre
l'attaccante lo punta, lo accompagna restando goal-side, oppure è in un duello
conteso dopo un cambio di possesso. Nel perimetro della verifica copre il 4% del
gruppo "tiene", vedi [`explorations/06`](../explorations/06-esce-o-tiene-verifica.ipynb).*

Resta un problema di selezione: quando il difensore non entra in contatto con il
portatore non nasce nessun evento. Il gruppo "tiene" va quindi costruito anche
dal tracking, non solo dagli eventi.

**Due livelli, con campioni diversi.** È la parte che rende la pista praticabile:

| | Livello 1 — la scelta | Livello 2 — l'intenzione |
|---|---|---|
| Dati | `on_ball_engagement` + tracking + esito | + body pose (orientamento del busto) |
| Campione | **17.445 eventi su 20 partite** | **1.961 eventi su 2 partite** |
| Cosa regge | modello statistico, con split per partita | dimostrazione di metodo |

Il primo livello sta in piedi da solo: se il pose si rivelasse inutilizzabile,
non trascina giù il resto.

| | |
|---|---|
| **Dato che serve** | `on_ball_engagement` (sottotipo, `frame_start`/`frame_end`), tracking, esiti (`end_type`, `pressing_chain_end_type`) |
| **Cosa la minaccia** | costruire il gruppo "tiene" senza selezionarlo sull'esito; il 60% delle catene di pressing ha esito vuoto (948 su 1.567), da chiarire prima di usarlo come etichetta. *Chiarito il 14/10/2026: vuoto vuol dire che la squadra in possesso ha tenuto palla senza interruzioni (specifica, p. 87)* |
| **Perché regge** | gli ingaggi sono ravvicinati per definizione, quindi cadono dove tracking (87%) e pose (77%) funzionano meglio |
| **Figura** | una: esito atteso uscita vs mantenimento, o la mappa delle scelte |

**Il body pose è un'assenza verificata nella letteratura**, non solo poco usato:
su 281 pagine e 13 paper, "body pose" compare zero volte e "body orientation"
due, **entrambe come cosa che gli autori dichiarano di non aver usato** —
Bischofberger nei lavori futuri, Narizuka nei limiti. E SkillCorner spedisce già
un esempio di orientamento delle spalle in `src/features/pose_orientation.py`.

### Revisione del 04/10/2026: prima `time_to_impact`, poi il pose

**Da:** [`explorations/03`](../explorations/03-calcolo-tau-opp.ipynb) §10,
[`explorations/04`](../explorations/04-pressing-intensity-unravel.ipynb),
[`notes/metriche-disponibili.md`](../notes/metriche-disponibili.md).

Tre misure della stessa famiglia sono ora sul tavolo: τ_opp (nostro, aperto),
`time_to_impact` (SkillCorner, chiuso, 5 classi) e il tempo di intercetto della
Pressing Intensity (unravelsports). Prima di costruire altro sopra τ_opp va
deciso se serve calcolarlo, o se la misura SkillCorner basta.

**Che cosa può sostituire `time_to_impact`, e che cosa no.** Nel piano τ_opp ha
due ruoli:

| Ruolo | Dove | `time_to_impact` lo sostituisce? |
|---|---|---|
| pressione sul portatore a inizio e fine possesso | replica di Narizuka | **da verificare**: è il test qui sotto |
| tempo di ogni difensore sul portatore (τ_p) | pista B, passo 2 | **no, per costruzione**: una classe per possesso, senza il difensore |

Per questo **la pista B è sospesa**, non abbandonata: richiede τ_p, che solo il
calcolo nostro fornisce. Si riprende, o si chiude, dopo il test e la scelta della
tesi.

#### Il test di equivalenza (protocollo fissato prima dei risultati)

*"Equivalente"* vuol dire: `time_to_impact` può sostituire τ_opp **come pressione
sul portatore a inizio e fine possesso**. Le definizioni sono quelle di
[`scripts/report_tau.py`](../scripts/report_tau.py), così il confronto è alla
pari: progressione, zone, perdita di palla, esclusione dei portieri. Tutti i
confronti usano **gli stessi possessi**, cioè quelli dove esistono entrambe le
misure.

1. **Pressione → avanzamento** (paper, Fig. 6): Spearman di ciascuna misura con la
   progressione, nel complesso e nelle tre zone di campo.
2. **Pressione → perdita** (paper, Fig. 7a): Spearman di ciascuna misura con la
   perdita, separando possession play e direct play.
3. **Informazione aggiuntiva, nei due sensi**: dentro ogni classe di
   `time_to_impact`, τ_opp è ancora associato all'esito? E dentro ogni quintile di
   τ_opp, lo è ancora `time_to_impact`? Si riporta ρ per strato e la media pesata
   per numerosità.
4. **Copertura**: quanti possessi perde chi usa solo `time_to_impact`, e di che
   tipo.

Criterio di uscita: i quattro confronti sono calcolati e riportati in
`reports/equivalenza_tti.md`, prodotto da `scripts/equivalenza_tti.py`.
Nessuna soglia sul risultato; l'interpretazione si fa insieme.

**Numeri del 04/10/2026** ([`reports/equivalenza_tti.md`](../reports/equivalenza_tti.md)),
interpretazione ancora da fare:

| Esito | ρ τ_opp | ρ `time_to_impact` | τ_opp dentro le classi tti | tti dentro i quintili τ_opp |
|---|---|---|---|---|
| avanzamento (N = 12.804) | 0,277 | −0,154 | 0,294 | **+0,142** |
| perdita, possession play (N = 10.229) | −0,056 | 0,152 | **+0,103** | 0,165 |
| perdita, direct play (N = 2.666) | −0,066 | 0,146 | **+0,072** | 0,155 |

- Nessuna delle due misure domina: τ_opp è più legata all'avanzamento,
  `time_to_impact` alla perdita (dal 4,5% al 18,4% fra la classe 1 e la 5).
- **Due inversioni di segno** negli strati, in grassetto: a parità di τ_opp, più
  pressione SkillCorner va con più avanzamento; a parità di classe SkillCorner, più
  tempo τ_opp va con più perdite. Prima di leggerle come effetti veri va escluso
  un confondente: zona di campo e lunghezza del passaggio sono i primi candidati.
- Usando solo `time_to_impact` si perdono 1.521 possessi all'inizio, il 78% dei
  quali direct play (il 26,9% di tutti i direct play).

#### Dopo il test: una tesi con il pose e le metriche SkillCorner

Vincoli noti in anticipo:

- **Il body pose copre 2 partite**, 45,7% utilizzabile
  ([`explorations/02`](../explorations/02-body-pose.ipynb)). In locale c'è solo la
  `1925299`; la `1996435` va scaricata. Una tesi sul pose è una **dimostrazione
  di metodo**, non un risultato statistico.
- **Le metriche SkillCorner possono fare da esito o da contesto**: pressione,
  `reception_difficulty`, `forward_momentum`, `xloss`, EPV. Il pose aggiunge ciò
  che nessuna di queste contiene: l'orientamento del corpo.

Candidate, da scegliere dopo il test:

- l'orientamento di **chi riceve**, prima della ricezione, rispetto alla
  difficoltà e all'esito del possesso;
- l'orientamento del **difensore** all'ingaggio rispetto all'esito: è il livello 2
  della pista B, che però senza il livello 1 resta senza la parte statistica.

Il risultato del test decide quale misura di pressione entra come contesto.

**Aggiornamento del 04/10/2026.** La scelta della pista si è spostata su una
mappa wayfinder su GitHub,
[Analytics Cup: scegliere la pista per la 2.0](https://github.com/lollokomotiv/sport_code_repo/issues/1),
che parte dal tema *Defensive Positioning* ([`notes/challenge.md`](../notes/challenge.md))
e non più solo dalle candidate qui sopra. Le decisioni stanno nelle schede della
mappa; questo piano tornerà a contenere la pista scelta.

### A o B?

*L'ordine di lavoro di questa sezione è superato dalla revisione del 04/10/2026
qui sopra. Resta come traccia del ragionamento.*

**Non sono più alternative.** Il disegno della pista B usa `τ_opp` per definire
le situazioni in cui un difensore poteva uscire: la pista A diventa un pezzo
della B, e la robustezza all'estrapolazione ne diventa la validazione.

L'ordine di lavoro che ne segue:

1. ~~**`τ_opp` sui nostri dati** (replica di Narizuka)~~ — fatto il 30/09/2026,
   vedi «Dopo la replica» nella pista A
2. ~~**τ per difensore e sensibilità alle velocità**~~: quanto cambia τ_p con
   velocità azzerate o disturbate, e quanto spesso cambia *chi* arriva primo. Nel
   possesso d'esempio tre avversari arrivano entro 0,1 s l'uno dall'altro: se
   l'identità del difensore "che poteva uscire" dipende da errori di quell'ordine,
   il gruppo di trattamento è instabile. Va misurato prima di costruirlo — fatto il
   14/10/2026 in [`explorations/06`](../explorations/06-esce-o-tiene-verifica.ipynb):
   l'insieme dei difensori sotto soglia regge anche a velocità azzerate, il
   difensore più rapido no (cambia nel 22% delle situazioni)
3. ~~**Che cosa c'è dentro `other`**~~ — risolto dalla specifica (p. 21–22): non è
   il gruppo "tiene", ne è il sottoinsieme in cui il difensore contiene il portatore
4. ~~**Che cosa significa l'esito vuoto** delle catene di pressing~~ — possesso
   mantenuto senza interruzioni (specifica, p. 87)
5. **Il confronto uscita / mantenimento** a parità di situazione
6. **Robustezza**: lo stesso confronto ristretto alle situazioni interamente
   osservate. Dal 3,3% misurato sulla replica ci si aspetta una verifica breve,
   perché gli ingaggi cadono vicino al portatore
7. **Il body pose**, solo dopo, come dimostrazione di metodo sulle 2 partite

Nota per ogni join fra eventi e tracking: le coordinate degli eventi sono quelle
del tracking ruotate di 180° quando **la squadra del giocatore della riga**
attacca `right_to_left`. Per gli `on_ball_engagement` è la squadra che difende,
non quella in possesso
([`notes/dati/dynamic-events.md`](../notes/dati/dynamic-events.md), corretto il
30/11/2026).

### Sul metodo: interpretabile per scelta, non per necessità

Finora questo piano diceva che con 20 partite una GNN non è praticabile.
**exPressV2 lo smentisce**: 36 partite, una GRU + GAT, risultati utilizzabili.

La stessa tabella però mostra che la rete guadagna **0,013 di AUC** su una
regressione logistica con le stesse feature (0,731 contro 0,718), senza
intervalli di confidenza e con 6 partite di test. Su questo volume un modello
lineare ottiene quasi tutto il segnale.

Quindi la ragione per gli approcci interpretabili non è che le alternative siano
impossibili: è che **non guadagnano abbastanza da giustificare la perdita di
interpretabilità**, davanti a una giuria che chiederà come è calcolato ogni
numero.
