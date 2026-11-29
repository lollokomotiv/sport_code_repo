# Guida all'etichettatura

Regole per etichettare i tocchi con `strumenti/etichette.html`. È il riferimento per
tutte le etichette del progetto: chi etichetta segue queste regole, così le etichette di
persone diverse si confrontano e si sommano. Le misure del progetto si fanno contro di
esse.

Regole del 2026-11-23 (issue #17). Una regola che cambia si aggiorna qui, con la data.
`strumenti/guida-etichette.html` è la versione impaginata per chi etichetta, con gli
stessi contenuti: se cambia una delle due, va cambiata anche l'altra.

## Preparazione

Servono `etichette.html` e il video della partita sullo stesso computer, Chrome o
Safari, una tastiera. Il video viene aperto da disco e non viene caricato da nessuna parte.

1. Aprire `etichette.html` con Chrome o Safari.
2. **Scegli video…** → file della partita. Se esiste un lavoro salvato per quel video,
   la pagina chiede se riprenderlo.
3. **Partita**: nome della partita, poi Invio.
4. **Inquadratura**: "dietro il fondo" con la camera dietro una linea di fondo,
   "laterale" con la camera di fianco al campo. **fps**: valore predefinito.
5. Video verticale: lo zoom sulla fascia del campo si attiva da solo; i cursori
   **alto** e **basso** sotto il video spostano la fascia.

In alto a destra: **tasti attivi** quando la pagina riceve i tasti, **tasti fermi**
quando il cursore è in un campo di testo (`Esc` lo libera).

## Lati

Blu: metà vicina alla camera. Arancio: metà lontana. Con l'inquadratura laterale,
sinistra e destra. Il colore indica la metà campo, non la squadra: le squadre cambiano
campo a ogni set, e a inizio set la pagina chiede in quale metà gioca la nostra squadra.

Il lato di ogni tocco viene ricavato dalla sequenza e compare come colore subito dopo il
tasto. Se è sbagliato si corregge con `L`, prima del tocco successivo.

## Sequenza di uno scambio

Un tasto per ogni tocco, di entrambe le squadre, nell'istante del contatto con la
palla. Punteggio e battitore sono calcolati dalla pagina.

1. **Prima battuta del set**: `1` sul colpo. La pagina chiede la metà della nostra
   squadra e la metà che batte: V vicina, L lontana (S sinistra, D destra con
   l'inquadratura laterale). Per le battute successive batte la metà che ha vinto lo
   scambio precedente.
2. **Tocchi**: tasto del tipo, sul contatto, non sull'atterraggio della palla.
3. **Palla morta**: `Z` vince la metà blu, `X` vince l'arancio.
4. **Set successivo**: a set chiuso compare "set finito"; prima del primo tocco del set
   nuovo, `N`.

Scambi lunghi: casella **pausa a ogni tocco**, velocità 0,5× con `[`, fotogramma per
fotogramma con `,` e `.`.

## Tasti

| Tasto | Azione |
|---|---|
| `1` | battuta |
| `2` | ricezione |
| `3` | alzata |
| `4` | attacco |
| `5` | muro |
| `6` | difesa |
| `7` | free ball |
| `L` | inverte il lato dell'ultimo tocco |
| `Z` / `X` | fine scambio: vince la metà blu / arancio |
| `N` | nuovo set |
| `⌫` | cancella l'ultimo tocco; se lo scambio era chiuso, lo riapre |
| `U` | annulla l'ultima azione |
| Spazio | play / pausa |
| `←` `→` | −2 s / +2 s |
| `,` `.` | fotogramma precedente / successivo |
| `[` `]` | più lento / più veloce |

`A`, `S`, `M`: non usati. Numeri di maglia: non si inseriscono.

## Tipi di tocco

| Tipo | Definizione |
|---|---|
| Battuta (S) | colpo di battuta, non il lancio |
| Ricezione (R) | primo tocco della squadra che riceve la battuta |
| Alzata (E) | tocco che prepara l'attacco, di solito il secondo |
| Attacco (A) | colpo d'attacco, compresi pallonetto e attacco di seconda |
| Muro (B) | a rete, subito dopo un attacco avversario; un muro a due o tre è un tocco solo |
| Difesa (D) | primo tocco dopo un attacco o un muro avversario; anche la copertura dopo il muro |
| Free ball (F) | palla mandata di là in palleggio o bagher, senza colpo d'attacco |

## Casi dubbi

1. **Fine scambio**: `Z` / `X` appena la palla è morta (a terra, fuori, fischio).
2. **Tocco a muro segnalato dall'arbitro ma non visibile**: muro segnato nell'istante in
   cui la palla passa sopra le mani.
3. **Scambio assente dal video** (taglio della diretta, replay): non si segna. Si
   annotano set e punteggio. L'avviso della pagina su chi batte va ignorato.
4. **Free ball o attacco**: attacco se c'è un colpo d'attacco, anche piano; free ball se
   la palla passa in palleggio o bagher.
5. **Ricezione o difesa che passa direttamente**: resta ricezione o difesa.
6. **Copertura dopo il muro**: difesa (`6`) seguita da `L`. Senza `L` la pagina assegna
   il tocco alla metà che ha murato.
7. **Muro a due o tre**: un tocco.
8. **Fallo fischiato** (invasione, doppia, rete, quattro tocchi): tocchi fino al fischio,
   scambio chiuso a favore di chi prende il punto.
9. **Punto senza tocchi** (fallo di posizione prima della battuta, sanzione): non
   registrabile nella pagina. Si annotano set e punteggio.
10. **Tipo incerto**: il più probabile; mai vuoto.
11. **Battuta sul nastro**: se passa, battuta normale; se non passa, battuta e scambio
    all'altra metà.

## Correzioni

| Errore | Correzione |
|---|---|
| ultimo tocco sbagliato | `⌫`, poi il tasto giusto |
| colore dell'ultimo tocco sbagliato | `L` |
| vincitore dello scambio appena chiuso | `U`, poi `Z` o `X` |
| tipo di un tocco vecchio | menu del tocco nell'elenco a destra; × lo cancella |
| vincitore di uno scambio vecchio | non correggibile nella pagina: si annotano set e numero dello scambio |
| scambio vecchio da rifare | non cancellarlo: uno scambio nuovo finisce sempre in fondo all'elenco, fuori posto |

Il titolo di uno scambio nell'elenco riporta il video a quel punto. Gli avvisi in rosso
segnalano sequenze che non tornano (per esempio una ricezione senza battuta): di solito
un tocco mancante o un tipo sbagliato.

## Salvataggio ed esportazione

- Il lavoro si salva nel browser, legato al file del video, e si riprende riaprendo lo
  stesso file. Cancellando i dati del browser va perso.
- **Esporta CSV** a fine set e a fine lavoro. Con uno scambio aperto l'esportazione è
  bloccata: va chiuso prima con `Z` o `X`.
- Insieme al CSV: le annotazioni su scambi assenti, punti senza tocchi e vincitori da
  correggere.
