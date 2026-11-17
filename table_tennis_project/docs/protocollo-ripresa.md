# Protocollo di ripresa

Come vanno filmate le partite usate per la misura finale (ADR-0004) e, quando
possibile, quelle che arrivano da compagni e conoscenti. Per chi filma esiste una
versione senza termini tecnici: [guida-ripresa.md](guida-ripresa.md).

## Requisiti

| Cosa | Requisito | Perché |
|---|---|---|
| Risoluzione | 1080p, orizzontale | Il giocatore lontano, in diagonale, è piccolo: sotto i 1080p polsi e gomiti si perdono |
| Frame rate | 60 fps (minimo accettato da altre fonti: 30) | A 30 fps un colpo veloce dura 2-4 frame. Sotto i 30 il video si scarta |
| Posizione | Treppiede fermo in un angolo della palestra, in diagonale rispetto al tavolo (ADR-0006) | È la ripresa che gli amatori fanno davvero |
| Inquadratura | Tavolo intero; i due giocatori interi, piedi compresi, anche quando arretrano di 3-4 m | La posa serve completa. Il giocatore vicino è quello che esce più spesso dal quadro |
| Ottica | Grandangolo normale (1x); ultra-grandangolo (0.5x) solo se il tavolo non entra | Lo 0.5x deforma i bordi e sposta gli angoli del tavolo |
| Esposizione e fuoco | Bloccati (Blocco AE/AF su iPhone) | Il tavolo non deve cambiare luminosità quando un giocatore passa davanti |
| Segnapunti | In quadro, con le cifre rivolte verso la camera | Il vincitore del punto si legge dal segnapunti (ADR-0003). Un segnapunti girato verso i giocatori non serve |
| Audio | Acceso, nessuna musica sovrapposta | Il suono dell'impatto è una feature del rilevatore (ADR-0005) |
| Continuità | Una registrazione per partita, senza tagli, dal primo servizio all'ultimo punto | La validazione e il test usano solo video continui |
| Ostacoli | Nessuno davanti alla camera, niente controluce da finestre | Persone in primo piano coprono il tavolo per interi scambi |

Ingombro: a 1080p e 60 fps circa 100 MB al minuto. Una partita da 30 minuti occupa
circa 3 GB; un incontro a squadre di tre ore circa 18 GB.

## Posizione della camera

```
        lontano
   +-----------------+
   |                 |
   |     tavolo      |
   |=================|  rete
   |                 |
   |                 |
   +-----------------+
        vicino
                          [camera]
                     a 3-5 m dall'angolo, alta 1,5-2 m,
                     puntata verso il centro del tavolo
```

Più indietro è meglio di più vicino: il giocatore vicino resta in quadro quando
arretra o si sposta di lato. Il treppiede non si sposta durante la partita: se si
sposta, l'impostazione del video va rifatta da quel punto (ADR-0008).

## Informazioni da raccogliere per ogni partita

Servono all'impostazione del video (ADR-0008) e come controllo indipendente:

- data e luogo (restano in locale);
- chi gioca nella metà vicina alla camera nel primo set (colore della maglia);
- mano di ciascun giocatore: destro o mancino;
- chi serve per primo;
- punteggio finale di ogni set;
- livello dei giocatori (serie o categoria);
- consenso dell'avversario a essere filmato e a usare il video per il progetto.

## Trasferimento

Il file va passato originale: AirDrop, cavo, link di Google Drive o iCloud, oppure
WhatsApp come documento. WhatsApp come video ricomprime e abbassa la risoluzione.

## Alla ricezione

1. Salvare in `data/raw/<data>_<fonte>/` con il nome originale del file.
2. **Prima di guardarlo**, decidere se è una partita di test (ADR-0004). Una partita
   di test non si apre durante lo sviluppo.
3. Controllare risoluzione e frame rate con `ffprobe`: sotto 1080p o sotto i 30 fps si
   scarta.
4. Aggiungere il video al CSV con un codice di fonte (`c01`, `c02`...), senza nomi.
