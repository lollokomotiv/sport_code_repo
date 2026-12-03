---
name: pagina-tesi
description: >-
  Aggiorna e ripubblica la pagina HTML del percorso della tesi esce o tiene
  (notes/percorso-esce-o-tiene.html), da cui l'utente segue il lavoro. Usare a
  fine iterazione quando cambia la tesi: una decisione del protocollo in plans/01,
  un risultato, una correzione, un passo che cambia stato; oppure quando l'utente
  chiede di vedere o aggiornare la pagina del percorso.
---

# Pagina del percorso della tesi

La pagina esiste perché in chat l'utente perde dei pezzi. Deve dire in un colpo
d'occhio dove siamo, cosa si è deciso e perché, e dove vogliamo arrivare. Il come
sta nei notebook, a cui la pagina rimanda.

- File, fonte di verità: `analytics_cup_project/notes/percorso-esce-o-tiene.html`
- Artifact: https://claude.ai/artifact/DnGhvhYXdFYdREd4qWw7PL
- Struttura e classi CSS: commento HTML in cima al file. Quattordici sezioni con id
  stabili, ognuna con un badge di stato.

## Passi

1. **Cosa è cambiato.** Elenca le sezioni toccate dall'iterazione. Un'esplorazione
   che non sposta nessuna decisione resta nel notebook e la pagina non cambia.
2. **Aggiorna**, per ogni sezione toccata:
   - testo e numeri, copiati dalla fonte (plans/01, notebook, report), mai a memoria;
   - badge della sezione e pallino nell'indice;
   - la riga del passo in `#percorso`, e la riga "oggi" dopo l'ultimo passo fatto;
   - una riga in `#registro`: data, cosa, tipo (decisione, risultato, correzione, aperto);
   - la data e il "prossimo passo" nell'header e in fondo all'indice;
   - la frase della tesi in `#tesi`, se un risultato la cambia.
3. **Ripubblica** sullo stesso URL: Artifact publish con `url` e `file_path`. Se in
   questa conversazione la pagina non è ancora stata letta o pubblicata, prima
   Artifact read (va letto tutto il file salvato).
4. **Nella risposta all'utente**: una riga con il link e cosa è cambiato.

Fatto quando: ogni numero delle sezioni toccate coincide con la sua fonte, gli stati
in `#percorso` coincidono con plans/01, il registro ha la riga del giorno e la
pagina è ripubblicata.

## Come si scrive

Per l'utente: conoscenza media di tracking e statistica, legge in italiano. Frasi
brevi; ogni termine tecnico spiegato alla prima occorrenza o nel glossario. Gli
schemi senza dati restano senza dati: mai punti inventati in una figura. Gli esiti
divisi fra esce e tiene compaiono solo dopo che il protocollo è chiuso. Le
correzioni restano scritte nel registro. La pagina è del workbench: non va nella
consegna, che è in inglese.
