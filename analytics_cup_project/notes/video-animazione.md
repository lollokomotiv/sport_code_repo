# Animazione del video: "Same chance, two decisions" in movimento

Concetto B, approvato il 13/12/2026: un passaggio per volta, poi il confronto, in 2D.
Codice in [`scripts/video_animazione.py`](../scripts/video_animazione.py), output in
`figures/video/` (non versionato: si rigenera).

```bash
.venv/bin/python scripts/video_animazione.py                 # MP4 1920x1080, 30 fps, ~2 min
.venv/bin/python scripts/video_animazione.py --anteprima     # 960x540, 15 fps, ~30 s
.venv/bin/python scripts/video_animazione.py --fotogrammi 5 14.5 23   # PNG a quei secondi
```

## Linea del tempo (58.6 s)

| Da | A | Scena | Titolo a schermo |
|---|---|---|---|
| 0.0 | 1.5 | campo intero, dissolvenza dal nero | — |
| 1.5 | 4.8 | l'azione a velocità reale (3.3 s), la camera stringe | — |
| 4.8 | 5.8 | il pallone parte, tutto si ferma; il difensore si accende | Where can he get in time? |
| 5.8 | 12.8 | la zona cresce, l'orologio va da 0 a 2.18 s; a 1.8 s tocca il ricevitore | Where can he get in time? |
| 12.8 | 15.8 | la zona si ferma sulla soglia | He could step out |
| 15.8 | 21.0 | volo al rallentatore (1.3 s reali), corsa e pressing registrato | He steps out |
| 21.0 | 26.3 | dopo la ricezione (1 s reale), fermo, dissolvenza | He steps out |
| 26.3 | 28.8 | secondo passaggio, a velocità reale | Another pass |
| 28.8 | 36.1 | stessa zona, più veloce | The same chance |
| 36.1 | 46.1 | volo al rallentatore, il difensore resta; dissolvenza | He holds |
| 46.1 | 58.6 | dissolvenza sulla figura del README, fermo immagine | (la figura) |

Le durate stanno in `DURATE`, i testi in `TESTI`: si allineano alla voce senza toccare il resto.

15/12: secondo passaggio accorciato (lead 1.8 s, zona 3.0, soglia 1.8): la clip 4 passa da
9.8 a 7.4 s, per stare nei 3 minuti. La tabella sopra ha ancora le durate di prima.

## Scelte fatte senza l'utente, da rivedere

- **Dati e calcoli dalla submission.** I due passaggi (`EXAMPLES`), la palette, il modello
  di arrivo e il loader al commit fissato sono quelli del pacchetto: l'animazione non può
  divergere dalla figura del README.
- **Soglia scritta come costante, 2.18 s.** Ricalcolarla richiede tutte le 20 partite; la
  differenza dal valore esatto è sotto i 10 cm sul bordo della zona.
- **Posizioni stimate col contorno tratteggiato**, come nel resto del workbench, con la voce
  in legenda. Nel primo passaggio, nei 3.3 s prima del rilascio, il passatore e il
  ricevitore sono stimati per 1.6–2 s: la telecamera li inquadra solo all'ultimo. Dal
  rilascio in poi l'azione è tutta rilevata, tranne un giocatore a 35–45 m dalla palla. Nel
  secondo passaggio nessun giocatore di movimento è stimato; i portieri sì, in tutti e due.
- **La zona parte davanti al difensore, non sopra di lui.** È il modello: con la velocità al
  rilascio, nei primi istanti non può fermarsi dove si trova. Nel passaggio in cui tiene, da
  fermo, la zona è un cerchio centrato su di lui. Se a voce va spiegato: "from his position
  and speed as the pass leaves".
- **"pressing recorded"** è un rombo fisso sulla corsa, nel punto in cui SkillCorner apre
  l'evento (0.4 s dopo il rilascio), non un'etichetta che segue il giocatore.
- **Orologio**: verde durante la crescita della zona ("time to get there"), bianco durante
  il volo ("ball in flight"). Due tempi diversi, due colori.
- **Niente titolo d'apertura**: l'animazione è uno spezzone del video, il titolo lo dà il
  montaggio.
- **Il secondo passaggio anticipa il "1.8 s" nel sottotitolo** prima che la zona arrivi al
  ricevitore: lì il meccanismo è già spiegato. Se disturba, si sposta il sottotitolo nella
  scena della soglia.

## Da decidere con la voce

- quanto dura il fermo sulla figura finale (ora 11 s): dipende da cosa si dice sopra;
- se la crescita della zona (7 s) basta per la frase sul modello di arrivo;
- se servono i secondi del campo intero all'inizio (1.5 s fermi + 3.3 s di azione).

## Clip dei risultati (7), 14/12/2026

La figura A del README in movimento, con gli zoom della bozza del testo. Codice in
[`scripts/video_risultati.py`](../scripts/video_risultati.py); prima serve l'output di `run`
in `figures/video/risultati/` (comando nel docstring dello script).

```bash
.venv/bin/python scripts/video_risultati.py              # figures/video/clip/7-risultati.mp4, 51 s
.venv/bin/python scripts/video_risultati.py --anteprima  # 960x540, 15 fps
.venv/bin/python scripts/video_risultati.py --fermi      # le battute e i secondi fermi di ognuna
```

Prima versione (14/12): cinque clip da 2-4 s, 17.5 s in tutto. L'utente le ha trovate troppo
corte, con troppi tagli da fare: ora è una clip sola, con le animazioni più lente e un fermo
alla fine di ogni battuta, su cui la voce si sistema in montaggio.

| Battuta | Da | Ferma da | A | Camera | Cosa succede |
|---|---|---|---|---|---|
| domanda | 0.0 | 2.0 | 5.0 | figura intera | le zone si accendono una dopo l'altra; al posto del titolo, "Does stepping out pay off?" |
| territorio | 5.0 | 11.8 | 15.0 | → pannello dei metri | le righe per area partono da zero e si fermano sulla stima, poi l'intervallo |
| centrale | 15.0 | 24.1 | 28.0 | → pannello di sinistra | la croce central con l'alone; poi la guida e +4.3, poi la guida e +6.5 |
| fascia | 28.0 | 34.2 | 38.0 | ferma | la croce wide, due cerchi dove gli intervalli attraversano lo zero, la nota "differ beyond noise" |
| messaggio | 38.0 | 45.8 | 51.0 | → figura intera | la croce all, le righe per movimento, la parentesi; la domanda esce, entra il titolo |

### Scelte fatte senza l'utente, da rivedere

- **La figura è quella del pacchetto**: `figures.effects_figure` sui CSV di `run`, con la
  palette scura sostituita nei globali del modulo. Lo script si ferma se la versione chiara
  ricostruita dagli stessi CSV non è identica pixel per pixel a `docs/effects.png`.
- **Tema scuro**, per coerenza con le slide e le clip 1-5 (14/12: all'utente piace, ha chiesto
  un parere; il mio è scuro). La versione chiara è un cambio di palette, non un rifacimento.
- **I due numeri del punto centrale arrivano uno per volta**, +4.3 (palloni vinti) e poi +6.5
  (giocate in avanti), nell'ordine in cui la voce li dice.
- **Le etichette dei metri contano da zero** mentre il punto scorre; il valore su cui si
  fermano è quello della figura. I cartellini +4.3 e +6.5 sono i numeri del README.
- **Il layout dei pannelli dei metri dipende dalla densità dello schermo**: `_fit_bracket`
  lavora in pixel. `docs/effects.png` è uscito da un Mac Retina; con Agg a 100 dpi l'asse
  dei metri finirebbe a 11.6 invece che a 11.1. Lo script fissa `figure.dpi` a 200, che
  riproduce la figura del README. I numeri non cambiano.
