# Testo del video, bozza 1 (14/12/2026)

Da rivedere e fare proprio frase per frase. Struttura decisa il 14/12: faccia in apertura
e in chiusura, in mezzo solo voce su slide e clip. Slide in `figures/video/slide/` da
`scripts/video_slide.py`; clip in `figures/video/clip/`, la 1-5 da
`scripts/video_animazione.py --clip`, la 7 da `scripts/video_risultati.py`. Ogni clip finisce
su un fermo immagine, che si tiene finché dura la voce. Limite del regolamento: 3 minuti.

Ogni numero detto a voce è nel README; la colonna "fonte" dice dove.

## 1. Il problema (~35 s)

**[FACCIA]** *presentazione, l'ambito, poi la domanda: il titolo arriva come risposta.*

> Hi, I'm Lorenzo Guercio. My project is about one decision in defending. A pass is in the
> air, and a defender can reach the receiver. Step out, and he might win the ball. Step out,
> and he might leave a gap behind him. So: step out, or hold?

**[SLIDE 0a — titolo]** *2-3 s, senza voce: la domanda appena fatta diventa il titolo.*

**[SLIDE 0b — la regola sul campo]**

> A common rule says: step out centrally, show the attacker wide. Testing it needs both
> decisions, but SkillCorner records who presses, not who could have pressed and held.

*Rispetto alla bozza 1: +30 parole circa, ~13 s in più. Si recuperano accorciando le clip 3-5
(~7 s) e con i tagli a voce in fondo al file.*

## 2. Il metodo (~60 s)

**[CLIP 1 — l'azione]**

> So I find them myself. Take this pass: the moment it leaves, I freeze the play.

**[CLIP 2 — la zona]**

> From his position and speed, a motion model shows where he can get in time: 1.8 seconds
> to the receiver. Nine in ten defenders who stepped out needed under 2.18, so he could
> step out.

**[CLIP 3 — esce]**

> And he does: SkillCorner records a pressing four tenths of a second after the pass.

**[CLIP 4 — secondo passaggio]**

> Another pass, the same chance: 1.8 seconds to the receiver.

**[CLIP 5 — tiene]**

> This time, he holds. Same chance, two decisions: the comparison the data was missing.

**[FIGURA C — 6-figura.png]**

> Over twenty A-League matches: 1,893 step outs, 3,490 holds. Step outs aren't random, so
> an AIPW estimator compares each one with holds in similar situations.

## 3. I risultati (~55 s)

**[CLIP 7 — 7-risultati.mp4, 51 s, un pezzo solo]** La figura A del README, ricostruita dai
CSV del pacchetto in tema scuro. Cinque battute, ognuna chiusa da qualche secondo fermo: in
montaggio un fermo si accorcia o si allunga senza che il taglio si veda, quindi la voce si
sistema sopra senza tagliare l'animazione. Tempi stampati da `video_risultati.py --fermi`.

**[0:00 — la domanda, ferma da 0:02 a 0:05]** *la figura si accende per zone; al posto del
titolo, la domanda.*

> Does stepping out pay off?

**[0:05 — territorio, ferma da 0:11.8 a 0:15]** *zoom sui metri: le righe per area partono da
zero e si fermano sulla stima.*

> For territory, everywhere: stepping out denies the attack about four metres, centrally
> and out wide.

**[0:15 — centrale, ferma da 0:24 a 0:28]** *zoom sul pannello di sinistra: il quadrante, la
croce central; +4.3 a 0:21.8, +6.5 a 0:23.6, nell'ordine della frase.*

> How the possession ends depends on the area. Centrally, stepping out wins the ball about
> four percentage points more often, and stops six and a half points of forward plays.

**[0:28 — fascia, ferma da 0:34 a 0:38]** *la croce wide attraversa lo zero, i cerchi lo
segnano, poi la nota "differ beyond noise".*

> Out wide, neither effect can be told from zero. The gap between the areas holds in every
> robustness variant.

**[0:38 — la risposta, ferma da 0:46 a 0:51]** *si torna alla figura intera: la croce all, le
righe per movimento, la parentesi; la domanda esce e al suo posto entra il titolo della figura.*

> So the rule holds, with a nuance: stepping out gains ground everywhere, but wins the ball
> only centrally. Twenty matches leave the sizes uncertain, but the difference between the
> areas is a strong indication.

*Nell'ultima battuta le righe per movimento del ricevitore e la parentesi (+2.7 m contro chi
avanza, README Results) compaiono senza voce: reggono "everywhere", non serve dirle.*

## 4. Open source e prospettive (~40 s)

**[SLIDE 8 — 8-open-source.png]** *"Every step is a function you can reuse". Tre colonne, ognuna
con un disegno dai dati veri: `arrival_time` (la zona del difensore della clip 2, 1.8 s al
ricevitore), `exit_opportunities` (le righe vere dei due passaggi d'esempio: chi poteva uscire
in verde, `exits` True e False), `situations` (i tempi di arrivo di chi è uscito, 9 su 10 sotto
2.18 s). Sotto: i comandi per riprodurre, con il link al repo, e "Next" con le prospettive
della chiusura in faccia.*

> It's all an open-source Python package: two commands reproduce every number. The
> arrival-time model works with any tracking data, and one function lists every defender who
> could step out, on every pass: clips ready for a video session.

**[FACCIA]**

> With a full season, the same code gives sharper estimates and team comparisons,
> recalibrating the threshold on the new data. Step out or hold: now the data records both.

---

## Tempi

Circa 340 parole. Stima, contando che durante le clip si parla almeno quanto dura la
clip: **~185 s a 130 parole al minuto, ~170 s a 145.** A ritmo calmo si sfora.

Due interventi per rientrare, in quest'ordine:

1. **accorciare il secondo passaggio** (clip 4 da 9.8 a ~6.8 s, clip 5 da 9.2 a ~6.6 s) e
   il fermo finale della clip 3: lì la voce dura meno della clip, quindi sono secondi
   muti. Guadagno ~7 s, senza togliere parole;
2. se ancora non basta, a voce: togliere "Does stepping out pay off?" e, nella slide
   finale, "from pinned open data".

Cronometrarsi leggendo ad alta voce prima di registrare: l'obiettivo è stare sotto 2:50.

## Fonti dei numeri e delle frasi

| A voce | Nel README |
|---|---|
| "Step out, and you might win the ball…" | apertura |
| "step out centrally, show the attacker wide" | What the data doesn't record |
| "records who presses, not who could have pressed, and held" | idem, in grassetto |
| 1.8 s, 2.18 s, "nine in ten" (90° percentile) | Method, Who could step out |
| pressing 0.4 s dopo il passaggio | figura C, sottotitolo "Steps out" |
| 20 partite, 1,893 e 3,490 | Method, Groups |
| AIPW, situazioni simili | Method, Comparison |
| ~4 metri ovunque | Results: 4.1 m, nessuna differenza fra aree |
| ~4 punti di palloni vinti, 6.5 di giocate in avanti, al centro | Results: 4.3 e 6.5 |
| in fascia nessun effetto distinguibile | Results |
| il contrasto regge in ogni variante | Results, ultimo paragrafo |
| "sizes uncertain… strong indication" | Limits, 20 matches |
| arrival time con qualsiasi tracking, una funzione per tutti i difensori | Reuse |
| due comandi, dati a commit fissato | Reproduce: `run` e `robustness`, dopo l'installazione |
| la soglia si ricalibra su dati nuovi | Reuse (`situations`) |

**Non nel README, detti come possibilità:** i numeri di frame per le clip della sessione
video (veri: la tabella ha `release_frame` e `reception_frame`), e il confronto fra
squadre con una stagione intera.

## Testo registrato (16/12/2026)

Quello che è stato detto davvero, dalla trascrizione sul Mac (riconoscimento vocale di
macOS, solo sul dispositivo) corretta a mano. Fra parentesi quadre i punti dove la
trascrizione non basta a esserne sicuri. Registrazioni in `figures/video/finale/`: in
camera `intro_final.mov` e `video_chiusura.mov`, la voce delle slide in `voce/`.

- **Apertura:** Hi, I'm Lorenzo Guercio, and my project for the second edition of the
  Analytics Cup is about one decision in defending. When the ball is in the air and the
  defender can reach the receiver, should he step out and try to win the ball, or should he
  hold and protect the space behind him?
- **0b:** A common defending rule says: step out centrally and show the attacker wide. In
  order to test it, we need both decisions, but SkillCorner data only records who presses,
  and not who could have pressed and held.
- **Clip 1:** So I decided to find them myself. Take this pass, for example.
- **Clip 2:** From his position and speed, the motion model shows where the defender can get
  in time: 1.8 seconds to the receiver. In the challenge [database?], nine in ten defenders
  who stepped out needed under 2.18 seconds, so he could step out.
- **Clip 3:** And as we can see, he does: SkillCorner records the pressing four tenths of a
  second after the pass.
- **Clip 4:** Here we can see another pass, but the same chance: in fact, the defender is
  also at 1.8 seconds to the receiver.
- **Clip 5:** As we can see, this time he holds. So the same chance, but two different
  decisions: the comparison the data was missing.
- **Figura C:** Over 20 A-League matches, we have almost 2,000 step outs and almost 3,500
  holds. But we know that step outs aren't random, so an AIPW estimator compares each one
  with holds in similar situations.
- **Clip 7:** But eventually, does stepping out pay off? / For territory, everywhere: we can
  see that stepping out denies the attack about 4 metres, centrally and out wide. / How the
  possession ends depends on the area. Centrally, stepping out wins the ball about four
  [percentage?] points more often, and stops six and a half points of forward plays. / Out
  wide, neither effect can be told from zero. The gap between the areas holds in every
  robustness variant. / So the rule holds, with a nuance: stepping out gains ground
  everywhere, but wins the ball only centrally. Twenty matches leave the sizes uncertain,
  but the difference between the areas is a strong indication.
- **Slide 8:** What I built [for the analysis?] is an open-source Python package: two
  commands reproduce every number. The arrival-time model works with any tracking data, and
  one function lists every defender who could step out, on every pass: clips ready for a
  video session.
- **Chiusura:** We can say that with a full season, the same code will give sharper
  estimates and team comparisons, recalibrating the threshold on the new data. So: step out
  or hold? Now the data will record both.

Coerenza con il README: i numeri sono gli stessi della tabella sopra. "Almost 2,000" e
"almost 3,500" arrotondano 1,893 e 3,490.

Il video finale è `figures/video/finale/step-out-or-hold.mp4`, da
`scripts/video_montaggio.py`: 2:59.2, voce a velocità naturale, 4.4 s di pause di esitazione
tolte, -14 LUFS.
