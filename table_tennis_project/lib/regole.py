"""Regole che legano gli scambi tra loro: punteggio dei set, chi serve, chi è vicino
alla camera.

Qui i giocatori sono A e B: A è vicino alla camera nel primo set. Il tagger ne ha una
copia in JavaScript (`strumenti/etichette.html`); il riferimento è questa, e quella
della pagina va tenuta allineata.
"""

from dataclasses import dataclass

A = "A"
B = "B"
LET = "let"
PUNTI_SET = 11


def altro(g: str) -> str:
    return B if g == A else A


@dataclass(frozen=True)
class Contesto:
    # chi deve servire per regolamento; il servizio reale si prende dal primo colpo
    battitore: str
    vicino: str


def contesto(set: int, a: int, b: int, cambio5: bool, primo: str) -> Contesto:
    # Nel set successivo serve per primo chi ha ricevuto per primo nel precedente.
    primo_del_set = primo if set % 2 == 1 else altro(primo)
    giocati = a + b
    turno = giocati - 10 if a >= 10 and b >= 10 else giocati // 2
    battitore = primo_del_set if turno % 2 == 0 else altro(primo_del_set)
    vicino = A if set % 2 == 1 else B
    if cambio5:
        vicino = altro(vicino)
    return Contesto(battitore, vicino)


def set_chiuso(a: int, b: int) -> bool:
    return max(a, b) >= PUNTI_SET and abs(a - b) >= 2


@dataclass(frozen=True)
class Info:
    """Lo stato della partita prima di uno scambio, e chi lo vince."""

    set: int
    a: int
    b: int
    set_a: int
    set_b: int
    battitore: str
    vicino: str
    finita: bool
    # A, B, o None per il let
    vincitore: str | None


@dataclass(frozen=True)
class Ripresa:
    """Da dove riparte la partita dopo un taglio del video: set vinti e punteggio del
    set in corso, letti dal segnapunti o dai giocatori."""

    set_a: int
    set_b: int
    a: int
    b: int


@dataclass(frozen=True)
class Percorso:
    info: list[Info]
    # stato dopo l'ultimo scambio
    ora: Info
    set_finiti: list[str]


def ripercorri(vincitori: list[str], primo: str, meglio: int,
               riprese: dict[int, Ripresa] | None = None) -> Percorso:
    """Ripercorre gli scambi in ordine di tempo. `vincitori` ha A, B o "let".

    `riprese` associa a un indice di scambio la situazione dopo un taglio, prima di
    quello scambio; l'indice `len(vincitori)` vale per lo stato finale.
    """
    riprese = riprese or {}
    per_vincere = (meglio + 1) // 2
    set, a, b, set_a, set_b, cambio5, finita = 1, 0, 0, 0, 0, False, False
    info, set_finiti = [], []

    def stato(vincitore):
        ctx = contesto(set, a, b, cambio5, primo)
        return Info(set, a, b, set_a, set_b, ctx.battitore, ctx.vicino, finita, vincitore)

    def riprendi(r: Ripresa):
        nonlocal set, a, b, set_a, set_b, cambio5, finita
        # Il set interrotto dal taglio ha un punteggio finale che non si conosce.
        if (r.set_a, r.set_b) != (set_a, set_b) and a + b > 0:
            set_finiti.append(f"{a}-{b} tagliato")
        set_a, set_b, a, b = r.set_a, r.set_b, r.a, r.b
        set = set_a + set_b + 1
        cambio5 = set == meglio and max(a, b) >= 5
        finita = per_vincere in (set_a, set_b)

    for i, v in enumerate(vincitori):
        if i in riprese:
            riprendi(riprese[i])
        info.append(stato(None if v == LET else v))
        if v == LET:
            continue
        if v == A:
            a += 1
        else:
            b += 1
        if set == meglio and not cambio5 and 5 in (a, b):
            cambio5 = True
        if set_chiuso(a, b):
            set_finiti.append(f"{a}-{b}")
            if a > b:
                set_a += 1
            else:
                set_b += 1
            set, a, b, cambio5 = set + 1, 0, 0, False
            if per_vincere in (set_a, set_b):
                finita = True
    if len(vincitori) in riprese:
        riprendi(riprese[len(vincitori)])
    return Percorso(info, stato(None), set_finiti)
