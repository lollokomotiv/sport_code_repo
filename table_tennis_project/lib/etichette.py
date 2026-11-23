"""Lettura dei JSON esportati dal tagger (`strumenti/etichette.html`, versione 2).

Il file contiene ciò che si osserva: per ogni colpo giocatore vicino o lontano, lato
e tipo; per ogni scambio chi vince il punto. A/B, punteggio, chi serve ed esito si
ricavano qui con `lib.regole`; la pagina li ricava allo stesso modo e li esporta sotto
`ricavato`, e i due devono coincidere.

Uso: python -m lib.etichette data/labels/*.json
"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path

from lib.regole import LET, Ripresa, altro, ripercorri

VICINO = "vicino"
LONTANO = "lontano"
TIPI = {"S": "servizio", "T": "top", "F": "flip", "G": "taglio", "B": "blocco", "X": "schiacciata", "A": "altro"}
SOTTOTIPI = {"pallonetto", "smorzata", "chop block", "difesa", "palleggio"}
LATI = {"dritto", "rovescio"}
FORMATI = {"continuo", "completo-tagliato", "highlights"}


@dataclass(frozen=True)
class Problema:
    # numero dello scambio in ordine di tempo, da 1
    scambio: int
    testo: str


def controlla_formato(dati: dict) -> list[str]:
    """Errori di struttura: campi mancanti, valori non ammessi, id doppi, ordine."""
    errori = []
    if dati.get("versione") != 2:
        errori.append(f"versione {dati.get('versione')!r}, attesa 2")
    imp = dati.get("imp", {})
    if imp.get("formato") not in FORMATI:
        errori.append(f"formato {imp.get('formato')!r} non ammesso")
    if imp.get("formato") != "highlights" and imp.get("primo") not in ("A", "B"):
        errori.append("manca il primo servizio")
    if not imp.get("fps"):
        errori.append("mancano gli fps")
    # Validazione e test usano solo video continui: un video con tagli non lo è.
    if imp.get("formato") == "continuo" and dati.get("tagli"):
        errori.append("formato continuo con tagli: è completo-tagliato")
    visti = set()
    precedente = None
    for n, s in enumerate(dati.get("scambi", []), start=1):
        for id in [s.get("id")] + [c.get("id") for c in s.get("colpi", [])]:
            if id in visti:
                errori.append(f"scambio {n}: id {id} doppio")
            visti.add(id)
        if s.get("esito") not in (VICINO, LONTANO, LET, None):
            errori.append(f"scambio {n}: esito {s.get('esito')!r} non ammesso")
        tempi = [c["t"] for c in s.get("colpi", [])]
        if tempi != sorted(tempi):
            errori.append(f"scambio {n}: colpi non in ordine di tempo")
        inizio = tempi[0] if tempi else s.get("t0")
        if precedente is not None and inizio < precedente:
            errori.append(f"scambio {n}: scambi non in ordine di tempo")
        precedente = inizio
        for i, c in enumerate(s.get("colpi", []), start=1):
            if c.get("giocatore") not in (VICINO, LONTANO):
                errori.append(f"scambio {n}, colpo {i}: giocatore {c.get('giocatore')!r} non ammesso")
            if c.get("lato") not in LATI | {None}:
                errori.append(f"scambio {n}, colpo {i}: lato {c.get('lato')!r} non ammesso")
            if c.get("tipo") not in TIPI.keys() | {None}:
                errori.append(f"scambio {n}, colpo {i}: tipo {c.get('tipo')!r} non ammesso")
            if c.get("sottotipo") not in SOTTOTIPI | {None}:
                errori.append(f"scambio {n}, colpo {i}: sottotipo {c.get('sottotipo')!r} non ammesso")
    return errori


def _vincitore_ab(esito: str | None, vicino: str) -> str | None:
    if esito == VICINO:
        return vicino
    if esito == LONTANO:
        return altro(vicino)
    return LET if esito == LET else None


def _inizio(s: dict) -> float:
    return s["colpi"][0]["t"] if s["colpi"] else s["t0"]


def _riprese(dati: dict) -> dict[int, Ripresa]:
    # Un taglio vale dal primo scambio che comincia dopo il suo istante.
    riprese = {}
    for taglio in sorted(dati.get("tagli", []), key=lambda x: x["t"]):
        indice = next((i for i, s in enumerate(dati["scambi"]) if _inizio(s) >= taglio["t"]), len(dati["scambi"]))
        riprese[indice] = Ripresa(taglio["set_a"], taglio["set_b"], taglio["a"], taglio["b"])
    return riprese


def _percorso(dati: dict):
    # Gli scambi non chiusi non assegnano punti, come nella pagina. Il vicino dipende
    # dal punteggio, quindi il vincitore A/B si ricava scambio per scambio.
    imp = dati["imp"]
    riprese = _riprese(dati)
    vincitori = []
    for s in dati["scambi"]:
        parziale = ripercorri(vincitori, imp["primo"], imp["meglio"], riprese)
        v = _vincitore_ab(s["esito"], parziale.ora.vicino)
        vincitori.append(v if v is not None else LET)
    return ripercorri(vincitori, imp["primo"], imp["meglio"], riprese)


def _ab(giocatore: str, vicino: str) -> str:
    return vicino if giocatore == VICINO else altro(vicino)


def _esito_colpo(s: dict, i: int) -> str:
    if s["esito"] not in (VICINO, LONTANO):
        return LET if s["esito"] == LET else ""
    if i < len(s["colpi"]) - 1:
        return "in gioco"
    return "vincente" if s["colpi"][i]["giocatore"] == s["esito"] else "errore"


def ricava(dati: dict) -> dict | None:
    """Lo stesso `ricavato` che esporta la pagina; None negli highlights."""
    if dati["imp"]["formato"] == "highlights":
        return None
    percorso = _percorso(dati)
    scambi = []
    for s, info in zip(dati["scambi"], percorso.info):
        regola = info.battitore
        battitore = _ab(s["colpi"][0]["giocatore"], info.vicino) if s["colpi"] else regola
        scambi.append({
            "set": info.set, "punteggio_prima": f"{info.a}-{info.b}", "battitore": battitore,
            "battitore_regola": regola, "fuori_turno": battitore != regola, "vicino": info.vicino,
            "vincitore": info.vincitore,
            "colpi": [{"giocatore": _ab(c["giocatore"], info.vicino), "esito": _esito_colpo(s, i)}
                      for i, c in enumerate(s["colpi"])],
        })
    return {"set_finiti": percorso.set_finiti, "scambi": scambi}


def problemi(dati: dict) -> list[Problema]:
    """Le incongruenze col regolamento, scambio per scambio. Vanno riviste, non corrette:
    un servizio fuori turno può essere un errore dei giocatori."""
    highlights = dati["imp"]["formato"] == "highlights"
    percorso = None if highlights else _percorso(dati)
    scambi = dati["scambi"]
    trovati = []
    for n, s in enumerate(scambi, start=1):
        c = s["colpi"]
        p = []
        if c and c[0]["tipo"] and c[0]["tipo"] != "S":
            p.append("non comincia con un servizio")
        p += [f"colpo {i}: servizio non all'inizio" for i, x in enumerate(c[1:], start=2) if x["tipo"] == "S"]
        if percorso and c:
            info = percorso.info[n - 1]
            if _ab(c[0]["giocatore"], info.vicino) != info.battitore:
                p.append("servizio fuori turno")
            if info.finita:
                p.append("la partita era già finita")
        p += [f"colpi {i} e {i + 1} dello stesso giocatore"
              for i in range(1, len(c)) if c[i]["giocatore"] == c[i - 1]["giocatore"]]
        p += [f"colpo {i} senza {'lato' if not x['lato'] else 'tipo'}"
              for i, x in enumerate(c, start=1) if not x["lato"] or not x["tipo"]]
        if s["esito"] is None:
            p.append("scambio non chiuso")
        if s["esito"] in (VICINO, LONTANO) and not c:
            p.append("punto senza colpi")
        if s["t_fine"] is not None and any(x["t"] > s["t_fine"] for x in c):
            p.append("un colpo dopo la fine dello scambio")
        if n < len(scambi) and s["t_fine"] is not None:
            if s["t_fine"] > _inizio(scambi[n]):
                p.append("finisce dopo l'inizio dello scambio successivo")
        trovati += [Problema(n, t) for t in p]
    return trovati


def riassunto(percorso_file: Path) -> str:
    dati = json.loads(percorso_file.read_text())
    righe = [f"{percorso_file.name}: {len(dati['scambi'])} scambi, "
             f"{sum(len(s['colpi']) for s in dati['scambi'])} colpi"]
    errori = controlla_formato(dati)
    righe += [f"  formato: {e}" for e in errori]
    if errori:
        return "\n".join(righe)
    r = ricava(dati)
    if r is not None:
        righe.append(f"  set: {', '.join(r['set_finiti']) or 'nessuno finito'}")
        if "ricavato" in dati and dati["ricavato"] != r:
            righe.append("  il ricavato della pagina non coincide con quello di lib.regole")
    righe += [f"  scambio {p.scambio}: {p.testo}" for p in problemi(dati)]
    return "\n".join(righe)


if __name__ == "__main__":
    for nome in sys.argv[1:]:
        print(riassunto(Path(nome)))
