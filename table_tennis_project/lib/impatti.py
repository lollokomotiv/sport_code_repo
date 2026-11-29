"""Confronto tra impatti trovati da un modello e impatti etichettati a mano (ADR-0005).

È il metro con cui si giudica ogni rilevatore: baseline del polso, modello su posa e
audio, e la pipeline finale.
"""

from dataclasses import dataclass

TOLLERANZA = 0.1


@dataclass(frozen=True)
class Abbinamento:
    # (vero, predetto) in secondi
    trovati: list[tuple[float, float]]
    mancati: list[float]
    falsi: list[float]

    @property
    def scarti(self) -> list[float]:
        """Predetto meno vero, in ordine di tempo: positivo se il modello è in ritardo."""
        return [p - v for v, p in sorted(self.trovati)]


def abbina(predetti: list[float], veri: list[float], tolleranza: float = TOLLERANZA) -> Abbinamento:
    # Uno a uno dal più vicino: un predetto conta una volta sola, anche se due impatti
    # veri gli stanno entrambi vicini (colpi a meno di 0,2 s).
    coppie = sorted(
        (abs(p - v), i, j)
        for i, v in enumerate(veri)
        for j, p in enumerate(predetti)
        if abs(p - v) <= tolleranza + 1e-9
    )
    presi_v, presi_p, trovati = set(), set(), []
    for _, i, j in coppie:
        if i in presi_v or j in presi_p:
            continue
        presi_v.add(i)
        presi_p.add(j)
        trovati.append((veri[i], predetti[j]))
    mancati = [v for i, v in enumerate(veri) if i not in presi_v]
    falsi = [p for j, p in enumerate(predetti) if j not in presi_p]
    return Abbinamento(sorted(trovati), mancati, falsi)
