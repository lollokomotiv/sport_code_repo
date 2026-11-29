"""Test dell'abbinamento tra impatti trovati da un modello e impatti etichettati.

Regola (ADR-0005): un impatto etichettato è trovato se c'è un impatto del modello entro
±100 ms; l'abbinamento è uno a uno, dal più vicino. Gli impatti del modello rimasti
senza abbinamento sono falsi.
"""

from lib.impatti import abbina


def test_un_impatto_entro_la_tolleranza_e_trovato():
    r = abbina(predetti=[10.05], veri=[10.0])

    assert r.trovati == [(10.0, 10.05)]
    assert r.mancati == [] and r.falsi == []


def test_oltre_la_tolleranza_e_mancato_e_falso():
    r = abbina(predetti=[10.15], veri=[10.0])

    assert r.mancati == [10.0]
    assert r.falsi == [10.15]


def test_la_tolleranza_e_inclusa():
    assert abbina(predetti=[10.1], veri=[10.0]).trovati == [(10.0, 10.1)]


def test_due_predetti_su_un_vero_uno_e_falso():
    r = abbina(predetti=[9.98, 10.06], veri=[10.0])

    assert r.trovati == [(10.0, 9.98)]
    assert r.falsi == [10.06]


def test_si_abbina_dal_piu_vicino_non_in_ordine_di_tempo():
    # 10.08 è più vicino a 10.1 che a 10.0: preso da 10.1, lascia 10.0 a 9.95.
    r = abbina(predetti=[9.95, 10.08], veri=[10.0, 10.1])

    assert sorted(r.trovati) == [(10.0, 9.95), (10.1, 10.08)]
    assert r.mancati == [] and r.falsi == []


def test_scarti_con_segno():
    # Positivo: il modello arriva dopo l'etichetta.
    r = abbina(predetti=[10.04, 19.97], veri=[10.0, 20.0])

    assert [round(x, 3) for x in r.scarti] == [0.04, -0.03]


def test_tolleranza_diversa():
    r = abbina(predetti=[10.3], veri=[10.0], tolleranza=0.5)

    assert r.trovati == [(10.0, 10.3)]
