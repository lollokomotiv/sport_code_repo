"""Test delle regole di gioco: chi serve, chi è vicino alla camera, punteggio dei set.

Regolamento ITTF: set a 11 con 2 di vantaggio, servizio ogni 2 punti e a ogni punto
dal 10-10, cambio di campo a ogni set e a 5 nel set decisivo. I valori attesi sono
scritti a mano, non ricalcolati come fa il codice.
"""

from lib.regole import Ripresa, contesto, ripercorri


def test_il_servizio_cambia_ogni_due_punti():
    serve = [contesto(1, a, 0, False, primo="A").battitore for a in range(6)]

    assert serve == ["A", "A", "B", "B", "A", "A"]


def test_dal_10_10_il_servizio_cambia_a_ogni_punto():
    # 20 punti giocati: tocca a chi ha servito per primo, poi si alterna.
    assert contesto(1, 10, 10, False, primo="A").battitore == "A"
    assert contesto(1, 11, 10, False, primo="A").battitore == "B"
    assert contesto(1, 11, 11, False, primo="A").battitore == "A"
    assert contesto(1, 12, 11, False, primo="A").battitore == "B"


def test_nel_set_successivo_serve_chi_ha_ricevuto():
    assert contesto(2, 0, 0, False, primo="A").battitore == "B"
    assert contesto(3, 0, 0, False, primo="A").battitore == "A"


def test_a_e_vicino_nei_set_dispari():
    assert [contesto(n, 0, 0, False, primo="A").vicino for n in (1, 2, 3, 4)] == ["A", "B", "A", "B"]


def test_nel_set_decisivo_si_cambia_campo_a_5():
    assert contesto(5, 5, 2, True, primo="A").vicino == "B"


def test_set_a_11_e_ai_vantaggi():
    # A vince 11-5, poi B vince 13-11 dopo il 10-10.
    primo_set = ["A"] * 6 + ["B"] * 5 + ["A"] * 5
    secondo = ["A"] * 10 + ["B"] * 10 + ["A", "B", "B", "B"]  # 11-10, 11-11, 11-12, 11-13

    r = ripercorri(primo_set + secondo, primo="A", meglio=5)

    assert r.set_finiti == ["11-5", "11-13"]
    assert r.info[16].set == 2 and (r.info[16].a, r.info[16].b) == (0, 0)


def test_il_let_non_assegna_punti():
    r = ripercorri(["A", "let", "B"], primo="A", meglio=5)

    assert [(i.a, i.b) for i in r.info] == [(0, 0), (1, 0), (1, 0)]
    assert [i.vincitore for i in r.info] == ["A", None, "B"]
    # Dopo il let serve ancora A: il secondo punto non è stato giocato.
    assert r.info[2].battitore == "A"


def test_la_partita_finisce_a_3_set_su_5():
    set_a = ["A"] * 11
    r = ripercorri(set_a * 3 + ["A"], primo="A", meglio=5)

    assert r.set_finiti == ["11-0", "11-0", "11-0"]
    assert r.info[33].finita
    assert r.ora.finita


def test_cambio_di_campo_a_5_nel_quinto_set():
    # Quattro set divisi 2-2, poi nel quinto A arriva a 5.
    esiti = ["A"] * 11 + ["B"] * 11 + ["A"] * 11 + ["B"] * 11 + ["A"] * 6
    r = ripercorri(esiti, primo="A", meglio=5)

    quinto = r.info[44:]
    assert [i.vicino for i in quinto] == ["A"] * 5 + ["B"]


def test_dopo_un_taglio_si_riparte_dalla_ripresa():
    # Il video si interrompe sul 10-6 del 1° set e riprende all'inizio del 2°, con A
    # avanti di un set: il 1° set finisce "10-6 tagliato".
    esiti = ["A"] * 10 + ["B"] * 6 + ["B", "A"]

    r = ripercorri(esiti, primo="A", meglio=5, riprese={16: Ripresa(set_a=1, set_b=0, a=0, b=0)})

    assert r.set_finiti == ["10-6 tagliato"]
    dopo = r.info[16]
    assert (dopo.set, dopo.set_a, dopo.set_b, dopo.a, dopo.b) == (2, 1, 0, 0, 0)
    # Nel 2° set serve B e B è vicino alla camera.
    assert (dopo.battitore, dopo.vicino) == ("B", "B")
    assert (r.ora.a, r.ora.b) == (1, 1)


def test_ripresa_a_meta_del_set_decisivo_dopo_il_5():
    r = ripercorri([], primo="A", meglio=5, riprese={0: Ripresa(set_a=2, set_b=2, a=6, b=3)})

    assert r.ora.set == 5
    assert r.ora.vicino == "B"
