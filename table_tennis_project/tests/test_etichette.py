"""Test della lettura dei JSON esportati dal tagger: formato, problemi, ricavato."""

import copy

from lib.etichette import controlla_formato, problemi, ricava


def colpo(id, t, giocatore, lato="dritto", tipo="G"):
    return {"id": id, "t": t, "giocatore": giocatore, "lato": lato, "tipo": tipo,
            "sottotipo": None, "finestra": None, "fonte": "manuale"}


def partita(scambi, primo="A", formato="continuo"):
    return {
        "versione": 2, "partita": "prova",
        "imp": {"fps": 60, "formato": formato, "meglio": 5, "maglia": {"A": "", "B": ""},
                "mano": {"A": "destro", "B": "destro"}, "primo": primo, "angoli": [],
                "segnapunti": None, "spSinistra": "", "finestra": {"prima": 0.5, "dopo": 0.3}},
        "scambi": scambi, "esclusi": [], "tempo_lavoro_s": 0, "prossimoId": 100,
    }


# A serve da vicino, B risponde, A sbaglia: punto a B (lontano nel 1° set).
PRIMO = {"id": 1, "t0": 10.0, "esito": "lontano", "t_fine": 12.5,
         "colpi": [colpo(2, 10.0, "vicino", tipo="S"), colpo(3, 10.8, "lontano"), colpo(4, 11.6, "vicino", tipo="T")]}
# Serve ancora A; B sbaglia la risposta: punto ad A.
SECONDO = {"id": 5, "t0": 20.0, "esito": "vicino", "t_fine": 22.0,
           "colpi": [colpo(6, 20.0, "vicino", tipo="S"), colpo(7, 20.9, "lontano")]}
LET = {"id": 8, "t0": 30.0, "esito": "let", "t_fine": 31.0, "colpi": [colpo(9, 30.0, "lontano", tipo="S")]}


def test_un_file_corretto_non_ha_errori():
    dati = partita([PRIMO, SECONDO])

    assert controlla_formato(dati) == []
    assert problemi(dati) == []


def test_ricavato_di_due_punti():
    r = ricava(partita([PRIMO, SECONDO]))

    assert r["set_finiti"] == []
    assert r["scambi"][0] == {
        "set": 1, "punteggio_prima": "0-0", "battitore": "A", "battitore_regola": "A", "fuori_turno": False,
        "vicino": "A", "vincitore": "B",
        "colpi": [{"giocatore": "A", "esito": "in gioco"}, {"giocatore": "B", "esito": "in gioco"},
                  {"giocatore": "A", "esito": "errore"}],
    }
    assert r["scambi"][1]["punteggio_prima"] == "0-1"
    assert r["scambi"][1]["colpi"][-1] == {"giocatore": "B", "esito": "errore"}


def test_l_ultimo_colpo_di_chi_vince_e_un_vincente():
    vincente = copy.deepcopy(SECONDO)
    vincente["esito"] = "lontano"

    r = ricava(partita([vincente]))

    assert r["scambi"][0]["colpi"][-1] == {"giocatore": "B", "esito": "vincente"}


def test_servizio_fuori_turno_si_registra_e_non_si_corregge():
    # Al 0-2 tocca a B, ma serve ancora A (vicino).
    terzo = {"id": 10, "t0": 25.0, "esito": "vicino", "t_fine": 26.0,
             "colpi": [colpo(11, 25.0, "vicino", tipo="S")]}
    dati = partita([PRIMO, SECONDO, terzo])
    dati["scambi"][1] = copy.deepcopy(SECONDO)
    dati["scambi"][1]["esito"] = "lontano"

    r = ricava(dati)["scambi"][2]

    assert (r["battitore"], r["battitore_regola"], r["fuori_turno"]) == ("A", "B", True)
    assert [p.scambio for p in problemi(dati)] == [3]


def test_il_let_non_ha_esiti_di_errore():
    r = ricava(partita([LET]))

    assert r["scambi"][0]["vincitore"] is None
    assert r["scambi"][0]["colpi"] == [{"giocatore": "B", "esito": "let"}]


def test_negli_highlights_non_si_ricava_niente():
    assert ricava(partita([PRIMO], formato="highlights")) is None


def test_tipo_sconosciuto_e_id_doppio_sono_errori_di_formato():
    sbagliato = copy.deepcopy(PRIMO)
    sbagliato["colpi"][1]["tipo"] = "Z"
    sbagliato["colpi"][2]["id"] = 2

    errori = controlla_formato(partita([sbagliato]))

    assert any("tipo" in e for e in errori)
    assert any("id 2" in e for e in errori)


def test_scambio_non_chiuso_e_colpi_dello_stesso_giocatore():
    aperto = copy.deepcopy(PRIMO)
    aperto["esito"], aperto["t_fine"] = None, None
    aperto["colpi"][1]["giocatore"] = "vicino"

    testi = [p.testo for p in problemi(partita([aperto]))]

    assert "scambio non chiuso" in testi
    assert "colpi 1 e 2 dello stesso giocatore" in testi


def test_un_taglio_fa_ripartire_dal_set_successivo():
    # Dopo il primo scambio il video salta al 2° set, che A comincia avanti 1-0 nei set.
    dopo = copy.deepcopy(SECONDO)
    dati = partita([PRIMO, dopo], formato="completo-tagliato")
    dati["tagli"] = [{"t": 15.0, "set_a": 1, "set_b": 0, "a": 0, "b": 0}]

    r = ricava(dati)

    assert r["set_finiti"] == ["0-1 tagliato"]
    # 2° set: serve B, che è vicino. Il primo colpo è del vicino: non è fuori turno.
    assert (r["scambi"][1]["set"], r["scambi"][1]["battitore_regola"], r["scambi"][1]["vicino"]) == (2, "B", "B")
    assert problemi(dati) == []


def test_un_video_continuo_non_ha_tagli():
    dati = partita([PRIMO])
    dati["tagli"] = [{"t": 15.0, "set_a": 1, "set_b": 0, "a": 0, "b": 0}]

    assert controlla_formato(dati) == ["formato continuo con tagli: è completo-tagliato"]
