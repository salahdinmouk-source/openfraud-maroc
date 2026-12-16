from pathlib import Path

from openfraud.sources.maroc_bdc import build_url, parse_amount, parse_natures, parse_results_page

PAGE = (Path(__file__).parent / "fixtures" / "bdc_results_page.html").read_text(encoding="utf-8")


def test_parse_live_layout():
    results, last = parse_results_page(PAGE)
    assert len(results) == 3
    assert last > 1000
    first, second = results[0], results[1]
    assert first.reference == "105/2026/PFG/BG"
    assert first.acheteur == "GOUVERNEUR DE LA PROVINCE DE FIGUIG"
    assert first.attributaire == "STE LABO BOUARFA NEGOCE"
    assert first.montant_ttc == 190_800.0
    assert first.nombre_devis == 14
    assert first.date_publication == "2026-12-15"
    assert not first.infructueux
    assert second.infructueux and second.attributaire is None and second.montant_ttc is None


def test_parse_natures():
    natures = parse_natures(PAGE)
    assert natures["1"].startswith("Travaux")


def test_amounts():
    assert parse_amount("190 800,00 MAD") == 190_800.0
    assert parse_amount("1\u202f234\u202f567,89 MAD") == 1_234_567.89
    assert parse_amount("—") is None


def test_url_sends_every_field():
    # the portal's firewall rejects queries with missing fields
    url = build_url(published_from="2026-11-01")
    for field in ("keyword", "reference", "objet", "dateMiseEnLigneStart", "acheteur",
                  "service", "lieuExecution", "naturePrestation", "categorie"):
        assert f"%5B{field}%5D=" in url
    assert "dateLimitePublicationStart%5D=2026-11-01" in url
