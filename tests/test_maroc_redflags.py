import pandas as pd

from openfraud.procurement.redflags import flag_orders, normalise_name, rank_pairs, summary


def _orders(rows):
    cols = ["reference", "objet", "acheteur", "date_publication", "nombre_devis",
            "attributaire", "montant_ttc", "infructueux"]
    return pd.DataFrame(rows, columns=cols)


def _flags(df, ref):
    return df.loc[df["reference"] == ref, "flags"].iat[0]


def test_normalise_name_groups_legal_forms():
    assert normalise_name("Sté ALPHA-Travaux sarl") == normalise_name("STE ALPHA TRAVAUX SARL AU")
    assert normalise_name(None) == ""


def test_single_order_rules():
    df = flag_orders(_orders([
        ["A1", "Fournitures de bureau", "Commune X", "2026-03-01", 1, "Alpha", 120_000.0, False],
        ["A2", "Travaux peinture", "Commune Y", "2026-03-01", 3, "Beta", 480_000.0, False],
        ["A3", "Matériel", "Commune Z", "2026-03-01", 3, "Gamma", 650_000.0, False],
        ["A4", "Rien", "Commune Z", "2026-03-01", 0, None, None, True],
    ]))
    assert "SINGLE_QUOTE" in _flags(df, "A1")
    assert "ROUND_AMOUNT" in _flags(df, "A1")
    assert "NEAR_CEILING" in _flags(df, "A2")
    assert "ABOVE_CEILING" in _flags(df, "A3")
    assert _flags(df, "A4") == []


def test_split_needs_every_order_under_ceiling_and_total_over():
    df = flag_orders(_orders([
        ["S1", "Entretien voirie lot 1", "Commune X", "2026-01-10", 3, "Delta", 300_000.5, False],
        ["S2", "Entretien voirie lot 2", "Commune X", "2026-02-10", 3, "Delta", 250_000.5, False],
        ["N1", "Entretien", "Commune X", "2025-12-10", 3, "Delta", 100_000.5, False],
    ]))
    assert "SPLIT_SUSPECTED" in _flags(df, "S1")
    assert "SPLIT_SUSPECTED" in _flags(df, "S2")
    assert "SPLIT_SUSPECTED" not in _flags(df, "N1")  # other budget year
    assert "REPEAT_WINNER_SAME_OBJECT" in _flags(df, "S1")


def test_dominant_supplier_and_ranking():
    rows = [[f"D{i}", f"Achat {i}", "Province P", "2026-05-01", 3, "Omega", 50_000.5, False]
            for i in range(4)]
    rows.append(["D9", "Autre", "Province P", "2026-05-01", 3, "Other", 10_000.5, False])
    df = flag_orders(_orders(rows))
    assert "DOMINANT_SUPPLIER" in _flags(df, "D0")
    assert "DOMINANT_SUPPLIER" not in _flags(df, "D9")
    pairs = rank_pairs(df)
    assert pairs.iloc[0]["attributaire"] == "Omega"
    assert summary(df)["awarded"] == 5


def test_yearly_ceiling_by_type_of_work():
    rows = [
        ["Y1", "Peinture bloc A", "Commune X", "2026-02-01", 5, "Alpha", 300_000.5, False],
        ["Y2", "Plomberie", "Commune X", "2026-06-01", 5, "Beta", 250_000.5, False],
        ["Y3", "Ordinateurs", "Commune X", "2026-06-01", 5, "Beta", 450_000.5, False],
    ]
    df = _orders(rows)
    df["nature_id"] = ["3", "3", "40"]
    df["nature"] = ["Bâtiments", "Bâtiments", "Informatique"]
    flagged = flag_orders(df)
    assert "YEARLY_CEILING_EXCEEDED" in _flags(flagged, "Y1")
    assert "YEARLY_CEILING_EXCEEDED" in _flags(flagged, "Y2")
    assert "YEARLY_CEILING_EXCEEDED" not in _flags(flagged, "Y3")
    from openfraud.procurement.redflags import rank_ceiling
    over = rank_ceiling(flagged)
    assert len(over) == 1 and over.iloc[0]["fournisseurs"] == 2
