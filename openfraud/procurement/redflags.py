"""
openfraud/procurement/redflags.py - Public procurement red flags
=================================================================
Rules for purchase orders (bons de commande) under Morocco's
Décret n° 2-22-431 (8 March 2023) on public procurement.

Article 91: purchase orders are allowed up to 500,000 MAD TTC, counted over
one budget year, per type of work/supply, per authorising officer
(ordonnateur). Going above that needs a formal tender.

A red flag is a reason to look closer, never proof of wrongdoing. Public
data lacks the context (urgency, sole suppliers, framework agreements) that
often explains a flag.

Input: a DataFrame with the columns produced by
openfraud.sources.maroc_bdc (acheteur, attributaire, montant_ttc,
nombre_devis, date_publication, objet, reference, infructueux, and
optionally nature_id / nature, the type of work).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import numpy as np
import pandas as pd

from openfraud.core.forensics import calculate_benford_ssd

BDC_CEILING_MAD = 500_000.0


@dataclass(frozen=True)
class Rule:
    code: str
    severity: str  # HIGH / MEDIUM / LOW
    points: int
    meaning: str


RULES = {
    r.code: r
    for r in [
        Rule("ABOVE_CEILING", "HIGH", 40,
             "A single purchase order above the 500,000 MAD TTC ceiling."),
        Rule("YEARLY_CEILING_EXCEEDED", "HIGH", 35,
             "Same buyer, same type of work, same year: purchase orders add up to "
             "more than 500,000 MAD (needs the type of work, from a by-type fetch)."),
        Rule("SPLIT_SUSPECTED", "HIGH", 35,
             "Same buyer and same supplier: several orders in one year, each under "
             "the ceiling, adding up to more than 500,000 MAD."),
        Rule("NEAR_CEILING", "MEDIUM", 15,
             "Order between 90% and 100% of the 500,000 MAD ceiling."),
        Rule("SINGLE_QUOTE", "MEDIUM", 15,
             "Only one quote was received, so there was no real competition."),
        Rule("DOMINANT_SUPPLIER", "MEDIUM", 20,
             "One supplier wins at least half of a buyer's purchase-order spending "
             "(buyer with 5+ awarded orders)."),
        Rule("REPEAT_WINNER_SAME_OBJECT", "MEDIUM", 15,
             "Same buyer gave the same supplier near-identical orders within 60 days."),
        Rule("ROUND_AMOUNT", "LOW", 5,
             "Amount TTC is a round multiple of 10,000 MAD; with 20% VAT real "
             "quotes rarely land on round totals."),
        Rule("BENFORD_DEVIATION", "LOW", 10,
             "The buyer's order amounts stray from Benford's law "
             "(buyers with 50+ orders only)."),
    ]
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def normalise_name(name) -> str:
    """Upper-case, strip accents, legal forms and punctuation so that
    'Ste ALPHA TRAVAUX sarl' and 'STE ALPHA-TRAVAUX SARL AU' group together."""
    if not isinstance(name, str) or not name.strip():
        return ""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    s = re.sub(r"[^\w\s]", " ", s.upper())
    s = re.sub(r"\b(STE|SOCIETE|STE\.|SARL|SA|SAS|AU|SARLAU|S A R L|ETS|ENTREPRISE)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


_STOP = set("de la le les des du d l et pour a au aux en sur dans un une".split())


def _tokens(text) -> frozenset:
    if not isinstance(text, str):
        return frozenset()
    s = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    return frozenset(t for t in re.findall(r"[a-z]{3,}", s) if t not in _STOP)


def _jaccard(a: frozenset, b: frozenset) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["date_publication"] = pd.to_datetime(out["date_publication"], errors="coerce")
    out["annee"] = out["date_publication"].dt.year
    out["acheteur_key"] = out["acheteur"].map(normalise_name)
    out["attributaire_key"] = out["attributaire"].map(normalise_name)
    out["montant_ttc"] = pd.to_numeric(out["montant_ttc"], errors="coerce")
    awarded = (~out["infructueux"].fillna(False).astype(bool)) & out["montant_ttc"].gt(0)
    out["attribue"] = awarded & out["attributaire_key"].ne("")
    out["flags"] = [[] for _ in range(len(out))]
    return out


def _flag(df: pd.DataFrame, mask, code: str) -> None:
    for i in df.index[mask]:
        if code not in df.at[i, "flags"]:
            df.at[i, "flags"].append(code)


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------

def flag_orders(df: pd.DataFrame, ceiling: float = BDC_CEILING_MAD) -> pd.DataFrame:
    """Apply every rule. Returns the prepared frame with a 'flags' list and a
    'score' (0-100) per order."""
    d = prepare(df)
    a = d["attribue"]
    amt = d["montant_ttc"]

    _flag(d, a & amt.gt(ceiling), "ABOVE_CEILING")
    _flag(d, a & amt.between(0.9 * ceiling, ceiling), "NEAR_CEILING")
    _flag(d, a & d["nombre_devis"].eq(1), "SINGLE_QUOTE")
    _flag(d, a & amt.ge(10_000) & (amt % 10_000).eq(0), "ROUND_AMOUNT")

    aw = d[a]

    # Splitting: same buyer + same supplier + same year, every order under the
    # ceiling, yet the total crosses it.
    grp = aw.groupby(["acheteur_key", "attributaire_key", "annee"])["montant_ttc"]
    stats = grp.agg(["sum", "count", "max"])
    split_keys = stats[(stats["count"] >= 2) & (stats["sum"] > ceiling)
                       & (stats["max"] <= ceiling)].index
    if len(split_keys):
        keys = pd.MultiIndex.from_frame(d[["acheteur_key", "attributaire_key", "annee"]])
        _flag(d, a & keys.isin(split_keys), "SPLIT_SUSPECTED")

    # Article 91 ceiling: buyer + type of work + year.
    if "nature_id" in d.columns and d["nature_id"].notna().any():
        nat = aw[aw["nature_id"].notna()]
        tot = nat.groupby(["acheteur_key", "nature_id", "annee"])["montant_ttc"].sum()
        over = tot[tot > ceiling].index
        if len(over):
            keys = pd.MultiIndex.from_frame(d[["acheteur_key", "nature_id", "annee"]])
            _flag(d, a & keys.isin(over), "YEARLY_CEILING_EXCEEDED")

    # One supplier taking >= 50% of a buyer's spend.
    by_buyer = aw.groupby("acheteur_key")
    for buyer, g in by_buyer:
        if len(g) < 5 or g["montant_ttc"].sum() <= 0:
            continue
        share = g.groupby("attributaire_key")["montant_ttc"].sum() / g["montant_ttc"].sum()
        top = share[share >= 0.5]
        for supplier in top.index:
            _flag(d, a & d["acheteur_key"].eq(buyer) & d["attributaire_key"].eq(supplier),
                  "DOMINANT_SUPPLIER")

    # Near-identical orders to the same supplier within 60 days.
    for (buyer, supplier), g in aw.groupby(["acheteur_key", "attributaire_key"]):
        if len(g) < 2:
            continue
        g = g.sort_values("date_publication")
        toks = [_tokens(o) for o in g["objet"]]
        dates = g["date_publication"].tolist()
        idx = g.index.tolist()
        for i in range(len(idx)):
            for j in range(i + 1, len(idx)):
                if pd.isna(dates[i]) or pd.isna(dates[j]):
                    continue
                if (dates[j] - dates[i]).days > 60:
                    break
                if _jaccard(toks[i], toks[j]) >= 0.6:
                    for k in (idx[i], idx[j]):
                        if "REPEAT_WINNER_SAME_OBJECT" not in d.at[k, "flags"]:
                            d.at[k, "flags"].append("REPEAT_WINNER_SAME_OBJECT")

    # Benford per buyer with enough orders.
    for buyer, g in by_buyer:
        if len(g) >= 50 and calculate_benford_ssd(g["montant_ttc"].to_numpy()) > 0.05:
            _flag(d, a & d["acheteur_key"].eq(buyer), "BENFORD_DEVIATION")

    d["score"] = d["flags"].map(lambda fl: min(100, sum(RULES[f].points for f in fl)))
    return d


def rank_pairs(flagged: pd.DataFrame) -> pd.DataFrame:
    """One row per buyer + supplier: how much, how often, which flags."""
    aw = flagged[flagged["attribue"]]
    if aw.empty:
        return pd.DataFrame()
    rows = []
    for (buyer, supplier), g in aw.groupby(["acheteur_key", "attributaire_key"]):
        flags = sorted({f for fl in g["flags"] for f in fl},
                       key=lambda f: -RULES[f].points)
        rows.append({
            "acheteur": g["acheteur"].mode().iat[0],
            "attributaire": g["attributaire"].mode().iat[0],
            "commandes": len(g),
            "total_ttc": float(g["montant_ttc"].sum()),
            "un_seul_devis": int(g["nombre_devis"].eq(1).sum()),
            "premiere": g["date_publication"].min(),
            "derniere": g["date_publication"].max(),
            "flags": ", ".join(flags),
            "score": min(100, sum(RULES[f].points for f in flags)),
        })
    out = pd.DataFrame(rows)
    return out.sort_values(["score", "total_ttc"], ascending=False).reset_index(drop=True)


def rank_ceiling(flagged: pd.DataFrame, ceiling: float = BDC_CEILING_MAD) -> pd.DataFrame:
    """Buyer + type of work + year totals above the yearly ceiling."""
    aw = flagged[flagged["attribue"]]
    if "nature_id" not in aw.columns or aw["nature_id"].isna().all():
        return pd.DataFrame()
    g = aw[aw["nature_id"].notna()].groupby(["acheteur_key", "nature_id", "annee"])
    out = g.agg(acheteur=("acheteur", lambda x: x.mode().iat[0]),
                nature=("nature", "first"),
                commandes=("montant_ttc", "size"),
                fournisseurs=("attributaire_key", "nunique"),
                total_ttc=("montant_ttc", "sum")).reset_index()
    out = out[out["total_ttc"] > ceiling]
    out["depassement_ttc"] = out["total_ttc"] - ceiling
    cols = ["acheteur", "nature", "annee", "commandes", "fournisseurs", "total_ttc",
            "depassement_ttc"]
    return out.sort_values("total_ttc", ascending=False)[cols].reset_index(drop=True)


def summary(flagged: pd.DataFrame) -> dict:
    aw = flagged[flagged["attribue"]]
    counts = {code: int(flagged["flags"].map(lambda fl: code in fl).sum()) for code in RULES}
    return {
        "orders": int(len(flagged)),
        "awarded": int(len(aw)),
        "no_award": int((~flagged["attribue"]).sum()),
        "total_ttc": float(aw["montant_ttc"].sum()),
        "buyers": int(aw["acheteur_key"].nunique()),
        "suppliers": int(aw["attributaire_key"].nunique()),
        "first_date": aw["date_publication"].min(),
        "last_date": aw["date_publication"].max(),
        "single_quote_share": float(aw["nombre_devis"].eq(1).mean()) if len(aw) else 0.0,
        "flag_counts": counts,
        "benford_ssd_all": float(calculate_benford_ssd(aw["montant_ttc"].to_numpy()))
        if len(aw) else 0.0,
    }
