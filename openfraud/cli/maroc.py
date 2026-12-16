"""
openfraud-maroc - fetch Moroccan purchase-order results and flag risks.

    openfraud-maroc fetch   --since 2026-11-01 --until 2026-11-30
    openfraud-maroc analyze data/maroc_bdc.parquet --report reports/maroc
    openfraud-maroc run     --since 2026-01-01   (fetch, then analyze)
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from openfraud.procurement.redflags import (RULES, flag_orders, rank_ceiling, rank_pairs,
                                           summary)
from openfraud.sources.maroc_bdc import PortalClosedError, fetch_dataframe


def _mad(x: float) -> str:
    return f"{x:,.0f} MAD".replace(",", " ")


def _date(x) -> str:
    return "" if pd.isna(x) else pd.Timestamp(x).strftime("%Y-%m-%d")


def cmd_fetch(args) -> pd.DataFrame:
    def progress(search, n, last, found):
        what = f"type {search['nature']}" if search.get("nature") else "all"
        if found or n == 1:
            print(f"  {what}: page {n}/{last}, {found} results", file=sys.stderr)

    search = {}
    for name, value in (("published_from", args.since), ("published_to", args.until)):
        if value:
            datetime.strptime(value, "%Y-%m-%d")  # validate
            search[name] = value
    if args.keyword:
        search["keyword"] = args.keyword
    print("Fetching purchase-order results from marchespublics.gov.ma ...", file=sys.stderr)
    try:
        df = fetch_dataframe(max_pages=args.pages, by_nature=not args.all_types_at_once,
                             cache_dir=args.cache, delay=args.delay, progress=progress,
                             **search)
    except PortalClosedError as e:
        sys.exit(f"Stopped: {e}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    df.to_csv(out.with_suffix(".csv"), index=False, encoding="utf-8-sig")
    print(f"Saved {len(df)} results to {out} (+ .csv)", file=sys.stderr)
    return df


def write_report(flagged: pd.DataFrame, pairs: pd.DataFrame, folder: Path,
                 source: str, top: int = 25, ceiling: pd.DataFrame | None = None) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    s = summary(flagged)

    cols = ["reference", "date_publication", "acheteur", "attributaire", "montant_ttc",
            "nombre_devis", "objet", "nature", "flags", "score", "url"]
    cols = [c for c in cols if c in flagged.columns]
    orders = flagged[flagged["flags"].map(len) > 0][cols].copy()
    orders["flags"] = orders["flags"].map(", ".join)
    orders = orders.sort_values(["score", "montant_ttc"], ascending=False)
    orders.to_csv(folder / "flagged_orders.csv", index=False, encoding="utf-8-sig")
    pairs.to_csv(folder / "buyer_supplier_pairs.csv", index=False, encoding="utf-8-sig")

    L = []
    L.append("# Purchase orders (bons de commande): red-flag report\n")
    L.append(f"Source: {source}. Built {datetime.now():%Y-%m-%d %H:%M} by openfraud-maroc.\n")
    L.append("> A red flag means *look closer*, not *fraud*. Public results leave out the "
             "context (urgency, a sole supplier, a framework agreement) that often "
             "explains a flag. Check the order on the portal before drawing any conclusion.\n")
    L.append("## What was analysed\n")
    L.append(f"- {s['orders']} published results, {s['awarded']} awarded, "
             f"{s['no_award']} with no award (infructueux)")
    L.append(f"- {_mad(s['total_ttc'])} awarded in total, {s['buyers']} buyers, "
             f"{s['suppliers']} suppliers")
    L.append(f"- Publication dates {_date(s['first_date'])} to {_date(s['last_date'])}")
    L.append(f"- Orders with a single quote: {s['single_quote_share']:.0%}\n")
    L.append("## Flags found\n")
    L.append("| Flag | Level | Orders | What it means |")
    L.append("|---|---|---:|---|")
    for code, rule in RULES.items():
        L.append(f"| `{code}` | {rule.severity} | {s['flag_counts'][code]} | {rule.meaning} |")
    L.append("")
    if ceiling is not None and len(ceiling):
        ceiling.to_csv(folder / "yearly_ceiling.csv", index=False, encoding="utf-8-sig")
        L.append(f"## Over the yearly ceiling: top {min(top, len(ceiling))} of {len(ceiling)}\n")
        L.append("Purchase orders by one buyer, for one type of work, in one year, adding up "
                 "to more than 500,000 MAD TTC. Article 91 caps this total; above it a "
                 "formal tender is expected. The buyer shown on the portal is not always "
                 "the authorising officer the law counts by, so check before concluding.\n")
        L.append("| # | Buyer | Type of work | Year | Orders | Suppliers | Total TTC |")
        L.append("|---:|---|---|---:|---:|---:|---:|")
        for i, r in ceiling.head(top).iterrows():
            L.append(f"| {i + 1} | {r['acheteur']} | {r['nature']} | {int(r['annee'])} | "
                     f"{r['commandes']} | {r['fournisseurs']} | {_mad(r['total_ttc'])} |")
        L.append("")
    L.append(f"## Top {min(top, len(pairs))} buyer + supplier pairs\n")
    L.append("Score = sum of the flags' points (capped at 100). Sorted by score, then amount.\n")
    L.append("| # | Buyer | Supplier | Orders | Total TTC | 1 quote | Flags | Score |")
    L.append("|---:|---|---|---:|---:|---:|---|---:|")
    for i, r in pairs[pairs["score"] > 0].head(top).iterrows():
        L.append(f"| {i + 1} | {r['acheteur']} | {r['attributaire']} | {r['commandes']} | "
                 f"{_mad(r['total_ttc'])} | {r['un_seul_devis']} | {r['flags']} | {r['score']} |")
    L.append("")
    L.append("## Files\n")
    L.append("- `flagged_orders.csv`: every flagged order, with its portal link")
    L.append("- `buyer_supplier_pairs.csv`: every buyer + supplier pair with totals and flags")
    L.append("- `yearly_ceiling.csv`: buyer + type of work + year totals over 500,000 MAD\n")
    L.append("## Rules used\n")
    L.append("Décret n° 2-22-431 (8 March 2023), article 91: purchase orders are allowed up to "
             "500,000 MAD TTC per budget year, per type of work or supply, per authorising "
             "officer. `YEARLY_CEILING_EXCEEDED` applies that rule using the portal's own "
             "type of work. `SPLIT_SUSPECTED` is a looser lead: buyer + supplier + year. "
             "A partial date range undercounts yearly totals, so a buyer can be over the "
             "ceiling without showing up here. Some public bodies, such as public companies "
             "and some public establishments (ONDA, for example), buy under their own "
             "purchasing rules with different ceilings; for them `ABOVE_CEILING` and "
             "`YEARLY_CEILING_EXCEEDED` may not apply.")
    path = folder / "report.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path


def cmd_analyze(args, df: pd.DataFrame | None = None) -> None:
    source = "marchespublics.gov.ma purchase-order results"
    if df is None:
        p = Path(args.data)
        df = pd.read_csv(p) if p.suffix == ".csv" else pd.read_parquet(p)
        source += f" ({p.name})"
    flagged = flag_orders(df, ceiling=args.ceiling)
    pairs = rank_pairs(flagged)
    over = rank_ceiling(flagged, ceiling=args.ceiling)
    path = write_report(flagged, pairs, Path(args.report), source, top=args.top, ceiling=over)
    s = summary(flagged)
    print(f"{s['awarded']} awarded orders, {_mad(s['total_ttc'])}.")
    for code, n in s["flag_counts"].items():
        if n:
            print(f"  {code:28s} {n}")
    print(f"Report: {path}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="openfraud-maroc",
                                 description="Red flags in Moroccan public purchase orders")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def fetch_args(p):
        p.add_argument("--pages", type=int, default=0,
                       help="max pages per search (50 results each), 0 = all")
        p.add_argument("--all-types-at-once", action="store_true",
                       help="one search for everything: faster, but orders get no type of "
                            "work, so the yearly ceiling check is skipped")
        p.add_argument("--since", help="published from, YYYY-MM-DD")
        p.add_argument("--until", help="published until, YYYY-MM-DD")
        p.add_argument("--keyword", default="")
        p.add_argument("--delay", type=float, default=2.0, help="seconds between pages")
        p.add_argument("--cache", default="data/raw/maroc_bdc")
        p.add_argument("--out", default="data/maroc_bdc.parquet")

    def analyze_args(p):
        p.add_argument("--report", default="reports/maroc")
        p.add_argument("--top", type=int, default=25)
        p.add_argument("--ceiling", type=float, default=500_000.0)

    f = sub.add_parser("fetch", help="download results")
    fetch_args(f)
    a = sub.add_parser("analyze", help="flag a saved file")
    a.add_argument("data")
    analyze_args(a)
    r = sub.add_parser("run", help="fetch, then analyze")
    fetch_args(r)
    analyze_args(r)

    args = ap.parse_args(argv)
    if args.cmd == "fetch":
        cmd_fetch(args)
    elif args.cmd == "analyze":
        cmd_analyze(args)
    else:
        cmd_analyze(args, cmd_fetch(args))


if __name__ == "__main__":
    main()
