"""
openfraud-maroc - fetch Moroccan purchase-order results and flag risks.

    openfraud-maroc fetch   --pages 40 --out data/maroc_bdc.parquet
    openfraud-maroc analyze data/maroc_bdc.parquet --report reports/maroc
    openfraud-maroc run     --pages 40            (fetch, then analyze)
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from openfraud.procurement.redflags import RULES, flag_orders, rank_pairs, summary
from openfraud.sources.maroc_bdc import PortalClosedError, fetch_dataframe


def _mad(x: float) -> str:
    return f"{x:,.0f} MAD".replace(",", " ")


def _date(x) -> str:
    return "" if pd.isna(x) else pd.Timestamp(x).strftime("%Y-%m-%d")


def cmd_fetch(args) -> pd.DataFrame:
    def progress(n, last, found):
        print(f"  page {n}/{last}: {found} results", file=sys.stderr)

    search = {}
    if args.since:
        search["published_from"] = datetime.strptime(args.since, "%Y-%m-%d").strftime("%d/%m/%Y")
    if args.until:
        search["published_to"] = datetime.strptime(args.until, "%Y-%m-%d").strftime("%d/%m/%Y")
    if args.keyword:
        search["keyword"] = args.keyword
    print("Fetching purchase-order results from marchespublics.gov.ma ...", file=sys.stderr)
    try:
        df = fetch_dataframe(max_pages=args.pages, cache_dir=args.cache,
                             delay=args.delay, progress=progress, **search)
    except PortalClosedError as e:
        sys.exit(f"Stopped: {e}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    df.to_csv(out.with_suffix(".csv"), index=False, encoding="utf-8-sig")
    print(f"Saved {len(df)} results to {out} (+ .csv)", file=sys.stderr)
    return df


def write_report(flagged: pd.DataFrame, pairs: pd.DataFrame, folder: Path,
                 source: str, top: int = 25) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    s = summary(flagged)

    cols = ["reference", "date_publication", "acheteur", "attributaire", "montant_ttc",
            "nombre_devis", "objet", "flags", "score", "url"]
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
    L.append("- `buyer_supplier_pairs.csv`: every buyer + supplier pair with totals and flags\n")
    L.append("## Rules used\n")
    L.append("Décret n° 2-22-431 (8 March 2023), article 91: purchase orders are allowed up to "
             "500,000 MAD TTC per budget year, per type of work or supply, per authorising "
             "officer. The data does not say what *type* of work each order is, so "
             "`SPLIT_SUSPECTED` groups by buyer + supplier + year instead. Read it as a lead.")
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
    path = write_report(flagged, pairs, Path(args.report), source, top=args.top)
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
        p.add_argument("--pages", type=int, default=20, help="pages to read, 0 = all (50 per page)")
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
