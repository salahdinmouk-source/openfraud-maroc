"""
openfraud/sources/maroc_bdc.py - Moroccan purchase-order results
=================================================================
Fetches the published results of *bons de commande* (purchase orders, BDC)
from the Moroccan public procurement portal, www.marchespublics.gov.ma,
run by the Trésorerie Générale du Royaume.

Each result card on the portal gives:
    reference, objet (what was bought), acheteur (buyer), publication date,
    number of quotes received, winning company, amount TTC (incl. tax),
    or "infructueux" (no award).

The portal is only open from 07:30 to midnight, Morocco time. Outside those
hours it answers HTTP 503 and fetching stops with PortalClosedError.

Be polite: the default is one page every 2 seconds, and pages already
downloaded are read back from the cache instead of being fetched again.

Fetching "by nature" walks the portal's 340 types of work/supply one by one,
so every result is labelled with its type. Article 91 of Décret 2-22-431
counts the 500,000 MAD purchase-order ceiling per type, so the label matters.
It costs one extra request per type, empty ones included.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Iterator, Optional
from urllib.parse import urlencode

import pandas as pd
import requests
from bs4 import BeautifulSoup

BASE_URL = "https://www.marchespublics.gov.ma"
RESULTS_PATH = "/bdc/entreprise/consultation/resultat"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36 openfraud-maroc"
)

COLUMNS = [
    "reference",
    "objet",
    "acheteur",
    "date_publication",
    "nombre_devis",
    "attributaire",
    "montant_ttc",
    "infructueux",
    "nature_id",
    "nature",
    "url",
]


class PortalClosedError(RuntimeError):
    """The portal answered 503: it is closed (open 07:30-midnight, Morocco time)."""


@dataclass
class PurchaseOrderResult:
    reference: Optional[str]
    objet: Optional[str]
    acheteur: Optional[str]
    date_publication: Optional[str]  # ISO yyyy-mm-dd
    nombre_devis: Optional[int]
    attributaire: Optional[str]
    montant_ttc: Optional[float]
    infructueux: bool
    url: Optional[str]
    nature_id: Optional[str] = None
    nature: Optional[str] = None


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def parse_amount(text: str | None) -> Optional[float]:
    """'1 234 567,89 MAD' -> 1234567.89 ; '12.500,00' -> 12500.0"""
    if not text:
        return None
    s = re.sub(r"[^\d,\.]", "", text.replace("\xa0", "").replace(" ", ""))
    if not s:
        return None
    if "," in s:
        s = s.replace(".", "").replace(",", ".")
    elif s.count(".") > 1:
        s = s.replace(".", "")
    try:
        return float(s)
    except ValueError:
        return None


def parse_date(text: str | None) -> Optional[str]:
    if not text:
        return None
    m = re.search(r"(\d{2})/(\d{2})/(\d{4})", text)
    if not m:
        return None
    d, mo, y = m.groups()
    return f"{y}-{mo}-{d}"


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip()


def _text(el) -> Optional[str]:
    if el is None:
        return None
    t = _clean(el.get_text(" ", strip=True))
    return None if t in ("", "\u2014", "-") else t


def parse_card(card) -> Optional[PurchaseOrderResult]:
    """One <article class="bdc-card"> from the results list (layout of Dec 2026)."""
    side = card.select_one(".bdc-card__side")
    side_classes = " ".join(side.get("class", [])) if side is not None else ""
    status = _text(card.select_one(".bdc-card__v")) or ""
    infructueux = "--ko" in side_classes or bool(re.search(r"infructueu", status, re.I))

    reference = _text(card.select_one(".bdc-card__ref"))
    title = card.select_one(".bdc-card__title")
    objet = None
    if title is not None:
        objet = _clean(title.get("data-bs-title") or "") or _text(title)
    acheteur = _text(card.select_one(".bdc-card__meta"))
    date_pub = parse_date(_text(card.select_one(".bdc-card__s")))

    facts = {}
    for item in card.select(".bdc-card__facts > div"):
        dt, dd = item.find("dt"), item.find("dd")
        if dt is not None and dd is not None:
            facts[_clean(dt.get_text(" ", strip=True)).lower()] = _text(dd)
    nombre_devis = None
    attributaire = None
    montant = None
    for label, value in facts.items():
        if "devis" in label and value and re.fullmatch(r"\d+", value):
            nombre_devis = int(value)
        elif "attributaire" in label:
            attributaire = value
        elif "montant" in label:
            montant = parse_amount(value)

    if not reference and not objet:
        return None
    return PurchaseOrderResult(
        reference=reference,
        objet=objet,
        acheteur=acheteur,
        date_publication=date_pub,
        nombre_devis=nombre_devis,
        attributaire=None if infructueux else attributaire,
        montant_ttc=None if infructueux else montant,
        infructueux=infructueux,
        url=build_url(reference=reference or "", page_size=10,
                      published_from=date_pub or "", published_to=date_pub or ""),
    )


def parse_results_page(html: str) -> tuple[list[PurchaseOrderResult], int]:
    """Return (results on this page, highest page number shown in the pager)."""
    soup = BeautifulSoup(html, "lxml")
    results = [r for r in (parse_card(c) for c in soup.select("article.bdc-card")) if r]
    last_page = 1
    for a in soup.select(".pagination .page-link"):
        txt = a.get_text(strip=True)
        if txt.isdigit():
            last_page = max(last_page, int(txt))
    return results, last_page


def parse_natures(html: str) -> dict[str, str]:
    """The portal's list of types of work/supply (nature de prestation): id -> label."""
    soup = BeautifulSoup(html, "lxml")
    sel = soup.find("select", attrs={"name": "search_consultation_resultats[naturePrestation]"})
    if sel is None:
        return {}
    return {o["value"]: _clean(o.get_text()) for o in sel.find_all("option") if o.get("value")}


# ---------------------------------------------------------------------------
# Fetching
# ---------------------------------------------------------------------------

SEARCH_FIELDS = [
    "keyword", "reference", "objet",
    "dateLimitePublicationStart", "dateLimitePublicationEnd",  # result publication date
    "dateMiseEnLigneStart", "dateMiseEnLigneEnd",              # notice put online
    "categorie", "naturePrestation", "acheteur", "service", "lieuExecution", "pageSize",
]


def build_url(page: int = 1, page_size: int = 50, keyword: str = "", reference: str = "",
              published_from: str = "", published_to: str = "", nature: str = "",
              category: str = "") -> str:
    """Dates as YYYY-MM-DD (result publication date).

    Every search field must be present, even empty: the portal's firewall
    answers 403 to a query that leaves some out.
    """
    values = {
        "keyword": keyword,
        "reference": reference,
        "dateLimitePublicationStart": published_from,
        "dateLimitePublicationEnd": published_to,
        "categorie": category,
        "naturePrestation": nature,
        "pageSize": str(page_size),
    }
    params = {f"search_consultation_resultats[{f}]": values.get(f, "") for f in SEARCH_FIELDS}
    params["page"] = str(page)
    return f"{BASE_URL}{RESULTS_PATH}?{urlencode(params)}"


class BDCClient:
    def __init__(self, cache_dir: Path | str = "data/raw/maroc_bdc",
                 delay: float = 2.0, timeout: float = 60.0):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.delay = delay
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT,
                                     "Accept-Language": "fr-FR,fr;q=0.9"})
        self._last = 0.0
        self.requests_made = 0

    def _get(self, url: str) -> str:
        for attempt in range(4):
            wait = self.delay - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            try:
                resp = self.session.get(url, timeout=self.timeout)
            except requests.RequestException:
                self._last = time.monotonic()
                if attempt == 3:
                    raise
                time.sleep(10 * (attempt + 1))
                continue
            self._last = time.monotonic()
            self.requests_made += 1
            if resp.status_code == 503:
                raise PortalClosedError(
                    "marchespublics.gov.ma answered 503. It is open from 07:30 "
                    "to midnight, Morocco time."
                )
            if resp.status_code in (403, 429) and attempt < 3:
                time.sleep(30 * (attempt + 1))  # firewall: back off, then retry
                continue
            resp.raise_for_status()
            return resp.text
        raise RuntimeError("unreachable")

    def page(self, n: int, refresh: bool = False, page_size: int = 50, **search) -> str:
        key = "_".join(f"{k}-{v}" for k, v in sorted(search.items()) if v)
        key = re.sub(r"[^\w\-]", "", key)
        path = self.cache_dir / f"{key or 'all'}_s{page_size}_p{n:05d}.html"
        if path.exists() and not refresh:
            return path.read_text(encoding="utf-8")
        html = self._get(build_url(page=n, page_size=page_size, **search))
        path.write_text(html, encoding="utf-8")
        return html

    def natures(self) -> dict[str, str]:
        return parse_natures(self.page(1, page_size=10, refresh=False))

    def iter_results(self, max_pages: int = 0, refresh_first: bool = False,
                     progress=None, **search) -> Iterator[PurchaseOrderResult]:
        """Walk the result pages for one search. max_pages=0 means all of them."""
        n, last = 1, 1
        while True:
            html = self.page(n, refresh=(refresh_first and n == 1), **search)
            results, seen_last = parse_results_page(html)
            last = max(last, seen_last)
            if progress:
                progress(search, n, last, len(results))
            if not results:
                return
            yield from results
            if (max_pages and n >= max_pages) or n >= last:
                return
            n += 1


def fetch_dataframe(max_pages: int = 0, by_nature: bool = True,
                    cache_dir: Path | str = "data/raw/maroc_bdc", delay: float = 2.0,
                    progress=None, **search) -> pd.DataFrame:
    """Fetch results into a DataFrame (one row per published result).

    search: published_from / published_to (YYYY-MM-DD), keyword, category.
    With by_nature, max_pages applies to each type of work separately.
    Searches with no end date are always re-fetched from page 1, since new
    results push older ones down the list.
    """
    client = BDCClient(cache_dir=cache_dir, delay=delay)
    open_ended = not search.get("published_to")
    rows = []
    if by_nature:
        natures = client.natures()
        for nid, label in natures.items():
            for r in client.iter_results(max_pages=max_pages, refresh_first=open_ended,
                                         progress=progress, nature=nid, **search):
                r.nature_id, r.nature = nid, label
                rows.append(asdict(r))
    else:
        for r in client.iter_results(max_pages=max_pages, refresh_first=open_ended,
                                     progress=progress, **search):
            rows.append(asdict(r))
    df = pd.DataFrame(rows, columns=COLUMNS)
    df = df.drop_duplicates(subset=["reference", "acheteur", "date_publication",
                                    "attributaire", "montant_ttc"])
    df["date_publication"] = pd.to_datetime(df["date_publication"], errors="coerce")
    df.attrs["requests_made"] = client.requests_made
    df.attrs["fetched_at"] = datetime.now().isoformat(timespec="seconds")
    return df
