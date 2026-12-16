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


def _after_label(text: str, label: str) -> str:
    return _clean(re.sub(rf"^\s*{label}\s*:?\s*", "", text, flags=re.I))


def _has_class(fragment: str):
    return lambda c: bool(c) and fragment in c


def parse_card(card) -> Optional[PurchaseOrderResult]:
    middle = card.find("div", class_=_has_class("entreprise__middleSubCard"))
    if middle is None:
        return None

    reference = objet = acheteur = date_pub = url = None
    for div in middle.find_all("div", class_=_has_class("table__links")):
        txt = _clean(div.get_text(" ", strip=True))
        if re.match(r"R[ée]f[ée]rence", txt, re.I):
            reference = _after_label(txt, r"R[ée]f[ée]rence")
        elif re.match(r"Objet", txt, re.I):
            objet = _after_label(txt, "Objet")
        elif re.match(r"Acheteur", txt, re.I):
            acheteur = _after_label(txt, "Acheteur")
        elif re.match(r"Date", txt, re.I):
            date_pub = parse_date(txt)
    link = card.find("a", href=True)
    if link is not None:
        href = link["href"]
        url = href if href.startswith("http") else BASE_URL + href

    nombre_devis = attributaire = montant = None
    infructueux = False
    right = card.find("div", class_=_has_class("entreprise__rightSubCard--top"))
    if right is not None:
        classes = " ".join(right.get("class", []))
        right_text = _clean(right.get_text(" ", strip=True))
        if "bg-danger" in classes or re.search(r"infructueu", right_text, re.I):
            infructueux = True
        m = re.search(r"(\d+)\s*devis", right_text, re.I) or re.search(
            r"devis\D{0,20}(\d+)", right_text, re.I
        )
        if m:
            nombre_devis = int(m.group(1))
        else:
            bold = right.find("span", class_=_has_class("font-bold"))
            if bold is not None and re.fullmatch(r"\d+", bold.get_text(strip=True)):
                nombre_devis = int(bold.get_text(strip=True))
        m = re.search(
            r"attributaire\s*:?\s*(.+?)(?:\s+Montant|$)", right_text, re.I
        )
        if m:
            attributaire = _clean(m.group(1))
        m = re.search(r"Montant\s*TTC\s*:?\s*([\d\s\., \xa0]+)", right_text, re.I)
        if m:
            montant = parse_amount(m.group(1))

    if not reference and not objet:
        return None
    return PurchaseOrderResult(
        reference=reference,
        objet=objet,
        acheteur=acheteur,
        date_publication=date_pub,
        nombre_devis=nombre_devis,
        attributaire=attributaire,
        montant_ttc=montant,
        infructueux=infructueux,
        url=url,
    )


def parse_results_page(html: str) -> tuple[list[PurchaseOrderResult], int]:
    """Return (results on this page, last page number seen in the pager)."""
    soup = BeautifulSoup(html, "lxml")
    results = []
    for card in soup.find_all("div", class_=_has_class("entreprise__card")):
        r = parse_card(card)
        if r is not None:
            results.append(r)
    last_page = 1
    for a in soup.select("[class*=pagination] a"):
        txt = a.get_text(strip=True)
        if txt.isdigit():
            last_page = max(last_page, int(txt))
        m = re.search(r"[?&]page=(\d+)", a.get("href", ""))
        if m:
            last_page = max(last_page, int(m.group(1)))
    return results, last_page


# ---------------------------------------------------------------------------
# Fetching
# ---------------------------------------------------------------------------

def build_url(page: int = 1, page_size: int = 50, keyword: str = "",
              published_from: str = "", published_to: str = "") -> str:
    """Dates as dd/mm/yyyy, the portal's own format."""
    params = {
        "search_consultation_resultats[keyword]": keyword,
        "search_consultation_resultats[reference]": "",
        "search_consultation_resultats[objet]": "",
        "search_consultation_resultats[dateLimitePublicationStart]": "",
        "search_consultation_resultats[dateLimitePublicationEnd]": "",
        "search_consultation_resultats[dateMiseEnLigneStart]": published_from,
        "search_consultation_resultats[dateMiseEnLigneEnd]": published_to,
        "search_consultation_resultats[categorie]": "",
        "search_consultation_resultats[naturePrestation]": "",
        "search_consultation_resultats[acheteur]": "",
        "search_consultation_resultats[service]": "",
        "search_consultation_resultats[lieuExecution]": "",
        "search_consultation_resultats[pageSize]": str(page_size),
        "page": str(page),
    }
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

    def _get(self, url: str) -> str:
        wait = self.delay - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        for attempt in range(3):
            try:
                resp = self.session.get(url, timeout=self.timeout)
            except requests.RequestException:
                if attempt == 2:
                    raise
                time.sleep(5 * (attempt + 1))
                continue
            self._last = time.monotonic()
            if resp.status_code == 503:
                raise PortalClosedError(
                    "marchespublics.gov.ma answered 503. It is open from 07:30 "
                    "to midnight, Morocco time."
                )
            resp.raise_for_status()
            return resp.text
        raise RuntimeError("unreachable")

    def page(self, n: int, refresh: bool = False, **search) -> str:
        key = "_".join(f"{k}-{v}" for k, v in sorted(search.items()) if v)
        key = re.sub(r"[^\w\-]", "", key.replace("/", ""))
        path = self.cache_dir / f"{key or 'all'}_p{n:05d}.html"
        if path.exists() and not refresh:
            return path.read_text(encoding="utf-8")
        html = self._get(build_url(page=n, **search))
        path.write_text(html, encoding="utf-8")
        return html

    def iter_results(self, max_pages: int = 0, start_page: int = 1,
                     refresh_first: bool = True, progress=None,
                     **search) -> Iterator[PurchaseOrderResult]:
        """Walk the result pages. max_pages=0 means all of them.

        The first page is always re-fetched (new results push older ones to
        later pages), the rest come from the cache when present.
        """
        n = start_page
        last = None
        while True:
            html = self.page(n, refresh=(refresh_first and n == start_page), **search)
            results, seen_last = parse_results_page(html)
            last = max(last or 1, seen_last)
            if progress:
                progress(n, last, len(results))
            if not results:
                return
            yield from results
            if max_pages and n - start_page + 1 >= max_pages:
                return
            if n >= last:
                return
            n += 1


def fetch_dataframe(max_pages: int = 0, cache_dir: Path | str = "data/raw/maroc_bdc",
                    delay: float = 2.0, progress=None, **search) -> pd.DataFrame:
    client = BDCClient(cache_dir=cache_dir, delay=delay)
    rows = [asdict(r) for r in client.iter_results(max_pages=max_pages,
                                                   progress=progress, **search)]
    df = pd.DataFrame(rows, columns=COLUMNS)
    df = df.drop_duplicates(subset=["reference", "acheteur", "attributaire", "montant_ttc"])
    df["date_publication"] = pd.to_datetime(df["date_publication"], errors="coerce")
    df.attrs["fetched_at"] = datetime.now().isoformat(timespec="seconds")
    return df
