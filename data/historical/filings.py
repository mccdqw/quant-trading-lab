import os
import re
import requests
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
SIMFIN_API_KEY = os.environ.get("SIMFIN_API_KEY")
SIMFIN_BASE_URL = os.environ.get("SIMFIN_BASE_URL", "https://backend.simfin.com/api/")
SEC_USER_AGENT = os.environ.get("SEC_USER_AGENT", "quant-trading-lab matt.connealy38@gmail.com")


"""Fetch SimFin filing metadata for one ticker (list of filing dicts).
SimFin's ticker matching is case-sensitive and expects uppercase.
"""
def fetch_filings(ticker):
    headers = {"accept": "application/json", "Authorization": SIMFIN_API_KEY}
    url = f"{SIMFIN_BASE_URL}v3/filings/by-company?ticker={ticker.upper()}"
    r = requests.get(url, headers=headers, timeout=15)
    r.raise_for_status()
    return r.json()


"""Given a SimFin sourceLink (SEC index page), return the URL of the primary
    filing document (.htm) by reading the accession folder's index.json."""
def resolve_filing_document(source_link):
    folder = source_link.rsplit("/", 1)[0]
    r = requests.get(f"{folder}/index.json", headers={"User-Agent": SEC_USER_AGENT}, timeout=15)
    r.raise_for_status()
    items = r.json()["directory"]["item"]
    cands = [it for it in items
             if it["name"].endswith(".htm")
             and not re.match(r"^R\d+\.htm$", it["name"])
             and "index" not in it["name"].lower()]
    if not cands:
        return None
    primary = max(cands, key=lambda it: int(it.get("size") or 0))
    return f"{folder}/{primary['name']}"


"""Pick the most recent matching filing and resolve its document URL.
    Returns None if SimFin has no matching filings for the ticker."""
def get_filing_document_url(ticker, fyear=None, period=None):
    filings = fetch_filings(ticker)
    if fyear:
        filings = [f for f in filings if f.get("fyear") == fyear]
    if period:
        filings = [f for f in filings if f.get("period") == period]
    if not filings:
        return None
    latest = max(filings, key=lambda f: f["filingDate"])
    return resolve_filing_document(latest["sourceLink"])


"""Return SimFin periodic filings (those with both fyear and period, i.e.
    actual quarterly/annual reports, skipping 8-Ks) as (document_url, metadata)
    pairs. If `years` is given, returns all periodic filings whose fyear is in
    it; otherwise returns the `n` most recent. Metadata carries ticker, fyear,
    period, and filingDate. Filings whose document can't be resolved are skipped.
"""
def get_filing_documents(ticker, years=None, n=4):
    filings = fetch_filings(ticker)
    periodic = [f for f in filings if f.get("fyear") and f.get("period")]
    periodic.sort(key=lambda f: f["filingDate"], reverse=True)
    if years:
        periodic = [f for f in periodic if f.get("fyear") in years]
    else:
        periodic = periodic[:n]

    results = []
    for f in periodic:
        url = resolve_filing_document(f["sourceLink"])
        if url:
            results.append((url, {
                "ticker": ticker.upper(),
                "fyear": f["fyear"],
                "period": f["period"],
                "filingDate": f["filingDate"],
            }))
    return results
