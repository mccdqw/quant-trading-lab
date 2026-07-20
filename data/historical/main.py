import os
from pathlib import Path
from datetime import date
import pandas as pd
import yfinance as yf
import simfin as sf
from dotenv import load_dotenv
import requests

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
SIMFIN_API_KEY = os.environ.get("SIMFIN_API_KEY")
SIMFIN_BASE_URL = os.environ.get("SIMFIN_BASE_URL")

def download_prices(symbols, start_date, end_date, data_dir, today_str):
    for symbol in symbols:
        try:
            df = yf.Ticker(symbol).history(start=start_date, end=end_date, interval="1d", auto_adjust=True)
        except Exception as err:
            print(f"{symbol}: request failed ({err})")
            continue

        if df.empty:
            print(f"{symbol}: no historical data returned")
            continue

        df = df.reset_index().rename(columns={"Date": "date"})
        df["symbol"] = symbol
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)

        prices_path = data_dir / f"{symbol.lower()}_{today_str}.csv"
        try:
            df.to_csv(prices_path, index=False)
        except OSError as err:
            print(f"{symbol}: failed to write {prices_path} ({err})")


"""Flatten a SimFin v3 verbose statements response into a tidy DataFrame.

    The response is a list of companies, each with a `statements` list; every
    statement's `data` is a list of dicts, one per fiscal period, already keyed
    by field name (Fiscal Period, Report Date, Publish Date, and each line item).
    """
def simfin_verbose_to_df(payload):
    rows = []
    for company in payload:
        ticker = company.get("ticker")
        for stmt in company.get("statements", []):
            for record in stmt.get("data", []):
                row = dict(record)
                row["ticker"] = ticker
                row["statement"] = stmt.get("statement")
                rows.append(row)
    return pd.DataFrame(rows)


def download_fundamentals(symbol, statement_type, year):
    data_dir = Path("fundamentals")
    data_dir.mkdir(parents=True, exist_ok=True)
    headers = {
        "accept": "application/json",
        "Authorization": SIMFIN_API_KEY
    }
    url = f"{SIMFIN_BASE_URL}v3/companies/statements/verbose?ticker={symbol}&statements={statement_type}&period=q1,q2,q3,q4&fyear={year}"
    response = requests.get(url, headers=headers)
    data = response.json()
    df = simfin_verbose_to_df(data)
    if df.empty:
        print(f"{symbol}: no {statement_type} data returned for {year}")
        return
    today_str = date.today().strftime("%Y_%m_%d")
    fundamentals_path = (
        data_dir / f"{symbol.lower()}_{statement_type}_{year}_quarter_{today_str}.csv"
    )
    df.to_csv(fundamentals_path, index=False)


"""Bulk-download every SimFin financial statement for all US stocks.

    Uses SimFin's bulk dataset API (one download per statement+variant covers
    every company) instead of per-ticker calls. Covers all three company
    groups -- general, banks, insurance -- so banks/insurers are not dropped.
    Writes one CSV per (dataset, variant) to fundamentals_bulk/.
    """
def download_all_fundamentals():
    sf.set_api_key(SIMFIN_API_KEY)
    sf.set_data_dir("simfin_data")  # library's own zip/csv cache

    data_dir = Path("fundamentals_bulk")
    data_dir.mkdir(parents=True, exist_ok=True)
    today_str = date.today().strftime("%Y_%m_%d")

    bases = ["income", "balance", "cashflow", "derived"]
    groups = ["", "-banks", "-insurance"]
    variants = ["annual", "quarterly", "ttm"]

    for base in bases:
        for group in groups:
            dataset = base + group
            for variant in variants:
                if base == "balance" and variant == "ttm":
                    continue  # balance sheet is a snapshot -- no TTM variant
                try:
                    df = sf.load(dataset=dataset, variant=variant, market="us")
                except Exception as err:
                    print(f"{dataset} {variant}: failed ({err})")
                    continue
                out = data_dir / f"us_{dataset}_{variant}_{today_str}.csv"
                df.to_csv(out, index=False)
                print(f"wrote {out} ({len(df)} rows)")


def main():
    return

if __name__ == "__main__":
    main()
