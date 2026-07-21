import polars as pl
import lzma
import dill as pickle
import pandas as pd
import yfinance as yf
from concurrent.futures import ThreadPoolExecutor
from pytickersymbols import PyTickerSymbols

# Map a Yahoo Finance ticker suffix to its native exchange, best-effort, so
# downstream code (e.g. IBKR contract resolution) knows where each symbol trades.
# A symbol with no suffix is a US listing (NYSE/Nasdaq).
SUFFIX_EXCHANGE = {
    ".DE": "XETRA", ".F": "FRA", ".PA": "EURONEXT_PARIS", ".AS": "EURONEXT_AMSTERDAM",
    ".BR": "EURONEXT_BRUSSELS", ".MC": "BME", ".HE": "HEL", ".ST": "STO",
    ".L": "LSE", ".IL": "LSE_INTL", ".SW": "SIX", ".T": "TSE", ".MI": "BIT",
}

# Fallback currency when the canonical symbol has no matching cross-listing entry.
SUFFIX_CURRENCY = {
    ".DE": "EUR", ".F": "EUR", ".PA": "EUR", ".AS": "EUR", ".BR": "EUR",
    ".MC": "EUR", ".HE": "EUR", ".MI": "EUR", ".ST": "SEK", ".L": "GBP",
    ".IL": "USD", ".SW": "CHF", ".T": "JPY",
}


def _suffix(symbol):
    return "." + symbol.rsplit(".", 1)[1] if "." in symbol else None


"""Infer the native exchange from a Yahoo symbol suffix.

    No suffix, or an unrecognized one (e.g. the '.B' in a US share class like
    BRK.B), is treated as a US listing.
    """
def primary_exchange_for(symbol):
    return SUFFIX_EXCHANGE.get(_suffix(symbol), "US")


def currency_for(symbol):
    """Infer the trading currency from a Yahoo symbol suffix (default -> USD)."""
    return SUFFIX_CURRENCY.get(_suffix(symbol), "USD")


def load_pickle(path):
    with lzma.open(path, "rb") as fp:
        file = pickle.load(fp)
    return file

def save_pickle(path, obj):
    with lzma.open(path, "wb") as fp:
        pickle.dump(obj, fp)

def get_ticker_dfs(data_path):
    tickers, ticker_dfs = load_pickle(data_path)
    return tickers, ticker_dfs


def get_history(ticker, period_start, period_end, granularity="1d", tries=0):
    """Fetch adjusted OHLCV for one ticker from yfinance, indexed by datetime."""
    try:
        df = yf.Ticker(ticker).history(
            start=period_start,
            end=period_end,
            interval=granularity,
            auto_adjust=True,
        ).reset_index()
    except Exception:
        if tries < 5:
            return get_history(ticker, period_start, period_end, granularity, tries + 1)
        return pd.DataFrame()

    df = df.rename(columns={
        "Date": "datetime",
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Volume": "volume",
    })
    if df.empty:
        return pd.DataFrame()

    if df["datetime"].dt.tz is not None:
        df["datetime"] = df["datetime"].dt.tz_localize(None)
    # Keep only OHLCV; yfinance also returns Dividends/Stock Splits and, for
    # fund-like instruments, a Capital Gains column that we don't want.
    df = df.set_index("datetime", drop=True)
    return df[["open", "high", "low", "close", "volume"]]


def get_histories(tickers, period_starts, period_ends, granularity="1d"):
    """Fetch many tickers in parallel; drop the ones that returned no data."""
    dfs = [None] * len(tickers)

    def _helper(i):
        dfs[i] = get_history(
            tickers[i], period_starts[i], period_ends[i], granularity=granularity
        )

    with ThreadPoolExecutor(max_workers=10) as executor:
        executor.map(_helper, range(len(tickers)))

    tickers = [tickers[i] for i in range(len(tickers)) if not dfs[i].empty]
    dfs = [df for df in dfs if not df.empty]
    return tickers, dfs


def build_or_load_ticker_dfs(tickers, start, end, cache_path):
    """Return (tickers, {ticker: df}), loading from the pickle cache if present.

    On a cache miss, fetch every ticker's history in parallel and persist the
    result so the (slow, network-bound) download is paid only once.
    """
    try:
        tickers, ticker_dfs = load_pickle(cache_path)
    except Exception:
        starts = [start] * len(tickers)
        ends = [end] * len(tickers)
        tickers, dfs = get_histories(tickers, starts, ends, granularity="1d")
        ticker_dfs = {ticker: df for ticker, df in zip(tickers, dfs)}
        save_pickle(cache_path, (tickers, ticker_dfs))
    return tickers, ticker_dfs


"""Build the deduped canonical-symbol universe across all target indices.

    Uses each company's canonical (native-exchange) Yahoo symbol -- one per
    company -- which maps cleanly to an IBKR contract. Returns:
      index_universe: {index_name: [symbol, ...]}  (membership, per index)
      symbol_meta:    {symbol: {name, country, currency, isin, primary_exchange}}
      universe:       sorted list of unique symbols
    CAC 40 is not served by pytickersymbols, so it falls back to cac40_tickers.
    """
def get_index_universe(target_indices, cac40_tickers):
    stock_data = PyTickerSymbols()
    index_universe = {}
    symbol_meta = {}

    for index_name in target_indices:
        formatted = index_name.replace("_", " ")
        stocks = list(stock_data.get_stocks_by_index(formatted))

        if not stocks:
            # pytickersymbols has no CAC 40 mapping -- use the hardcoded fallback.
            if formatted.upper().startswith("CAC 40") or index_name == "CAC_40":
                index_universe[index_name] = list(cac40_tickers)
                for sym in cac40_tickers:
                    symbol_meta.setdefault(sym, {
                        "name": None, "country": "France", "currency": "EUR",
                        "isin": None, "primary_exchange": primary_exchange_for(sym),
                    })
            else:
                print(f"warning: no stocks found for {index_name}")
            continue

        symbols = []
        for st in stocks:
            sym = st.get("symbol")
            if not sym:
                continue
            symbols.append(sym)
            if sym not in symbol_meta:
                sym_list = st.get("symbols") or []
                # Match currency to the  symbol's own listing -- the first
                # entry can be a foreign cross-listing (e.g. AAPL lists APC.F/EUR first).
                currency = next(
                    (e.get("currency") for e in sym_list if e.get("yahoo") == sym), None
                ) or currency_for(sym)
                isins = st.get("isins") or []
                symbol_meta[sym] = {
                    "name": st.get("name"),
                    "country": st.get("country"),
                    "currency": currency,
                    "isin": isins[0] if isins else None,
                    "primary_exchange": primary_exchange_for(sym),
                }
        index_universe[index_name] = symbols

    universe = sorted({s for syms in index_universe.values() for s in syms})
    return index_universe, symbol_meta, universe

MASTER_COLUMNS = ["datetime", "open", "high", "low", "close", "volume", "symbol"]

def construct_master_df(ticker_dfs):
    # Select the appropriate schema so stray per-ticker columns (e.g. yfinance's
    # "Capital Gains" on fund-like instruments) don't break the concat.
    processed_dfs = [
        pl.from_pandas(df, include_index=True)
        .with_columns(pl.lit(ticker).alias("symbol"))
        .select(MASTER_COLUMNS)
        for ticker, df in ticker_dfs.items()
    ]
    master_df = pl.concat(processed_dfs)
    return master_df

    