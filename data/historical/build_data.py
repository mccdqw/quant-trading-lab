from datetime import datetime
import polars as pl
from processor import (
    get_index_universe,
    build_or_load_ticker_dfs,
    construct_master_df,
)


def main():
    # The exact list of indices you found
    target_indices = [
        'AEX', 'BEL 20', 'CAC_40', 'CAC Mid 60', 'DAX', 'DOW JONES',
        'EURO STOXX 50', 'FTSE 100', 'IBEX 35', 'MDAX', 'NASDAQ 100',
        'NIKKEI 225', 'OMX Helsinki 25', 'OMX Stockholm 30', 'SDAX',
        'S&P 100', 'S&P 500', 'S&P 600', 'Switzerland 20', 'TecDAX'
    ]

    # pytickersymbols has no CAC 40 mapping, so supply its constituents directly.
    cac40_tickers = [
        'AIR.PA', 'AI.PA', 'ALO.PA', 'MT.PA', 'CS.PA', 'BNP.PA', 'EN.PA', 'CAP.PA',
        'CA.PA', 'ACA.PA', 'BN.PA', 'DSY.PA', 'EDEN.PA', 'ENGI.PA', 'EL.PA', 'ERF.PA',
        'RMS.PA', 'KER.PA', 'LR.PA', 'OR.PA', 'MC.PA', 'ML.PA', 'ORA.PA', 'RI.PA',
        'PUB.PA', 'RNO.PA', 'SAF.PA', 'SGO.PA', 'SAN.PA', 'SU.PA', 'GLE.PA', 'STMPA.PA',
        'TEF.PA', 'HO.PA', 'TTE.PA', 'URW.PA', 'VIE.PA', 'DG.PA', 'VIV.PA', 'WLN.PA'
    ]

    # 1. Resolve every index to its canonical native-exchange symbols and dedupe.
    print("Mapping indices to Yahoo Finance tickers...")
    index_universe, symbol_meta, universe = get_index_universe(target_indices, cac40_tickers)
    for name, syms in index_universe.items():
        print(f"  {name}: {len(syms)} tickers")
    print(f"Unique symbols across all indices: {len(universe)}")

    # 2. Fetch (or load cached) daily OHLCV for the whole universe.
    period_start = datetime(2010, 1, 1)
    period_end = datetime.now()
    tickers, ticker_dfs = build_or_load_ticker_dfs(
        universe, period_start, period_end, "all_indices_dataset.obj"
    )
    print(f"Symbols with price data: {len(tickers)} / {len(universe)}")

    # 3. Concatenate into one master dataframe and persist it.
    master_df = construct_master_df(ticker_dfs)
    master_df.write_parquet("all_indices_price_data.parquet")

    # 4. Save index membership (long form) and per-symbol metadata for IBKR use.
    membership = pl.DataFrame(
        [(sym, idx) for idx, syms in index_universe.items() for sym in syms],
        schema=["symbol", "index"],
        orient="row",
    )
    membership.write_parquet("index_membership.parquet")

    metadata = pl.DataFrame(
        [{"symbol": sym, **meta} for sym, meta in symbol_meta.items()]
    )
    metadata.write_parquet("symbol_metadata.parquet")

    print(
        f"Wrote all_indices_price_data.parquet ({master_df.height} rows), "
        f"index_membership.parquet ({membership.height} rows), "
        f"symbol_metadata.parquet ({metadata.height} rows)."
    )


if __name__ == "__main__":
    main()
