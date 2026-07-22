import lzma
import dill as pickle
import pandas as pd
import numpy as np
import random
from copy import deepcopy
import time
from functools import wraps

def timeme(func):
    @wraps(func)
    def timediff(*args, **kwargs):
        a = time.time()
        result = func(*args, **kwargs)
        b = time.time()
        print(f"@timeme: {func.__name__} took {b-a} seconds")
        return result
    return timediff

def load_pickle(path):
    with lzma.open(path, "rb") as fp:
        file = pickle.load(fp)
    return file

def save_pickle(path, obj):
    with lzma.open(path, "wb") as fp:
        pickle.dump(obj, fp)

def get_pnl_stats(date, prev, portfolio_df, insts, idx, dfs):
    day_pnl = 0
    nominal_return = 0
    for inst in insts:
        units = portfolio_df.at[idx - 1, "{} units".format(inst)]
        if units != 0:
            delta = dfs[inst].at[date, "close"] - dfs[inst].at[prev, "close"]
            inst_pnl = delta * units
            day_pnl += inst_pnl
            nominal_return += portfolio_df.at[idx - 1, "{} w".format(inst)] * dfs[inst].at[date, "return"]
    capital_return = nominal_return * portfolio_df.at[idx - 1, "leverage"]
    portfolio_df.at[idx, "capital"] = portfolio_df.at[idx - 1, "capital"] + day_pnl
    portfolio_df.at[idx, "day_pnl"] = day_pnl
    portfolio_df.at[idx, "nominal_return"] = nominal_return
    portfolio_df.at[idx, "capital_return"] = capital_return
    return day_pnl, capital_return

class AbstractImplementationException(Exception):
    pass

class Alpha():

    def __init__(self, insts, dfs, start, end, portfolio_vol=0.20):
        self.insts = insts
        self.dfs = deepcopy(dfs)
        self.start = start
        self.end = end
        self.portfolio_vol = portfolio_vol

    def init_portfolio_settings(self, trade_range):
        portfolio_df = pd.DataFrame(index=trade_range)\
            .reset_index()\
            .rename(columns={"index":"datetime"})
        portfolio_df.at[0, "capital"] = 10000
        portfolio_df.at[0, "day_pnl"] = 0.0
        portfolio_df.at[0, "capital_return"] = 0.0
        portfolio_df.at[0, "nominal_return"] = 0.0
        return portfolio_df

    def pre_compute(self, trade_range):
        pass

    def post_compute(self, trade_range):
        pass

    def compute_signal_distribution(self, eligibles, date):
        raise AbstractImplementationException("no concrete implementation for signal generation")


    def compute_meta_info(self, trade_range):
        self.pre_compute(trade_range=trade_range)

        def is_any_one(x):
            return int(np.any(x))

        for inst in self.insts:
            df = pd.DataFrame(index=trade_range)
            # keeping it a simple calculation using historical vol for now
            inst_vol = ((self.dfs[inst]["close"] / self.dfs[inst]["close"].shift(1)) - 1).rolling(30).std()
            self.dfs[inst] = df.join(self.dfs[inst]).ffill().bfill()
            self.dfs[inst]["return"] = (self.dfs[inst]["close"] / self.dfs[inst]["close"].shift(1)) - 1
            self.dfs[inst]["vol"] = inst_vol
            self.dfs[inst]["vol"] = self.dfs[inst]["vol"].ffill().fillna(0)
            self.dfs[inst]["vol"] = np.where(self.dfs[inst]["vol"] < 0.005, 0.005, self.dfs[inst]["vol"])
            sampled = self.dfs[inst]["close"] != self.dfs[inst]["close"].shift(1).bfill()
            eligible = sampled.rolling(5).apply(is_any_one, raw=True).fillna(0)
            self.dfs[inst]["eligible"] = eligible.astype(int) & (self.dfs[inst]["close"] > 0).astype(int)
        
        self.post_compute(trade_range=trade_range)
        return
    
    def get_strat_scalar(self, target_vol, ewmas, ewstrats):
        ann_realized_vol = np.sqrt(ewmas[-1] * 252)
        return target_vol / ann_realized_vol * ewstrats[-1]

    @timeme
    def run_simulation(self):
        print('running sim')
        date_range = pd.date_range(start=self.start, end=self.end, freq="D")
        self.compute_meta_info(trade_range=date_range)

        portfolio_df = self.init_portfolio_settings(trade_range=date_range)

        self.ewmas, self.ewstrats = [0.01], [1]
        self.strat_scalars = []
        
        for i in portfolio_df.index:
            date = portfolio_df.at[i, "datetime"]

            eligibles = [inst for inst in self.insts if self.dfs[inst].at[date, "eligible"]]
            non_eligibles = [inst for inst in self.insts if inst not in eligibles]
            strat_scalar = 2

            if i != 0:
                date_prev = portfolio_df.at[i-1, "datetime"]

                strat_scalar = self.get_strat_scalar(
                    target_vol=self.portfolio_vol,
                    ewmas=self.ewmas,
                    ewstrats=self.ewstrats
                )

                day_pnl, capital_return = get_pnl_stats(
                    date=date,
                    prev=date_prev,
                    portfolio_df=portfolio_df,
                    insts=self.insts,
                    idx=i,
                    dfs=self.dfs
                )

                # σ²_t = λσ²_{t-1} + (1-λ)r²_t with λ = 0.94 for daily data
                self.ewmas.append(0.06 * (capital_return**2) + 0.94 * self.ewmas[-1] if capital_return != 0 else self.ewmas[-1])
                self.ewstrats.append(0.06 * strat_scalar + 0.94 * self.ewstrats[-1] if capital_return != 0 else self.ewstrats[-1])

            self.strat_scalars.append(strat_scalar)
            forecasts, forecast_chips = self.compute_signal_distribution(eligibles, date)

            for inst in non_eligibles:
                portfolio_df.at[i, "{} w".format(inst)] = 0
                portfolio_df.at[i, "{} units".format(inst)] = 0

            vol_target = (self.portfolio_vol / np.sqrt(252)) * portfolio_df.at[i, "capital"]
            
            nominal_total = 0
            for inst in eligibles:
                forecast = forecasts[inst]
                scaled_forecast = forecast / forecast_chips if forecast_chips != 0 else 0

                position = scaled_forecast \
                    * strat_scalar \
                    * vol_target \
                    / (self.dfs[inst].at[date, "vol"] * self.dfs[inst].at[date, "close"])


                portfolio_df.at[i, inst + " units"] = position
                nominal_total += abs(position * self.dfs[inst].at[date, "close"])

            for inst in eligibles:
                units = portfolio_df.at[i, inst + " units"]
                nominal_inst = units * self.dfs[inst].at[date, "close"]
                inst_w = nominal_inst / nominal_total
                portfolio_df.at[i, inst + " w"] = inst_w

            portfolio_df.at[i, "nominal"] = nominal_total
            portfolio_df.at[i, "leverage"] = nominal_total / portfolio_df.at[i, "capital"]

        return portfolio_df.set_index("datetime", drop=True)
    
from collections import defaultdict    
class Portfolio(Alpha):

    def __init__(self, insts, dfs, start, end, stratdfs):
        super().__init__(insts, dfs, start, end)
        self.stratdfs=stratdfs

    def post_compute(self, trade_range):
        self.positions = {}
        for inst in self.insts:
            inst_weights = pd.DataFrame(index=trade_range)
            for i in range(len(self.stratdfs)):
                inst_weights[i] = self.stratdfs[i]["{} w".format(inst)] \
                    * self.stratdfs[i]["leverage"]
                inst_weights[i] = inst_weights[i].ffill().fillna(0.0)
            self.positions[inst] = inst_weights

    def compute_signal_distribution(self, eligibles, date):
        forecasts = defaultdict(float)
        for inst in self.insts:
            for i in range(len(self.stratdfs)):
                # risk parity allocation
                forecasts[inst] += self.positions[inst].at[date, i] * (1/len(self.stratdfs))
        return forecasts, np.sum(np.abs(list(forecasts.values())))