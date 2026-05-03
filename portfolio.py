import numpy as np
import pandas as pd
from pydantic import BaseModel, field_validator
from stockdex import Ticker

from data_pull import Data
from schemas import PriceData


class Position(BaseModel):
    """A single portfolio position: a ticker and a dollar amount invested."""

    ticker: str
    amount: float

    @field_validator("ticker")
    @classmethod
    def ticker_not_empty(cls, v: str) -> str:
        v = v.strip().upper()
        if not v:
            raise ValueError("Ticker symbol must not be empty")
        return v

    @field_validator("amount")
    @classmethod
    def amount_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError(f"Amount must be positive, got {v}")
        return v


# Mapping from human-readable horizon label to the approximate number of
# trading days and the Yahoo API range string needed to pull enough data.
HORIZONS: dict[str, dict] = {
    "6mo": {"trading_days": 126},
    "1yr": {"trading_days": 252},
    "2yr": {"trading_days": 504},
    "3yr": {"trading_days": 756},
    "5yr": {"trading_days": 1260},
    "10yr": {"trading_days": 2520},
}

DEFAULT_LEVERAGE_LEVELS: list[int] = [1, 2, 3, 4, 5]


class Portfolio:
    """
    Takes a list of positions (ticker + dollar amount) and produces a
    DataFrame showing portfolio returns at various time horizons and
    leverage levels.

    Rows  = leverage multipliers (1x, 2x, 3x …)
    Cols  = time horizons (6mo, 1yr, 2yr, 3yr, 5yr, 10yr)
    """

    def __init__(
        self,
        positions: list[Position],
        leverage_levels: list[int] | None = None,
    ) -> None:
        self.positions = positions
        self.leverage_levels = leverage_levels or DEFAULT_LEVERAGE_LEVELS

        total_invested = sum(p.amount for p in self.positions)
        self.weights: dict[str, float] = {
            p.ticker: p.amount / total_invested for p in self.positions
        }

        # Will be populated by _pull_data()
        self._price_frames: dict[str, pd.DataFrame] = {}

    # ------------------------------------------------------------------
    # Data pulling
    # ------------------------------------------------------------------
    def _pull_data(self) -> None:
        """
        Pull 10 years of daily price data for every ticker in the
        portfolio.  Validates each result through the PriceData schema
        and computes daily returns via Data helpers.
        """
        for pos in self.positions:
            ticker_obj = Ticker(ticker=pos.ticker)
            df = ticker_obj.yahoo_api_price(range="10y", dataGranularity="1d")

            # Validate through the pydantic model
            df_for_validation = df.copy()
            df_for_validation.index = pd.to_datetime(df["timestamp"])
            Data.validate_price_data(pos.ticker, df_for_validation)

            # Compute daily returns (close - open) / open
            df = Data.get_daily_returns(df)

            self._price_frames[pos.ticker] = df

    # ------------------------------------------------------------------
    # Return calculation helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _cumulative_return(daily_returns: pd.Series, n_days: int) -> float:
        """
        Compound the last *n_days* of daily returns into a single
        cumulative return.  Returns NaN when there is not enough data.
        """
        if len(daily_returns) < n_days:
            return np.nan
        window = daily_returns.iloc[-n_days:]
        return float(np.prod(1 + window) - 1)

    def _weighted_cumulative_return(self, n_days: int) -> float:
        """
        Compute the weight-averaged cumulative return across all
        positions for a given number of trading days.
        """
        portfolio_return = 0.0
        for ticker, weight in self.weights.items():
            daily_ret = self._price_frames[ticker]["returns"].dropna()
            cum_ret = self._cumulative_return(daily_ret, n_days)
            portfolio_return += weight * cum_ret
        return portfolio_return

    def _weighted_leveraged_return(self, n_days: int, leverage: int) -> float:
        """
        Compute the weight-averaged *leveraged* cumulative return.
        Leverage is applied at the daily level before compounding —
        this mirrors how a leveraged ETF works.
        """
        portfolio_return = 0.0
        for ticker, weight in self.weights.items():
            daily_ret = self._price_frames[ticker]["returns"].dropna()
            leveraged_daily = daily_ret * leverage
            cum_ret = self._cumulative_return(leveraged_daily, n_days)
            portfolio_return += weight * cum_ret
        return portfolio_return

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def build_returns_table(self) -> pd.DataFrame:
        """
        Pull data (if not already cached) and return a DataFrame:

            Rows  → leverage levels  (e.g. 1x, 2x, 3x, 4x, 5x)
            Cols  → time horizons    (6mo, 1yr, 2yr, 3yr, 5yr, 10yr)

        Values are cumulative percentage returns.
        """
        if not self._price_frames:
            self._pull_data()

        results: dict[str, list[float]] = {h: [] for h in HORIZONS}

        for lev in self.leverage_levels:
            for horizon, meta in HORIZONS.items():
                n_days = meta["trading_days"]
                cum_ret = self._weighted_leveraged_return(n_days, lev)
                results[horizon].append(cum_ret * 100)  # as percentage

        index_labels = [f"{lev}x" for lev in self.leverage_levels]
        df = pd.DataFrame(results, index=index_labels)
        df.index.name = "leverage"
        return df
