from typing import Optional
from schemas import PriceData, PriceRow
from stockdex import Ticker
import pandas as pd


class Data:
    def __init__(self, tickers: list[str]) -> None:
        """
        Initialize the Returns class with a list of stock symbols.
        """
        self.tickers: list[str] = tickers

    @staticmethod
    def get_pct(now_price: float, past_price: float) -> str:
        pct = ((now_price - past_price) / past_price) * 100
        color = "green" if pct >= 0 else "red"
        return f"[{color}]{pct:+.2f}%[/]"

    @staticmethod
    def get_historical(df: pd.DataFrame, days: int) -> Optional[float]:
        return df["close"].iloc[-days] if len(df) >= days else None

    @staticmethod
    def get_daily_returns(df: pd.DataFrame) -> pd.DataFrame:
        df["returns"] = (df["close"] - df["open"]) / df["open"]
        return df

    @staticmethod
    def apply_leverage(df: pd.DataFrame, leverage: int) -> pd.DataFrame:
        df["leveraged_returns"] = df["returns"] * leverage
        return df

    @staticmethod
    def validate_price_data(symbol: str, df: pd.DataFrame) -> PriceData:
        """
        Validate a price DataFrame against the PriceData schema.
        Raises ValidationError if the data does not conform.
        """
        rows = [
            PriceRow(
                timestamp=row.Index,
                open=row.open,
                high=row.high,
                low=row.low,
                close=row.close,
                volume=None if pd.isna(row.volume) else int(row.volume),
            )
            for row in df.itertuples()
        ]
        return PriceData(symbol=symbol, rows=rows)
