from datetime import datetime
from typing import Optional
from pydantic import BaseModel, field_validator, FieldValidationInfo

class PriceRow(BaseModel):
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: Optional[int] = None

    @field_validator("open", "high", "low", "close")
    @classmethod
    def must_be_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError(f"Price must be positive, got {v}")
        return v

    @field_validator("high")
    @classmethod
    def high_gte_low(cls, v: float, info: FieldValidationInfo) -> float:
        low = info.data.get("low")
        if low is not None and v < low:
            raise ValueError(f"high ({v}) must be >= low ({low})")
        return v

    @field_validator("volume")
    @classmethod
    def volume_non_negative(cls, v: Optional[int]) -> Optional[int]:
        if v is not None and v < 0:
            raise ValueError(f"Volume must be non-negative, got {v}")
        return v


class PriceData(BaseModel):
    symbol: str
    rows: list[PriceRow]

    @field_validator("symbol")
    @classmethod
    def symbol_not_empty(cls, v: str) -> str:
        v = v.strip().upper()
        if not v:
            raise ValueError("Ticker symbol must not be empty")
        return v

    @field_validator("rows")
    @classmethod
    def rows_not_empty(cls, v: list[PriceRow]) -> list[PriceRow]:
        if not v:
            raise ValueError("Price data must contain at least one row")
        return v
