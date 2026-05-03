"""
Scenario 1 — Buy-and-hold the Nasdaq-100 (QQQ) at various leverage levels.

Prints a table of cumulative returns across 6mo, 1yr, 2yr, 3yr, 5yr, and
10yr horizons for leverage multiples 1x through 5x.
"""

from portfolio import Portfolio, Position


def main() -> None:
    # Single position: 100 % allocation to QQQ (Nasdaq-100 ETF)
    positions = [Position(ticker="QQQ", amount=10_000)]

    portfolio = Portfolio(positions)
    returns_table = portfolio.build_returns_table()

    print("=" * 64)
    print("Scenario 1: Buy & Hold Nasdaq-100 (QQQ)")
    print("Cumulative returns (%) at different leverage levels")
    print("=" * 64)
    print(returns_table.to_string(float_format="{:+.2f}%".format))
    print("=" * 64)


if __name__ == "__main__":
    main()
