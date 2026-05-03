"""
Scenario 3 — 200 SMA Crossover Strategy with Monthly DCA.

Same strategy as Scenario 2:
    BUY  when QQQ price crosses **5 %** above the 200-day SMA
    SELL when QQQ price drops  **3 %** below  the 200-day SMA

    Execution: TQQQ (3× leveraged Nasdaq-100)
    Cash parking: SGOV (short-term T-bills)

Additionally, a fixed dollar amount is contributed on the first trading
day of each month into the portfolio (invested into whichever asset the
strategy is currently holding — TQQQ or SGOV).

Before TQQQ existed (pre-Feb 2010) we simulate it as 3× daily returns of
QQQ.  Before SGOV existed (pre-Jun 2020) we use BIL, and before BIL
(pre-May 2007) we synthesise daily T-bill returns from the 13-week yield
(^IRX).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import yfinance as yf


# ── Configuration ─────────────────────────────────────────────────────
SMA_PERIOD = 200
ENTRY_PCT = 0.05  # buy when QQQ close > SMA * (1 + 0.05)
EXIT_PCT = 0.03  # sell when QQQ close < SMA * (1 - 0.03)
START_DATE = "2020-12-07"
INITIAL_CAPITAL = 20000
MONTHLY_CONTRIBUTION = 700.0  # dollars added on the 1st trading day of each month


# ── Data helpers ──────────────────────────────────────────────────────
def _flatten_yf(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten yfinance MultiIndex columns to simple names."""
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


def _fetch(ticker: str, start: str = "2000-01-01") -> pd.DataFrame:
    df = yf.download(ticker, start=start, interval="1d", progress=False)
    df = _flatten_yf(df)
    return df


def _daily_returns(df: pd.DataFrame) -> pd.Series:
    """Close-to-close daily returns."""
    return df["Close"].pct_change()


# ── Build combined daily-return series for the cash leg ───────────────
def _build_cash_returns(qqq_index: pd.DatetimeIndex) -> pd.Series:
    """
    Returns a daily-return Series aligned to *qqq_index* representing
    the T-bill / SGOV parking position.

    Priority (newest first):
        1. SGOV  (Jun 2020 → present)
        2. BIL   (May 2007 → Jun 2020)
        3. ^IRX  synthesised daily return (before May 2007)
    """
    sgov = _fetch("SGOV", start="2020-06-01")
    bil = _fetch("BIL", start="2007-01-01")
    irx = _fetch("^IRX", start="2000-01-01")

    # SGOV & BIL → simple close-to-close returns
    sgov_ret = _daily_returns(sgov).rename("cash_ret")
    bil_ret = _daily_returns(bil).rename("cash_ret")

    # ^IRX is an annualised yield (%). Convert to a daily return.
    irx = _flatten_yf(irx)
    irx_daily = (irx["Close"] / 100 / 252).rename("cash_ret")

    # Layer them: IRX first, then BIL overwrites, then SGOV overwrites
    cash = pd.Series(dtype=float, index=qqq_index, name="cash_ret")
    cash.update(irx_daily)
    cash.update(bil_ret)
    cash.update(sgov_ret)
    cash = cash.fillna(0.0)
    return cash


# ── Build TQQQ daily-return series (real + simulated) ─────────────────
def _build_tqqq_returns(qqq_ret: pd.Series) -> pd.Series:
    """
    Real TQQQ returns where available; simulated 3× QQQ daily returns
    before TQQQ existed (Feb 2010).
    """
    tqqq = _fetch("TQQQ", start="2010-02-01")
    tqqq_ret = _daily_returns(tqqq).rename("tqqq_ret")

    # Simulated 3× before real data exists
    sim = (qqq_ret * 3).rename("tqqq_ret")

    combined = sim.copy()
    combined.update(tqqq_ret)
    return combined


# ── Signal generation ─────────────────────────────────────────────────
def _generate_signals(qqq: pd.DataFrame) -> pd.DataFrame:
    """
    Add SMA, thresholds, and position flag to QQQ DataFrame.

    position: 1 = in TQQQ, 0 = in cash (SGOV)
    """
    df = qqq.copy()
    df["SMA200"] = df["Close"].rolling(SMA_PERIOD).mean()
    df["upper"] = df["SMA200"] * (1 + ENTRY_PCT)
    df["lower"] = df["SMA200"] * (1 - EXIT_PCT)

    # Walk forward to build the position series
    pos = np.zeros(len(df), dtype=int)
    in_position = False
    for i in range(SMA_PERIOD, len(df)):
        if not in_position:
            if df["Close"].iloc[i] > df["upper"].iloc[i]:
                in_position = True
        else:
            if df["Close"].iloc[i] < df["lower"].iloc[i]:
                in_position = False
        pos[i] = int(in_position)

    df["position"] = pos
    return df


# ── Identify first trading day of each month ─────────────────────────
def _monthly_contribution_days(index: pd.DatetimeIndex) -> set:
    """Return a set of dates that are the first trading day of each month."""
    s = index.to_series()
    first_days = s.groupby([s.dt.year, s.dt.month]).first()
    return set(first_days.values)


# ── Back-test engine (day-by-day with DCA) ────────────────────────────
def run_backtest() -> dict:
    """
    Run the full backtest with monthly contributions and return a dict
    with all result DataFrames needed for plotting and statistics.
    """
    # 1. Pull QQQ (signal ticker) — extra years before START for SMA warm-up
    qqq_raw = _fetch("QQQ", start="2000-01-01")
    qqq_signals = _generate_signals(qqq_raw)

    # Trim to the actual start date
    qqq_signals = qqq_signals.loc[START_DATE:]

    # 2. Daily returns for each asset
    qqq_ret = _daily_returns(qqq_raw).reindex(qqq_signals.index).fillna(0.0)
    tqqq_ret = _build_tqqq_returns(qqq_ret).reindex(qqq_signals.index).fillna(0.0)
    cash_ret = _build_cash_returns(qqq_signals.index)

    # 3. Day-by-day simulation with monthly contributions
    position = qqq_signals["position"].values
    dates = qqq_signals.index
    contrib_days = _monthly_contribution_days(dates)

    n = len(dates)
    equity = np.empty(n, dtype=float)
    total_contributed = np.empty(n, dtype=float)
    tqqq_equity = np.empty(n, dtype=float)
    tqqq_contributed = np.empty(n, dtype=float)

    # Day 0: seed with initial capital
    equity[0] = INITIAL_CAPITAL
    total_contributed[0] = INITIAL_CAPITAL
    tqqq_equity[0] = INITIAL_CAPITAL
    tqqq_contributed[0] = INITIAL_CAPITAL

    for i in range(1, n):
        dt = dates[i]

        # --- Strategy equity ---
        # Apply today's return to yesterday's balance
        daily_r = tqqq_ret.iloc[i] if position[i] == 1 else cash_ret.iloc[i]
        equity[i] = equity[i - 1] * (1 + daily_r)
        total_contributed[i] = total_contributed[i - 1]

        # --- TQQQ buy-and-hold equity ---
        tqqq_equity[i] = tqqq_equity[i - 1] * (1 + tqqq_ret.iloc[i])
        tqqq_contributed[i] = tqqq_contributed[i - 1]

        # Add monthly contribution on first trading day of the month
        if dt in contrib_days:
            equity[i] += MONTHLY_CONTRIBUTION
            total_contributed[i] += MONTHLY_CONTRIBUTION
            tqqq_equity[i] += MONTHLY_CONTRIBUTION
            tqqq_contributed[i] += MONTHLY_CONTRIBUTION

    # Wrap into Series
    strat_equity = pd.Series(equity, index=dates, name="strat_equity")
    strat_contributed = pd.Series(total_contributed, index=dates, name="contributed")
    tqqq_eq = pd.Series(tqqq_equity, index=dates, name="tqqq_equity")
    tqqq_contrib = pd.Series(tqqq_contributed, index=dates, name="tqqq_contributed")

    # QQQ buy-and-hold (also with DCA, for a fair comparison)
    qqq_equity_arr = np.empty(n, dtype=float)
    qqq_equity_arr[0] = INITIAL_CAPITAL
    for i in range(1, n):
        qqq_equity_arr[i] = qqq_equity_arr[i - 1] * (1 + qqq_ret.iloc[i])
        if dates[i] in contrib_days:
            qqq_equity_arr[i] += MONTHLY_CONTRIBUTION
    qqq_equity = pd.Series(qqq_equity_arr, index=dates, name="qqq_equity")

    # Strategy daily returns (for drawdown calc — derived from equity)
    strat_daily = strat_equity.pct_change().fillna(0.0)

    # 4. Identify individual trades (entry/exit dates and P&L)
    trades = _extract_trades(qqq_signals, strat_equity)

    return {
        "qqq_signals": qqq_signals,
        "strat_equity": strat_equity,
        "strat_contributed": strat_contributed,
        "tqqq_equity": tqqq_eq,
        "tqqq_contributed": tqqq_contrib,
        "qqq_equity": qqq_equity,
        "strat_daily": strat_daily,
        "tqqq_ret": tqqq_ret,
        "cash_ret": cash_ret,
        "trades": trades,
    }


def _extract_trades(signals: pd.DataFrame, equity: pd.Series) -> pd.DataFrame:
    """Build a trade log from position changes."""
    pos = signals["position"]
    entries = pos[(pos == 1) & (pos.shift(1) == 0)].index
    exits = pos[(pos == 0) & (pos.shift(1) == 1)].index

    records = []
    for entry in entries:
        # Find next exit after this entry
        later_exits = exits[exits > entry]
        if len(later_exits) == 0:
            # Still in trade at end of data
            exit_date = equity.index[-1]
            still_open = True
        else:
            exit_date = later_exits[0]
            still_open = False

        entry_eq = equity.loc[entry]
        exit_eq = equity.loc[exit_date]
        pnl_pct = (exit_eq / entry_eq - 1) * 100
        days_held = (exit_date - entry).days

        records.append(
            {
                "entry": entry,
                "exit": exit_date,
                "days_held": days_held,
                "pnl_pct": pnl_pct,
                "open": still_open,
            }
        )

    return pd.DataFrame(records)


# ── Statistics ────────────────────────────────────────────────────────
def _compute_stats(results: dict) -> dict:
    """Compute key strategy statistics including DCA-aware metrics."""
    eq = results["strat_equity"]
    tqqq_eq = results["tqqq_equity"]
    contrib = results["strat_contributed"]
    tqqq_contrib = results["tqqq_contributed"]
    trades = results["trades"]

    total_invested = contrib.iloc[-1]
    tqqq_total_invested = tqqq_contrib.iloc[-1]

    # Drawdown (on equity curve, which includes contributions)
    running_max = eq.cummax()
    drawdown = (eq - running_max) / running_max
    max_dd = drawdown.min() * 100

    # TQQQ buy & hold drawdown
    tqqq_max = tqqq_eq.cummax()
    tqqq_dd = ((tqqq_eq - tqqq_max) / tqqq_max).min() * 100

    # Simple return on invested capital
    total_return_on_capital = (eq.iloc[-1] / total_invested - 1) * 100
    tqqq_return_on_capital = (tqqq_eq.iloc[-1] / tqqq_total_invested - 1) * 100

    # CAGR (on total equity, not adjusted for DCA — standard approach)
    total_days = (eq.index[-1] - eq.index[0]).days
    total_years = total_days / 365.25

    # Trade stats
    closed_trades = trades[~trades["open"]]
    n_trades = len(closed_trades)
    wins = closed_trades[closed_trades["pnl_pct"] > 0]
    losses = closed_trades[closed_trades["pnl_pct"] <= 0]
    win_rate = len(wins) / n_trades * 100 if n_trades > 0 else 0
    avg_win = wins["pnl_pct"].mean() if len(wins) > 0 else 0
    avg_loss = losses["pnl_pct"].mean() if len(losses) > 0 else 0
    avg_days = closed_trades["days_held"].mean() if n_trades > 0 else 0

    return {
        "total_contributed": total_invested,
        "final_equity": eq.iloc[-1],
        "return_on_capital_pct": total_return_on_capital,
        "tqqq_final_equity": tqqq_eq.iloc[-1],
        "tqqq_return_on_capital_pct": tqqq_return_on_capital,
        "profit": eq.iloc[-1] - total_invested,
        "tqqq_profit": tqqq_eq.iloc[-1] - tqqq_total_invested,
        "max_drawdown": max_dd,
        "tqqq_max_drawdown": tqqq_dd,
        "n_trades": n_trades,
        "win_rate": win_rate,
        "avg_win_pct": avg_win,
        "avg_loss_pct": avg_loss,
        "avg_days_held": avg_days,
        "years": total_years,
        "monthly_contribution": MONTHLY_CONTRIBUTION,
    }


# ── Plotting ──────────────────────────────────────────────────────────
def _plot(results: dict, stats: dict) -> None:
    """Build an interactive plotly figure with equity curves, contributions, and trades."""
    eq = results["strat_equity"]
    tqqq_eq = results["tqqq_equity"]
    qqq_eq = results["qqq_equity"]
    contrib = results["strat_contributed"]
    trades = results["trades"]

    fig = go.Figure()

    # ── Equity curves ────────────────────────────────────────────
    fig.add_trace(
        go.Scatter(
            x=eq.index,
            y=eq.values,
            name="Strategy (TQQQ + SGOV) + DCA",
            line=dict(color="#00c853", width=2.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=tqqq_eq.index,
            y=tqqq_eq.values,
            name="TQQQ Buy & Hold + DCA",
            line=dict(color="#ff1744", width=1.5, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=qqq_eq.index,
            y=qqq_eq.values,
            name="QQQ Buy & Hold + DCA",
            line=dict(color="#2979ff", width=1.5, dash="dash"),
        )
    )
    # Total contributed (cost basis line)
    fig.add_trace(
        go.Scatter(
            x=contrib.index,
            y=contrib.values,
            name="Total Contributed",
            line=dict(color="#ffd600", width=1.5, dash="dashdot"),
        )
    )

    # ── Buy / Sell markers ───────────────────────────────────────
    for _, t in trades.iterrows():
        fig.add_trace(
            go.Scatter(
                x=[t["entry"]],
                y=[eq.loc[t["entry"]]],
                mode="markers",
                marker=dict(
                    symbol="triangle-up",
                    size=12,
                    color="#00c853",
                    line=dict(width=1, color="white"),
                ),
                showlegend=False,
                hovertext=f"BUY {t['entry'].strftime('%Y-%m-%d')}",
            )
        )
        if not t["open"]:
            color = "#00c853" if t["pnl_pct"] > 0 else "#ff1744"
            fig.add_trace(
                go.Scatter(
                    x=[t["exit"]],
                    y=[eq.loc[t["exit"]]],
                    mode="markers",
                    marker=dict(
                        symbol="triangle-down",
                        size=12,
                        color=color,
                        line=dict(width=1, color="white"),
                    ),
                    showlegend=False,
                    hovertext=(
                        f"SELL {t['exit'].strftime('%Y-%m-%d')}"
                        f"  |  {t['pnl_pct']:+.1f}%"
                        f"  |  {t['days_held']}d"
                    ),
                )
            )

    # ── Annotation box with stats ────────────────────────────────
    stat_text = (
        f"<b>Strategy Stats (since {START_DATE})</b><br>"
        f"Monthly DCA: ${stats['monthly_contribution']:,.0f}<br>"
        f"Total Contributed: ${stats['total_contributed']:,.0f}<br>"
        f"Final Equity: ${stats['final_equity']:,.0f}  |  "
        f"TQQQ B&H: ${stats['tqqq_final_equity']:,.0f}<br>"
        f"Profit: ${stats['profit']:,.0f}  |  "
        f"TQQQ B&H Profit: ${stats['tqqq_profit']:,.0f}<br>"
        f"Return on Capital: {stats['return_on_capital_pct']:+.1f}%  |  "
        f"TQQQ B&H: {stats['tqqq_return_on_capital_pct']:+.1f}%<br>"
        f"Max DD: {stats['max_drawdown']:.1f}%  |  "
        f"TQQQ B&H Max DD: {stats['tqqq_max_drawdown']:.1f}%<br>"
        f"Trades: {stats['n_trades']}  |  Win Rate: {stats['win_rate']:.0f}%<br>"
        f"Avg Win: {stats['avg_win_pct']:+.1f}%  |  Avg Loss: {stats['avg_loss_pct']:+.1f}%"
    )
    fig.add_annotation(
        x=0.01,
        y=0.99,
        xref="paper",
        yref="paper",
        text=stat_text,
        showarrow=False,
        font=dict(size=11, family="Consolas, monospace"),
        align="left",
        bgcolor="rgba(30,30,30,0.85)",
        bordercolor="#555",
        borderwidth=1,
        borderpad=8,
        xanchor="left",
        yanchor="top",
    )

    # ── Layout ───────────────────────────────────────────────────
    fig.update_layout(
        title=dict(
            text=(
                "Scenario 3: 200 SMA +5%/-3% Strategy + Monthly DCA<br>"
                f"<sup>Signal: QQQ  |  Execution: TQQQ  |  Cash: SGOV  |  "
                f"DCA: ${MONTHLY_CONTRIBUTION:,.0f}/mo</sup>"
            ),
            x=0.5,
        ),
        yaxis=dict(
            title="Portfolio Value ($)",
            type="log",
            tickprefix="$",
            gridcolor="#333",
        ),
        xaxis=dict(title="Date", gridcolor="#333"),
        template="plotly_dark",
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5,
        ),
        height=750,
        margin=dict(l=80, r=40, t=100, b=60),
    )

    fig.show()


# ── Drawdown subplot ──────────────────────────────────────────────────
def _plot_drawdown(results: dict) -> None:
    """Separate drawdown comparison chart."""
    from plotly.subplots import make_subplots

    eq = results["strat_equity"]
    tqqq_eq = results["tqqq_equity"]

    dd_strat = (eq - eq.cummax()) / eq.cummax() * 100
    dd_tqqq = (tqqq_eq - tqqq_eq.cummax()) / tqqq_eq.cummax() * 100

    fig = make_subplots(rows=1, cols=1)
    fig.add_trace(
        go.Scatter(
            x=dd_strat.index,
            y=dd_strat.values,
            name="Strategy Drawdown",
            fill="tozeroy",
            line=dict(color="#00c853", width=1),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=dd_tqqq.index,
            y=dd_tqqq.values,
            name="TQQQ B&H Drawdown",
            fill="tozeroy",
            line=dict(color="#ff1744", width=1),
        )
    )
    fig.update_layout(
        title="Drawdown Comparison: Strategy vs TQQQ Buy & Hold (with DCA)",
        yaxis_title="Drawdown (%)",
        template="plotly_dark",
        height=400,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
    )
    fig.show()


# ── Trade log ─────────────────────────────────────────────────────────
def _print_trade_log(trades: pd.DataFrame) -> None:
    """Pretty-print the trade log to stdout."""
    print("\n" + "=" * 80)
    print("TRADE LOG")
    print("=" * 80)
    print(
        f"{'#':>3}  {'Entry':>12}  {'Exit':>12}  {'Days':>6}  {'P&L %':>8}  {'Status'}"
    )
    print("-" * 80)
    for i, t in trades.iterrows():
        status = "OPEN" if t["open"] else ("WIN" if t["pnl_pct"] > 0 else "LOSS")
        print(
            f"{i + 1:>3}  {t['entry'].strftime('%Y-%m-%d'):>12}  "
            f"{t['exit'].strftime('%Y-%m-%d'):>12}  "
            f"{t['days_held']:>6}  {t['pnl_pct']:>+7.1f}%  {status}"
        )
    print("=" * 80)


# ── Entry point ───────────────────────────────────────────────────────
def main() -> None:
    print("Fetching data and running backtest...")
    results = run_backtest()
    stats = _compute_stats(results)

    # Print summary to console
    print("\n" + "=" * 64)
    print("Scenario 3: 200 SMA +5%/-3% Strategy + Monthly DCA")
    print(f"Signal: QQQ  |  Execution: TQQQ  |  Cash: SGOV")
    print(f"DCA: ${MONTHLY_CONTRIBUTION:,.0f}/mo  |  Initial: ${INITIAL_CAPITAL:,.0f}")
    print("=" * 64)
    print(f"  {'Total Contributed':30s}: ${stats['total_contributed']:>12,.2f}")
    print(f"  {'Final Equity':30s}: ${stats['final_equity']:>12,.2f}")
    print(f"  {'Profit':30s}: ${stats['profit']:>12,.2f}")
    print(f"  {'Return On Capital Pct':30s}: {stats['return_on_capital_pct']:>+10.2f}%")
    print(f"  {'Tqqq Final Equity':30s}: ${stats['tqqq_final_equity']:>12,.2f}")
    print(f"  {'Tqqq Profit':30s}: ${stats['tqqq_profit']:>12,.2f}")
    print(
        f"  {'Tqqq Return On Capital Pct':30s}: {stats['tqqq_return_on_capital_pct']:>+10.2f}%"
    )
    print(f"  {'Max Drawdown':30s}: {stats['max_drawdown']:>+10.2f}%")
    print(f"  {'Tqqq Max Drawdown':30s}: {stats['tqqq_max_drawdown']:>+10.2f}%")
    print(f"  {'N Trades':30s}: {stats['n_trades']}")
    print(f"  {'Win Rate':30s}: {stats['win_rate']:>+10.2f}%")
    print(f"  {'Avg Win Pct':30s}: {stats['avg_win_pct']:>+10.2f}%")
    print(f"  {'Avg Loss Pct':30s}: {stats['avg_loss_pct']:>+10.2f}%")
    print(f"  {'Avg Days Held':30s}: {stats['avg_days_held']:>10.1f}")
    print(f"  {'Period (years)':30s}: {stats['years']:>10.1f}")
    print("=" * 64)

    _print_trade_log(results["trades"])

    # Interactive plots
    _plot(results, stats)
    _plot_drawdown(results)


if __name__ == "__main__":
    main()
