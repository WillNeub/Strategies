"""
momentum_strategy.py
====================
Boilerplate for a cross-sectional equity momentum strategy.

Lookback windows:
  - 1-month  (21 trading days)
  - 3-month  (63 trading days)
  - 12-month (252 trading days) — classic Jegadeesh & Titman (1993)

Strategy logic:
  At every rebalance date (monthly):
    1. Compute momentum scores for each lookback window.
    2. Combine them into a composite score.
    3. Go long the top-N stocks by composite score.
    4. Equal-weight the portfolio and hold until next rebalance.

Dependencies:  pip install yfinance pandas numpy matplotlib scipy
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import yfinance as yf
from scipy.stats import spearmanr
import warnings

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# 0.  CONFIGURATION  — edit these to change the strategy
# ─────────────────────────────────────────────────────────────

# Universe: S&P 500 sector ETFs used as a small proxy universe.
# Replace with a list of individual tickers for a real equity universe.
UNIVERSE = [
    "XLK",  # Technology
    "XLF",  # Financials
    "XLV",  # Health Care
    "XLY",  # Consumer Discretionary
    "XLP",  # Consumer Staples
    "XLE",  # Energy
    "XLI",  # Industrials
    "XLB",  # Materials
    "XLRE", # Real Estate
    "XLU",  # Utilities
    "XLC",  # Communication Services
]

# Benchmark ticker (used for beta/correlation stats)
BENCHMARK = "SPY"

# Backtest date range
START_DATE = "2015-01-01"
END_DATE   = "2024-12-31"

# Lookback windows expressed in TRADING DAYS
# Skip the most recent month (21 days) to avoid short-term reversal
LOOKBACK_1M  = 21   # ~1 calendar month
LOOKBACK_3M  = 63   # ~3 calendar months
LOOKBACK_12M = 252  # ~12 calendar months (skip last 21 days → effective 11M)

SKIP_DAYS    = 21   # short-term reversal skip; 0 = no skip

# Composite score weights (must sum to 1.0)
WEIGHT_1M  = 0.20
WEIGHT_3M  = 0.30
WEIGHT_12M = 0.50

# Portfolio construction
TOP_N            = 4    # number of longs (out of len(UNIVERSE))
REBALANCE_FREQ   = "ME" # "ME" = month-end; "QE" = quarter-end
TRANSACTION_COST = 0.001 # one-way cost per turnover (10 bps)

# ─────────────────────────────────────────────────────────────
# 1.  DATA  — download adjusted close prices
# ─────────────────────────────────────────────────────────────

def download_prices(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """
    Download adjusted-close prices for all tickers in one API call.

    Returns a DataFrame where:
      - rows   = calendar dates
      - columns = ticker symbols
    Missing values are forward-filled (handles non-trading days / gaps).
    """
    raw = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=True,   # adjusts for splits & dividends automatically
        progress=False,
    )["Close"]              # we only need the adjusted close price

    # yfinance returns a single Series when there is only one ticker;
    # convert to a DataFrame for uniform downstream handling
    if isinstance(raw, pd.Series):
        raw = raw.to_frame(name=tickers[0])

    # Forward-fill any gaps (e.g., a ticker listed later than START_DATE)
    prices = raw.ffill()

    # Drop dates where ALL tickers are NaN (e.g., market holidays)
    prices = prices.dropna(how="all")

    print(f"[data] Loaded {prices.shape[1]} tickers, "
          f"{prices.shape[0]} trading days "
          f"({prices.index[0].date()} → {prices.index[-1].date()})")
    return prices


# ─────────────────────────────────────────────────────────────
# 2.  MOMENTUM SIGNALS  — compute raw & composite scores
# ─────────────────────────────────────────────────────────────

def momentum_return(prices: pd.DataFrame,
                    lookback: int,
                    skip: int = 0) -> pd.DataFrame:
    """
    Compute the trailing total return for each ticker over `lookback` trading
    days, skipping the most recent `skip` days to avoid short-term reversal.

    Formula:  price[t - skip]  /  price[t - skip - lookback]  - 1

    Args:
        prices   : DataFrame of adjusted-close prices
        lookback : number of trading days to look back
        skip     : number of recent days to exclude (reversal skip)

    Returns:
        DataFrame of the same shape as `prices` with momentum returns.
        NaN where there is insufficient history.
    """
    # Shift by `skip` so we ignore the most recent `skip` days
    end_price   = prices.shift(skip)              # price at t-skip
    start_price = prices.shift(skip + lookback)   # price at t-skip-lookback

    return (end_price / start_price) - 1          # simple percentage return


def cross_sectional_rank(signals: pd.DataFrame) -> pd.DataFrame:
    """
    Rank each ticker's signal across the universe on each date.
    Ranks are normalised to [0, 1] so different lookbacks are comparable.

    rank = 0  →  worst momentum
    rank = 1  →  best  momentum
    """
    # axis=1 ranks across columns (tickers) for each row (date)
    return signals.rank(axis=1, pct=True)   # pct=True → [0, 1] range


def composite_score(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Build the combined momentum score by:
      1. Computing raw momentum returns for each lookback window.
      2. Cross-sectionally ranking each window.
      3. Taking a weighted average of the ranks.

    This approach reduces sensitivity to outliers and makes the three
    windows directly comparable regardless of their average return levels.
    """
    # --- Raw momentum returns for each lookback window ---
    mom_1m  = momentum_return(prices, LOOKBACK_1M,  skip=0)         # 1-month
    mom_3m  = momentum_return(prices, LOOKBACK_3M,  skip=SKIP_DAYS) # 3-month
    mom_12m = momentum_return(prices, LOOKBACK_12M, skip=SKIP_DAYS) # 12-month

    # --- Cross-sectional ranks (normalised to [0,1]) ---
    rank_1m  = cross_sectional_rank(mom_1m)
    rank_3m  = cross_sectional_rank(mom_3m)
    rank_12m = cross_sectional_rank(mom_12m)

    # --- Weighted composite score ---
    score = (WEIGHT_1M  * rank_1m  +
             WEIGHT_3M  * rank_3m  +
             WEIGHT_12M * rank_12m)

    return score   # higher score = stronger composite momentum


# ─────────────────────────────────────────────────────────────
# 3.  PORTFOLIO CONSTRUCTION  — select & weight holdings
# ─────────────────────────────────────────────────────────────

def build_portfolio(score_row: pd.Series, top_n: int) -> pd.Series:
    """
    Given composite scores for all tickers on a single date, return an
    equal-weight long-only portfolio of the top-N scoring tickers.

    Args:
        score_row : Series indexed by ticker with composite scores
        top_n     : number of tickers to hold

    Returns:
        Series of portfolio weights (sums to 1.0; 0 for non-holdings)
    """
    valid   = score_row.dropna()        # remove tickers with missing scores
    n       = min(top_n, len(valid))    # guard against universe smaller than top_n
    top     = valid.nlargest(n).index   # tickers with the n highest scores
    weights = pd.Series(0.0, index=score_row.index)
    weights[top] = 1.0 / n             # equal weight each long position
    return weights


def get_rebalance_dates(index: pd.DatetimeIndex,
                        freq: str = "ME") -> pd.DatetimeIndex:
    """
    Return the subset of dates in `index` that fall on the last trading day
    of each calendar period (default: month-end).

    We use pandas Period resampling logic so the result contains only dates
    that actually exist in the price index (no weekends / holidays).
    """
    # Create a dummy Series, resample, and take the last observation per period
    dummy  = pd.Series(1, index=index)
    rebal  = dummy.resample(freq).last()
    return rebal.index   # DatetimeIndex of rebalance dates


# ─────────────────────────────────────────────────────────────
# 4.  BACKTESTING ENGINE
# ─────────────────────────────────────────────────────────────

def run_backtest(prices: pd.DataFrame) -> dict:
    """
    Walk-forward backtest for the momentum strategy.

    At each rebalance date:
      - Compute composite momentum scores using prices available up to that date.
      - Select the top-N tickers and assign equal weights.
      - Track daily portfolio returns until the next rebalance date.
      - Deduct transaction costs proportional to turnover.

    Returns a dict with:
      - 'portfolio_returns'  : daily strategy returns (pd.Series)
      - 'portfolio_weights'  : weight DataFrame (one row per rebalance date)
      - 'turnover'           : Series of one-way turnover at each rebalance
    """
    # Compute daily log returns for every ticker
    daily_returns = prices.pct_change()               # simple daily returns

    # Pre-compute composite scores for the full history
    scores = composite_score(prices)                  # shape: (dates, tickers)

    # Identify rebalance dates
    rebal_dates = get_rebalance_dates(prices.index, REBALANCE_FREQ)

    # Containers for results
    port_returns  = pd.Series(dtype=float, name="strategy")
    weights_hist  = {}           # date → weight Series
    turnover_hist = {}           # date → turnover scalar
    prev_weights  = pd.Series(0.0, index=prices.columns)  # start with no holdings

    for i, rebal_date in enumerate(rebal_dates):

        # --- Skip dates before we have enough history for the longest window ---
        min_history = LOOKBACK_12M + SKIP_DAYS
        if prices.index.get_loc(rebal_date) < min_history:
            continue

        # --- Determine the NEXT rebalance date (hold until then) ---
        if i + 1 < len(rebal_dates):
            next_rebal = rebal_dates[i + 1]
        else:
            break   # no more holding periods after the last rebalance

        # --- Build new weights from scores on the rebalance date ---
        score_today    = scores.loc[rebal_date]       # ticker scores on this date
        new_weights    = build_portfolio(score_today, TOP_N)

        # --- Compute turnover (sum of absolute weight changes) ---
        turnover       = (new_weights - prev_weights).abs().sum() / 2.0
        turnover_hist[rebal_date] = turnover

        # --- Store the weights for analysis ---
        weights_hist[rebal_date] = new_weights

        # --- Slice the daily returns for the upcoming holding period ---
        # Include the day AFTER rebalance through next rebalance date
        holding_mask  = (prices.index > rebal_date) & (prices.index <= next_rebal)
        period_rets   = daily_returns.loc[holding_mask]   # (days × tickers)

        # --- Portfolio return each day = sum(weight_i × return_i) ---
        # Transaction cost is amortised on the first day of the holding period
        period_port   = (period_rets * new_weights).sum(axis=1)

        # Subtract one-way transaction cost on the rebalance day
        if not period_port.empty:
            period_port.iloc[0] -= turnover * TRANSACTION_COST

        port_returns  = pd.concat([port_returns, period_port])
        prev_weights  = new_weights   # carry weights forward for next turnover calc

    # Assemble outputs
    weights_df = pd.DataFrame(weights_hist).T   # rows=dates, cols=tickers
    turnover_s = pd.Series(turnover_hist, name="turnover")

    print(f"[backtest] {len(weights_hist)} rebalance periods, "
          f"avg turnover = {turnover_s.mean():.1%}")

    return {
        "portfolio_returns": port_returns,
        "portfolio_weights": weights_df,
        "turnover":          turnover_s,
    }


# ─────────────────────────────────────────────────────────────
# 5.  PERFORMANCE ANALYTICS
# ─────────────────────────────────────────────────────────────

def performance_stats(returns: pd.Series,
                      benchmark_returns: pd.Series,
                      label: str = "Strategy") -> pd.DataFrame:
    """
    Compute a standard set of risk/return metrics.

    Args:
        returns           : daily strategy returns
        benchmark_returns : daily benchmark returns (for alpha/beta/IR)
        label             : display name for the strategy

    Returns:
        Single-row DataFrame with all metrics.
    """
    ann_factor = 252   # trading days per year

    # Align strategy and benchmark to the same dates
    rets, bmk = returns.align(benchmark_returns, join="inner")

    # --- Cumulative & annualised return ---
    cum_return  = (1 + rets).prod() - 1                 # total period return
    n_years     = len(rets) / ann_factor
    cagr        = (1 + cum_return) ** (1 / n_years) - 1 # compound annual growth rate

    # --- Volatility ---
    ann_vol     = rets.std() * np.sqrt(ann_factor)       # annualised std dev

    # --- Sharpe ratio (assume risk-free rate ≈ 0 for simplicity) ---
    sharpe      = cagr / ann_vol if ann_vol != 0 else np.nan

    # --- Maximum drawdown ---
    wealth      = (1 + rets).cumprod()                   # cumulative wealth index
    peak        = wealth.cummax()                        # running maximum
    drawdown    = (wealth - peak) / peak                 # daily drawdown series
    max_dd      = drawdown.min()                         # worst drawdown

    # --- Calmar ratio (CAGR / |MaxDD|) ---
    calmar      = cagr / abs(max_dd) if max_dd != 0 else np.nan

    # --- Hit rate (% of positive return days) ---
    hit_rate    = (rets > 0).mean()

    # --- Beta and Alpha vs benchmark ---
    cov_matrix  = np.cov(rets, bmk)
    beta        = cov_matrix[0, 1] / cov_matrix[1, 1]   # Cov(R,Bmk)/Var(Bmk)
    bmk_cagr    = (1 + (1 + bmk).prod() - 1) ** (1 / n_years) - 1
    alpha       = cagr - (beta * bmk_cagr)               # Jensen's alpha

    # --- Information ratio (active return / tracking error) ---
    active      = rets - bmk
    ir          = (active.mean() * ann_factor) / (active.std() * np.sqrt(ann_factor))

    # --- Spearman rank IC (rank correlation between signal and next-day return) ---
    # Note: a full IC time-series analysis belongs in a separate function
    ic          = np.nan   # placeholder — see ic_analysis() below

    stats = {
        "Label":            label,
        "CAGR":             f"{cagr:.2%}",
        "Ann. Vol":         f"{ann_vol:.2%}",
        "Sharpe":           f"{sharpe:.2f}",
        "Max Drawdown":     f"{max_dd:.2%}",
        "Calmar":           f"{calmar:.2f}",
        "Hit Rate":         f"{hit_rate:.2%}",
        "Beta":             f"{beta:.2f}",
        "Alpha":            f"{alpha:.2%}",
        "Info. Ratio":      f"{ir:.2f}",
        "Cum. Return":      f"{cum_return:.2%}",
    }
    return pd.DataFrame([stats])


def ic_analysis(scores: pd.DataFrame,
                forward_returns: pd.DataFrame,
                horizon: int = 21) -> pd.Series:
    """
    Compute the Information Coefficient (IC) time series.

    IC = Spearman rank correlation between:
      - composite score at date t
      - forward return from t to t+horizon

    A positive mean IC confirms the signal predicts returns.
    """
    ic_series = {}
    fwd = forward_returns.shift(-horizon)   # align forward returns to signal date

    for date in scores.index:
        if date not in fwd.index:
            continue
        sig = scores.loc[date].dropna()
        ret = fwd.loc[date].dropna()
        common = sig.index.intersection(ret.index)
        if len(common) < 4:                 # need at least 4 obs for correlation
            continue
        corr, _ = spearmanr(sig[common], ret[common])
        ic_series[date] = corr

    ic_ts = pd.Series(ic_series, name="IC")
    print(f"[IC]  Mean IC = {ic_ts.mean():.4f}  |  "
          f"IC > 0 on {(ic_ts > 0).mean():.1%} of dates  |  "
          f"ICIR = {ic_ts.mean()/ic_ts.std():.2f}")
    return ic_ts


# ─────────────────────────────────────────────────────────────
# 6.  VISUALISATION
# ─────────────────────────────────────────────────────────────

def plot_results(port_returns:  pd.Series,
                 bench_returns: pd.Series,
                 weights:       pd.DataFrame,
                 turnover:      pd.Series,
                 ic_ts:         pd.Series) -> None:
    """
    Generate a 4-panel dashboard:
      1. Cumulative wealth (strategy vs benchmark)
      2. Rolling 12-month Sharpe ratio
      3. Portfolio weights over time (stacked area)
      4. IC time series with rolling mean
    """
    fig, axes = plt.subplots(4, 1, figsize=(12, 18),
                             gridspec_kw={"hspace": 0.45})
    fig.suptitle("Momentum Factor Strategy — Backtest Results",
                 fontsize=14, fontweight="bold")

    # --- Panel 1: Cumulative Wealth ---
    ax1 = axes[0]
    cum_strat = (1 + port_returns).cumprod()
    cum_bench = (1 + bench_returns.reindex(port_returns.index).ffill()).cumprod()
    ax1.plot(cum_strat.index, cum_strat, label="Momentum Strategy", linewidth=1.5)
    ax1.plot(cum_bench.index, cum_bench, label="Benchmark (SPY)",   linewidth=1.2,
             linestyle="--", color="grey")
    ax1.set_title("Cumulative Wealth  (rebased to 1.0)")
    ax1.set_ylabel("Wealth Index")
    ax1.legend(fontsize=8)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax1.grid(alpha=0.3)

    # --- Panel 2: Rolling 12-Month Sharpe ---
    ax2 = axes[1]
    roll_window = 252   # 1-year rolling window
    roll_sharpe = (
        port_returns.rolling(roll_window).mean() /
        port_returns.rolling(roll_window).std()
    ) * np.sqrt(252)    # annualise
    ax2.plot(roll_sharpe.index, roll_sharpe, color="steelblue", linewidth=1.2)
    ax2.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax2.set_title("Rolling 12-Month Sharpe Ratio")
    ax2.set_ylabel("Sharpe")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax2.grid(alpha=0.3)

    # --- Panel 3: Portfolio Weights (stacked area) ---
    ax3 = axes[2]
    weights.plot.area(ax=ax3, stacked=True, alpha=0.75, legend=True)
    ax3.set_title("Portfolio Weights at Each Rebalance")
    ax3.set_ylabel("Weight")
    ax3.set_ylim(0, 1)
    ax3.legend(fontsize=7, ncol=3, loc="upper left")
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax3.grid(alpha=0.3)

    # --- Panel 4: Information Coefficient ---
    ax4 = axes[3]
    ax4.bar(ic_ts.index, ic_ts, color=["green" if v > 0 else "red" for v in ic_ts],
            alpha=0.5, width=20, label="Monthly IC")
    ic_roll = ic_ts.rolling(12).mean()   # 12-month rolling average IC
    ax4.plot(ic_roll.index, ic_roll, color="navy", linewidth=1.4, label="12M Rolling Mean")
    ax4.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax4.set_title("Information Coefficient (Spearman IC) — 1-Month Forward Return")
    ax4.set_ylabel("IC")
    ax4.legend(fontsize=8)
    ax4.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax4.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("momentum_backtest.png", dpi=150, bbox_inches="tight")
    print("[plot] Saved momentum_backtest.png")
    plt.show()


# ─────────────────────────────────────────────────────────────
# 7.  MAIN  — wire everything together
# ─────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Momentum Factor Strategy  |  Backtest")
    print("=" * 60)

    # ── Step 1: Download price data ──────────────────────────
    all_tickers = UNIVERSE + [BENCHMARK]
    prices_all  = download_prices(all_tickers, START_DATE, END_DATE)

    # Separate the universe prices from the benchmark
    prices_univ = prices_all[UNIVERSE]          # tickers we trade
    prices_bmk  = prices_all[BENCHMARK]         # benchmark for comparison

    # ── Step 2: Run the backtest ─────────────────────────────
    results       = run_backtest(prices_univ)
    port_returns  = results["portfolio_returns"]
    weights_df    = results["portfolio_weights"]
    turnover_s    = results["turnover"]

    # ── Step 3: Benchmark daily returns ─────────────────────
    bench_returns = prices_bmk.pct_change().dropna()

    # ── Step 4: Performance statistics ──────────────────────
    stats = performance_stats(port_returns, bench_returns, label="Momentum Strategy")
    print("\n── Performance Statistics ──────────────────────────")
    print(stats.to_string(index=False))

    # ── Step 5: IC analysis ──────────────────────────────────
    scores      = composite_score(prices_univ)         # recompute full score history
    fwd_returns = prices_univ.pct_change()             # daily returns for IC target
    ic_ts       = ic_analysis(scores, fwd_returns, horizon=21)

    # ── Step 6: Turnover summary ─────────────────────────────
    print(f"\n── Turnover ────────────────────────────────────────")
    print(f"  Avg one-way turnover per rebalance : {turnover_s.mean():.1%}")
    print(f"  Annualised turnover (×12 rebal/yr) : {turnover_s.mean()*12:.1%}")

    # ── Step 7: Plot dashboard ───────────────────────────────
    plot_results(port_returns, bench_returns, weights_df, turnover_s, ic_ts)

    print("\nDone.")


if __name__ == "__main__":
    main()
