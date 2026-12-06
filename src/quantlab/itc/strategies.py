"""Into The Cryptoverse (ITC) Dynamic DCA Backtester, Exit Strategy Ladder & MPT Portfolio Optimizer."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from quantlab.data.itc_providers import ITC_WATCHLIST
from quantlab.data.loader import DataProvider, fetch_ohlcv
from quantlab.indicators.itc_cycle import (
    compute_price_risk_components,
    project_risk_price_levels,
)
from quantlab.indicators.registry import OHLCVInputs

# Canonical 10-decile ITC Risk Band Multipliers (0.0-0.1 .. 0.9-1.0)
DEFAULT_DCA_BUY_MULTIPLIERS: tuple[float, ...] = (5.0, 4.0, 3.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
DEFAULT_DCA_SELL_FRACTIONS: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.10, 0.20, 0.30)

# Approximate relative market-cap weights for ITC default crypto watchlist
_DEFAULT_MCAP_WEIGHTS: dict[str, float] = {
    "BTC-USD": 1350.0,
    "ETH-USD": 380.0,
    "SOL-USD": 85.0,
    "XRP-USD": 65.0,
    "ADA-USD": 22.0,
    "LINK-USD": 12.0,
    "AVAX-USD": 11.0,
    "DOT-USD": 9.0,
    "GC=F": 400.0,
    "^GSPC": 800.0,
}


@dataclass(frozen=True)
class DCAStrategyMetrics:
    """Performance metrics and equity curves for a single DCA or Lump-Sum strategy."""

    name: str
    equity_curve: np.ndarray
    cash_curve: np.ndarray
    units_curve: np.ndarray
    total_contributed: float
    final_value: float
    total_return_pct: float
    cagr_pct: float
    max_drawdown_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    avg_entry_price: float
    buy_count: int
    sell_count: int
    final_cash: float
    final_units: float


@dataclass(frozen=True)
class DCABacktestComparison:
    """Comparison of ITC Dynamic Risk-Based DCA vs. Regular Equal-DCA vs. Lump-Sum Buy-and-Hold."""

    symbol: str
    timeframe: str
    causal_risk_mode: bool
    lookahead_warning: str | None
    risk_series: np.ndarray
    dynamic_dca: DCAStrategyMetrics
    regular_dca: DCAStrategyMetrics
    lump_sum: DCAStrategyMetrics


@dataclass(frozen=True)
class ExitLadderTier:
    """Single risk-band tranche in the ITC Exit Strategy Ladder."""

    band_label: str
    target_risk: float
    projected_price: float
    sell_pct_of_initial: float
    units_sold: float
    gross_proceeds: float
    net_proceeds: float
    cumulative_proceeds: float
    remaining_units: float


@dataclass(frozen=True)
class ExitLadderResult:
    """Complete staggered take-profit Exit Strategy Ladder."""

    symbol: str
    current_price: float
    current_risk: float
    initial_units: float
    tiers: tuple[ExitLadderTier, ...]
    total_extracted_usd: float
    avg_exit_price: float
    remaining_moonbag_units: float
    remaining_moonbag_value_at_peak: float


@dataclass(frozen=True)
class MPTPortfolioAllocation:
    """Optimized portfolio weights, return/volatility profile, and ITC Weighted Risk."""

    name: str
    weights: dict[str, float]
    expected_annual_return_pct: float
    annual_volatility_pct: float
    sharpe_ratio: float
    weighted_risk: float


@dataclass(frozen=True)
class MPTOptimizationResult:
    """Full Modern Portfolio Theory efficient frontier and ITC Risk-Weighted portfolio set."""

    symbols: tuple[str, ...]
    asset_risks: dict[str, float]
    asset_annual_returns_pct: dict[str, float]
    asset_annual_vols_pct: dict[str, float]
    max_sharpe: MPTPortfolioAllocation
    min_volatility: MPTPortfolioAllocation
    risk_parity: MPTPortfolioAllocation
    market_cap_weighted: MPTPortfolioAllocation
    mc_vols_pct: np.ndarray
    mc_returns_pct: np.ndarray
    mc_sharpes: np.ndarray
    mc_weighted_risks: np.ndarray
    frontier_vols_pct: np.ndarray
    frontier_returns_pct: np.ndarray


def _compute_equity_stats(
    name: str,
    equity_curve: np.ndarray,
    cash_curve: np.ndarray,
    units_curve: np.ndarray,
    total_contributed: float,
    total_buy_dollars: float,
    total_buy_units: float,
    buy_count: int,
    sell_count: int,
    years: float,
    bars_per_year: float,
    risk_free_rate: float = 0.04,
) -> DCAStrategyMetrics:
    final_val = float(equity_curve[-1]) if len(equity_curve) else 0.0
    contrib = max(float(total_contributed), 1e-9)
    tot_ret = ((final_val - contrib) / contrib) * 100.0
    if years > 0.05 and final_val > 0.0:
        cagr = ((final_val / contrib) ** (1.0 / years) - 1.0) * 100.0
    else:
        cagr = tot_ret

    # Max drawdown of total portfolio equity
    running_peak = np.maximum.accumulate(np.maximum(equity_curve, 1e-9))
    dd = (equity_curve - running_peak) / running_peak
    max_dd_pct = float(np.min(dd) * 100.0) if len(dd) else 0.0

    # Bar-to-bar return Sharpe/Sortino on non-zero equity
    valid_eq = np.maximum(equity_curve, 1e-9)
    bar_rets = np.diff(valid_eq) / valid_eq[:-1] if len(valid_eq) > 1 else np.zeros(1, dtype=np.float64)
    rf_bar = risk_free_rate / max(bars_per_year, 1.0)
    ex = bar_rets - rf_bar
    sd = float(np.std(bar_rets))
    sharpe = float((np.mean(ex) / sd) * np.sqrt(bars_per_year)) if sd > 1e-12 else 0.0
    down = np.minimum(ex, 0.0)
    down_sd = float(np.sqrt(np.mean(down * down)))
    sortino = float((np.mean(ex) / down_sd) * np.sqrt(bars_per_year)) if down_sd > 1e-12 else 0.0

    avg_entry = (total_buy_dollars / total_buy_units) if total_buy_units > 1e-12 else 0.0

    return DCAStrategyMetrics(
        name=name,
        equity_curve=equity_curve,
        cash_curve=cash_curve,
        units_curve=units_curve,
        total_contributed=float(total_contributed),
        final_value=final_val,
        total_return_pct=float(tot_ret),
        cagr_pct=float(cagr),
        max_drawdown_pct=max_dd_pct,
        sharpe_ratio=float(np.clip(sharpe, -10.0, 10.0)),
        sortino_ratio=float(np.clip(sortino, -15.0, 15.0)),
        avg_entry_price=float(avg_entry),
        buy_count=int(buy_count),
        sell_count=int(sell_count),
        final_cash=float(cash_curve[-1]) if len(cash_curve) else 0.0,
        final_units=float(units_curve[-1]) if len(units_curve) else 0.0,
    )


def run_dynamic_dca_backtest(
    inputs: OHLCVInputs,
    base_contribution: float = 100.0,
    cadence_days: float = 7.0,
    fee_bps: float = 10.0,
    slippage_bps: float = 5.0,
    buy_multipliers: tuple[float, ...] = DEFAULT_DCA_BUY_MULTIPLIERS,
    sell_fractions: tuple[float, ...] = DEFAULT_DCA_SELL_FRACTIONS,
    causal_risk_mode: bool = False,
) -> DCABacktestComparison:
    """Simulate ITC Dynamic Risk-Based DCA vs. Regular Equal-DCA vs. Lump-Sum Buy-and-Hold.

    Maintains a realistic cash reserve: every `cadence_days` the user deposits `base_contribution`
    into cash. Dynamic DCA deploys `multiplier(risk) * base_contribution` from available cash
    during low-risk bands and trims `sell_fraction(risk)` of held units back into cash during
    high-risk bubble bands (accounting for fees and slippage).
    """
    n = inputs.length
    if n < 2:
        raise ValueError("Dynamic DCA backtest requires at least 2 bars.")
    if len(buy_multipliers) != 10 or len(sell_fractions) != 10:
        raise ValueError("buy_multipliers and sell_fractions must each have 10 decile entries (0.0-1.0).")

    close = np.maximum(inputs.close.astype(np.float64), 1e-12)
    risk = compute_price_risk_components(inputs, causal_mode=1 if causal_risk_mode else 0)["risk_score"]
    step_bars = max(1, inputs.scale_days_to_bars(cadence_days, min_bars=1))
    cost_rate = max(0.0, (float(fee_bps) + float(slippage_bps)) / 10_000.0)
    contrib_amt = max(1.0, float(base_contribution))

    bars_per_year = max(365.0 * inputs.bars_per_day, 1.0)
    total_years = max(float(n) / bars_per_year, 1.0 / 365.0)

    # 1. Dynamic Risk-Based DCA Simulation
    dyn_eq = np.zeros(n, dtype=np.float64)
    dyn_cash_arr = np.zeros(n, dtype=np.float64)
    dyn_units_arr = np.zeros(n, dtype=np.float64)
    dyn_cash = 0.0
    dyn_units = 0.0
    dyn_contrib = 0.0
    dyn_buy_usd = 0.0
    dyn_buy_units = 0.0
    dyn_buys = 0
    dyn_sells = 0

    # 2. Regular Equal-DCA Simulation (same contribution schedule)
    reg_eq = np.zeros(n, dtype=np.float64)
    reg_cash_arr = np.zeros(n, dtype=np.float64)
    reg_units_arr = np.zeros(n, dtype=np.float64)
    reg_units = 0.0
    reg_contrib = 0.0
    reg_buy_usd = 0.0
    reg_buy_units = 0.0
    reg_buys = 0

    for t in range(n):
        p = float(close[t])
        r = float(risk[t])
        decile = min(9, max(0, int(np.floor(r * 10.0))))

        if t % step_bars == 0:
            # Deposit periodic budget into both strategies
            dyn_cash += contrib_amt
            dyn_contrib += contrib_amt

            reg_contrib += contrib_amt
            net_reg_usd = contrib_amt * (1.0 - cost_rate)
            bought_reg = net_reg_usd / p
            reg_units += bought_reg
            reg_buy_usd += contrib_amt
            reg_buy_units += bought_reg
            reg_buys += 1

            # Dynamic DCA rule based on current risk decile
            mult = max(0.0, float(buy_multipliers[decile]))
            sell_frac = min(1.0, max(0.0, float(sell_fractions[decile])))

            if mult > 0.0 and dyn_cash > 1e-6:
                spend = min(dyn_cash, mult * contrib_amt)
                dyn_cash -= spend
                bought = (spend * (1.0 - cost_rate)) / p
                dyn_units += bought
                dyn_buy_usd += spend
                dyn_buy_units += bought
                dyn_buys += 1
            elif sell_frac > 0.0 and dyn_units > 1e-12:
                units_to_sell = dyn_units * sell_frac
                dyn_units -= units_to_sell
                proceeds = (units_to_sell * p) * (1.0 - cost_rate)
                dyn_cash += proceeds
                dyn_sells += 1

        dyn_cash_arr[t] = dyn_cash
        dyn_units_arr[t] = dyn_units
        dyn_eq[t] = dyn_cash + dyn_units * p

        reg_cash_arr[t] = 0.0
        reg_units_arr[t] = reg_units
        reg_eq[t] = reg_units * p

    # 3. Lump-Sum Buy-and-Hold Benchmark (same total contributed capital invested at bar 0)
    lump_units = (reg_contrib * (1.0 - cost_rate)) / float(close[0])
    lump_eq = lump_units * close
    lump_cash_arr = np.zeros(n, dtype=np.float64)
    lump_units_arr = np.full(n, lump_units, dtype=np.float64)

    dyn_metrics = _compute_equity_stats(
        "Dynamic Risk-Based DCA",
        dyn_eq,
        dyn_cash_arr,
        dyn_units_arr,
        dyn_contrib,
        dyn_buy_usd,
        dyn_buy_units,
        dyn_buys,
        dyn_sells,
        total_years,
        bars_per_year,
    )
    reg_metrics = _compute_equity_stats(
        "Regular Equal-DCA",
        reg_eq,
        reg_cash_arr,
        reg_units_arr,
        reg_contrib,
        reg_buy_usd,
        reg_buy_units,
        reg_buys,
        0,
        total_years,
        bars_per_year,
    )
    lump_metrics = _compute_equity_stats(
        "Lump-Sum Buy & Hold",
        lump_eq,
        lump_cash_arr,
        lump_units_arr,
        reg_contrib,
        reg_contrib,
        lump_units,
        1,
        0,
        total_years,
        bars_per_year,
    )

    warning = (
        None
        if causal_risk_mode
        else (
            "Full-Sample ITC Visual Risk Mode active: risk normalization and log-regression curve "
            "parameters are fitted over the full loaded history (introduces hindsight bias in historical "
            "backtests). Toggle 'Strict Causal Walk-Forward Risk' to verify zero-lookahead performance."
        )
    )

    return DCABacktestComparison(
        symbol=inputs.symbol,
        timeframe=inputs.timeframe,
        causal_risk_mode=causal_risk_mode,
        lookahead_warning=warning,
        risk_series=risk,
        dynamic_dca=dyn_metrics,
        regular_dca=reg_metrics,
        lump_sum=lump_metrics,
    )


def build_exit_strategy_ladder(
    inputs: OHLCVInputs,
    initial_units: float = 1.0,
    tier_risks: tuple[float, ...] = (0.55, 0.65, 0.75, 0.85, 0.95),
    tier_sell_pcts: tuple[float, ...] = (0.05, 0.15, 0.25, 0.25, 0.15),
    fee_bps: float = 10.0,
) -> ExitLadderResult:
    """Generate a staggered ITC Exit Strategy Ladder mapped to projected 0.1 risk-band USD targets."""
    if len(tier_risks) != len(tier_sell_pcts):
        raise ValueError("tier_risks and tier_sell_pcts must have identical length.")
    units_init = max(1e-9, float(initial_units))
    total_sell_pct = sum(max(0.0, float(p)) for p in tier_sell_pcts)
    scale_down = 1.0 if total_sell_pct <= 1.0 else (1.0 / total_sell_pct)

    current_price = float(inputs.close[-1]) if inputs.length else 0.0
    current_risk = float(compute_price_risk_components(inputs)["risk_score"][-1]) if inputs.length else 0.5
    projected = project_risk_price_levels(inputs, risk_levels=tuple(tier_risks))
    fee_rate = max(0.0, float(fee_bps) / 10_000.0)

    tiers: list[ExitLadderTier] = []
    remaining = units_init
    cum_proceeds = 0.0
    tot_units_sold = 0.0

    for r_lvl, pct in zip(tier_risks, tier_sell_pcts, strict=True):
        eff_pct = max(0.0, float(pct)) * scale_down
        sold = min(remaining, units_init * eff_pct)
        remaining = max(0.0, remaining - sold)
        proj_p = max(float(projected[float(r_lvl)]), 1e-9)
        gross = sold * proj_p
        net = gross * (1.0 - fee_rate)
        cum_proceeds += net
        tot_units_sold += sold
        band_lo = max(0.0, round(float(r_lvl) - 0.05, 2))
        band_hi = min(1.0, round(float(r_lvl) + 0.05, 2))
        tiers.append(
            ExitLadderTier(
                band_label=f"{band_lo:.1f} - {band_hi:.1f}",
                target_risk=float(r_lvl),
                projected_price=proj_p,
                sell_pct_of_initial=eff_pct * 100.0,
                units_sold=sold,
                gross_proceeds=gross,
                net_proceeds=net,
                cumulative_proceeds=cum_proceeds,
                remaining_units=remaining,
            )
        )

    avg_exit = (cum_proceeds / tot_units_sold) if tot_units_sold > 1e-12 else current_price
    peak_price = max((t.projected_price for t in tiers), default=current_price)
    return ExitLadderResult(
        symbol=inputs.symbol,
        current_price=current_price,
        current_risk=current_risk,
        initial_units=units_init,
        tiers=tuple(tiers),
        total_extracted_usd=cum_proceeds,
        avg_exit_price=avg_exit,
        remaining_moonbag_units=remaining,
        remaining_moonbag_value_at_peak=remaining * peak_price,
    )


def build_mpt_dataset(
    symbols: list[str] | None = None,
    provider: DataProvider = "synthetic",
    timeframe: str = "1D",
    bars: int = 400,
    seed: int = 42,
    allow_network: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, float], dict[str, float], float]:
    """Load or synthesize aligned multi-asset log-return arrays and current ITC risk levels for MPT."""
    chosen = symbols or [item["symbol"] for item in ITC_WATCHLIST[:8]]
    closes_map: dict[str, np.ndarray] = {}
    risks_map: dict[str, float] = {}
    mcap_map: dict[str, float] = {}
    bars_per_year = 365.0

    min_len = bars
    raw_closes: dict[str, np.ndarray] = {}
    for idx, sym in enumerate(chosen):
        eff_prov: DataProvider = provider if (allow_network and not sym.startswith("CRYPTO:")) else "synthetic"
        ds = fetch_ohlcv(
            symbol=sym if eff_prov != "synthetic" else f"SYNTH:MPT_{sym}",
            provider=eff_prov,
            timeframe=timeframe,
            bars=bars,
            seed=seed + idx * 31,
            fallback_to_synthetic=True,
        )
        inputs = OHLCVInputs.from_dataframe(ds.df, timeframe=ds.canonical_timeframe, symbol=sym)
        bars_per_year = max(365.0 * inputs.bars_per_day, 1.0)
        raw_closes[sym] = np.maximum(inputs.close.astype(np.float64), 1e-12)
        min_len = min(min_len, len(raw_closes[sym]))
        risks_map[sym] = float(compute_price_risk_components(inputs)["risk_score"][-1])
        mcap_map[sym] = _DEFAULT_MCAP_WEIGHTS.get(sym, 10.0)

    for sym, arr in raw_closes.items():
        tail = arr[-min_len:]
        closes_map[sym] = np.diff(np.log(tail))

    return closes_map, risks_map, mcap_map, bars_per_year


def run_mpt_optimization(
    asset_returns: dict[str, np.ndarray],
    asset_risks: dict[str, float],
    market_caps: dict[str, float] | None = None,
    bars_per_year: float = 365.0,
    risk_free_rate: float = 0.04,
    max_weight: float = 0.65,
    n_monte_carlo: int = 400,
    seed: int = 42,
) -> MPTOptimizationResult:
    """Compute Modern Portfolio Theory Efficient Frontier, Max Sharpe, Min Vol, Risk Parity & Weighted Risk."""
    symbols = tuple(asset_returns.keys())
    k = len(symbols)
    if k < 2:
        raise ValueError("MPT optimization requires at least 2 assets.")

    min_n = min(len(asset_returns[s]) for s in symbols)
    if min_n < 10:
        raise ValueError("MPT optimization requires at least 10 return observations per asset.")

    mat = np.column_stack([np.asarray(asset_returns[s][-min_n:], dtype=np.float64) for s in symbols])
    mu = np.mean(mat, axis=0) * float(bars_per_year)
    cov_raw = np.cov(mat, rowvar=False) * float(bars_per_year)
    # Gentle diagonal shrinkage for guaranteed positive-definiteness
    diag_cov = np.diag(np.maximum(np.diag(cov_raw), 1e-6))
    cov = 0.92 * cov_raw + 0.08 * diag_cov

    risks_vec = np.array([float(asset_risks.get(s, 0.5)) for s in symbols], dtype=np.float64)
    cap_bound = min(1.0, max(1.0 / float(k) + 0.05, float(max_weight)))
    bounds = tuple((0.0, cap_bound) for _ in range(k))
    cons_sum = {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}
    w0 = np.full(k, 1.0 / float(k), dtype=np.float64)

    def _port_stats(w: np.ndarray) -> tuple[float, float, float, float]:
        ret = float(np.dot(w, mu))
        vol = float(np.sqrt(max(float(w @ cov @ w), 1e-12)))
        sharpe = (ret - risk_free_rate) / max(vol, 1e-9)
        w_risk = float(np.dot(w, risks_vec))
        return ret, vol, sharpe, w_risk

    def _pack(name: str, w: np.ndarray) -> MPTPortfolioAllocation:
        w_clean = np.maximum(w, 0.0)
        s_w = float(np.sum(w_clean))
        w_clean = w_clean / s_w if s_w > 1e-12 else w0
        ret, vol, sh, wr = _port_stats(w_clean)
        return MPTPortfolioAllocation(
            name=name,
            weights={sym: float(w_clean[i]) for i, sym in enumerate(symbols)},
            expected_annual_return_pct=ret * 100.0,
            annual_volatility_pct=vol * 100.0,
            sharpe_ratio=sh,
            weighted_risk=wr,
        )

    # 1. Max Sharpe
    res_sh = minimize(
        lambda w: -_port_stats(w)[2],
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=(cons_sum,),
    )
    w_max_sharpe = res_sh.x if res_sh.success else w0

    # 2. Min Volatility
    res_mv = minimize(
        lambda w: _port_stats(w)[1],
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=(cons_sum,),
    )
    w_min_vol = res_mv.x if res_mv.success else w0

    # 3. Inverse-Volatility Risk Parity
    asset_vols = np.sqrt(np.maximum(np.diag(cov), 1e-8))
    inv_vol = 1.0 / asset_vols
    w_rp = inv_vol / float(np.sum(inv_vol))

    # 4. Market-Cap Weighted (ITC Market-Cap Weighted Risk)
    caps = np.array(
        [max(float((market_caps or {}).get(s, _DEFAULT_MCAP_WEIGHTS.get(s, 10.0))), 1e-6) for s in symbols],
        dtype=np.float64,
    )
    w_mcap = caps / float(np.sum(caps))

    # Deterministic Monte Carlo Efficient Frontier Cloud
    rng = np.random.default_rng(seed)
    n_mc = max(50, int(n_monte_carlo))
    mc_w = rng.dirichlet(np.ones(k, dtype=np.float64), size=n_mc)
    mc_rets = mc_w @ mu
    mc_vols = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", mc_w, cov, mc_w), 1e-12))
    mc_sharpes = (mc_rets - risk_free_rate) / np.maximum(mc_vols, 1e-9)
    mc_wr = mc_w @ risks_vec

    # Trace upper Efficient Frontier envelope across target returns
    min_r = float(_port_stats(w_min_vol)[0])
    max_r = float(np.max(mu))
    target_grid = np.linspace(min_r, max_r, 18) if max_r > min_r + 1e-6 else np.full(18, min_r)
    f_vols: list[float] = []
    f_rets: list[float] = []
    for tr in target_grid:
        cons_tr = (
            cons_sum,
            {"type": "eq", "fun": lambda w, target=float(tr): float(np.dot(w, mu) - target)},
        )
        r_ef = minimize(lambda w: _port_stats(w)[1], w_min_vol, method="SLSQP", bounds=bounds, constraints=cons_tr)
        if r_ef.success:
            rt, vl, _, _ = _port_stats(r_ef.x)
            f_rets.append(rt * 100.0)
            f_vols.append(vl * 100.0)

    if len(f_vols) < 2:
        order = np.argsort(mc_vols)
        f_vols = (mc_vols[order[:10]] * 100.0).tolist()
        f_rets = (mc_rets[order[:10]] * 100.0).tolist()

    return MPTOptimizationResult(
        symbols=symbols,
        asset_risks={s: float(risks_vec[i]) for i, s in enumerate(symbols)},
        asset_annual_returns_pct={s: float(mu[i] * 100.0) for i, s in enumerate(symbols)},
        asset_annual_vols_pct={s: float(asset_vols[i] * 100.0) for i, s in enumerate(symbols)},
        max_sharpe=_pack("Max Sharpe", w_max_sharpe),
        min_volatility=_pack("Min Volatility", w_min_vol),
        risk_parity=_pack("Risk Parity", w_rp),
        market_cap_weighted=_pack("Market-Cap Weighted", w_mcap),
        mc_vols_pct=mc_vols * 100.0,
        mc_returns_pct=mc_rets * 100.0,
        mc_sharpes=mc_sharpes,
        mc_weighted_risks=mc_wr,
        frontier_vols_pct=np.asarray(f_vols, dtype=np.float64),
        frontier_returns_pct=np.asarray(f_rets, dtype=np.float64),
    )
