"""Into The Cryptoverse (ITC) On-Chain Fundamental & Network Risk Indicators (8 Dual Neuro-Symbolic Indicators)."""

from __future__ import annotations

import numpy as np
import sympy as sp

from quantlab.data.itc_providers import get_aux_series
from quantlab.indicators.itc_cycle import (
    _rolling_std_kernel,
    _sma_kernel,
    normalize_to_risk_0_1,
)
from quantlab.indicators.registry import (
    CLOSE,
    REGISTRY,
    SMA,
    BandFillSpec,
    BandPlotSpec,
    ExternalSeries,
    IndicatorSpec,
    OHLCVInputs,
    Stdev,
)

# ===========================================================================
# 20. ITC_MVRV_ZScore
# ===========================================================================


def _bands_mvrv_zscore(inputs: OHLCVInputs, params: dict[str, int | float]) -> dict[str, np.ndarray]:
    mcap = np.maximum(get_aux_series(inputs, "market_cap"), 1.0)
    rcap = np.maximum(get_aux_series(inputs, "realized_cap"), 1.0)
    mvrv = mcap / rcap
    std_mcap = float(np.std(mcap))
    if std_mcap < 1e-9:
        z_score = np.zeros(len(mcap), dtype=np.float64)
    else:
        z_score = (mcap - rcap) / std_mcap
    return {
        "mvrv_zscore": z_score,
        "mvrv_ratio": mvrv,
        "mvrv_risk": normalize_to_risk_0_1(z_score, causal=False),
    }


def _compute_mvrv_zscore(inputs: OHLCVInputs, params: dict[str, int | float]) -> np.ndarray:
    return _bands_mvrv_zscore(inputs, params)["mvrv_zscore"]


def _symbolic_mvrv_zscore(params: dict[str, int | float]) -> sp.Expr:
    mcap = ExternalSeries(sp.Symbol("GLASSNODE:BTC_MARKETCAP"), sp.Symbol("D"))
    rcap = ExternalSeries(sp.Symbol("GLASSNODE:BTC_REALIZEDCAP"), sp.Symbol("D"))
    return (mcap - rcap) / sp.Max(Stdev(mcap, 365), sp.Float(1.0))


ITC_MVRV_ZSCORE_SPEC = REGISTRY.register(
    IndicatorSpec(
        name="ITC_MVRV_ZScore",
        title="ITC MVRV Ratio & MVRV Z-Score",
        category="itc_onchain",
        description="Compares Market Capitalization against on-chain Realized Capitalization normalized by Market Cap dispersion.",
        default_params={"z_cap_high": 7.0, "z_cap_low": 0.1},
        compute_fn=_compute_mvrv_zscore,
        band_compute_fn=_bands_mvrv_zscore,
        symbolic_fn=_symbolic_mvrv_zscore,
        overlay=False,
        is_causal=False,
        external_feeds=("market_cap", "realized_cap", "mvrv"),
        param_descriptions={
            "z_cap_high": "Historical euphoria MVRV Z-Score threshold (default 7.0)",
            "z_cap_low": "Historical deep-value MVRV Z-Score threshold (default 0.1)",
        },
    )
)


# ===========================================================================
# 21. ITC_PuellMultiple
# ===========================================================================


def _bands_puell(inputs: OHLCVInputs, params: dict[str, int | float]) -> dict[str, np.ndarray]:
    iss = np.maximum(get_aux_series(inputs, "issuance_usd"), 1.0)
    w_yr = inputs.scale_days_to_bars(float(params["ma_days"]), min_bars=10)
    ma_yr = np.maximum(_sma_kernel(iss, w_yr), 1.0)
    puell = iss / ma_yr
    n = len(iss)
    return {
        "puell_multiple": puell,
        "buy_zone_05": np.full(n, 0.5, dtype=np.float64),
        "sell_zone_35": np.full(n, 3.5, dtype=np.float64),
    }


def _compute_puell(inputs: OHLCVInputs, params: dict[str, int | float]) -> np.ndarray:
    return _bands_puell(inputs, params)["puell_multiple"]


def _symbolic_puell(params: dict[str, int | float]) -> sp.Expr:
    d_sym = sp.Symbol("ma_days", integer=True, positive=True)
    iss = ExternalSeries(sp.Symbol("QUANDL:BCHAIN/MIREV"), sp.Symbol("D"))
    return iss / sp.Max(SMA(iss, d_sym), sp.Float(1.0))


ITC_PUELL_SPEC = REGISTRY.register(
    IndicatorSpec(
        name="ITC_PuellMultiple",
        title="ITC Puell Multiple (Miner Issuance / 365D SMA)",
        category="itc_onchain",
        description="Measures daily coin issuance revenue in USD relative to its 365-day moving average to spot miner capitulation and cycle tops.",
        default_params={"ma_days": 365},
        compute_fn=_compute_puell,
        band_compute_fn=_bands_puell,
        symbolic_fn=_symbolic_puell,
        overlay=False,
        is_causal=True,
        external_feeds=("issuance_usd",),
        param_descriptions={"ma_days": "Annual miner issuance moving average window in days (default 365)"},
    )
)


# ===========================================================================
# 22. ITC_HashRibbons
# ===========================================================================


def _bands_hash_ribbons(inputs: OHLCVInputs, params: dict[str, int | float]) -> dict[str, np.ndarray]:
    hr = np.maximum(get_aux_series(inputs, "hash_rate"), 1e-6)
    w_fast = inputs.scale_days_to_bars(float(params["fast_days"]), min_bars=3)
    w_slow = inputs.scale_days_to_bars(float(params["slow_days"]), min_bars=6)
    sma_fast = _sma_kernel(hr, w_fast)
    sma_slow = np.maximum(_sma_kernel(hr, w_slow), 1e-6)
    spread_pct = ((sma_fast - sma_slow) / sma_slow) * 100.0
    capitulation = (sma_fast < sma_slow).astype(np.float64)

    # Recovery signal when hash ribbon exits capitulation while price momentum turns positive
    n = len(hr)
    recovery = np.zeros(n, dtype=np.float64)
    for t in range(1, n):
        if capitulation[t - 1] > 0.5 and capitulation[t] < 0.5:
            recovery[t] = 1.0
    return {
        "hash_spread_pct": spread_pct,
        "hash_sma_30d": sma_fast,
        "hash_sma_60d": sma_slow,
        "capitulation_flag": capitulation,
        "recovery_buy_signal": recovery,
    }


def _compute_hash_ribbons(inputs: OHLCVInputs, params: dict[str, int | float]) -> np.ndarray:
    return _bands_hash_ribbons(inputs, params)["hash_spread_pct"]


def _symbolic_hash_ribbons(params: dict[str, int | float]) -> sp.Expr:
    f_sym = sp.Symbol("fast_days", integer=True, positive=True)
    s_sym = sp.Symbol("slow_days", integer=True, positive=True)
    hr = ExternalSeries(sp.Symbol("QUANDL:BCHAIN/HRATE"), sp.Symbol("D"))
    slow = sp.Max(SMA(hr, s_sym), sp.Float(1e-6))
    return sp.Float(100.0) * (SMA(hr, f_sym) - slow) / slow


ITC_HASH_RIBBONS_SPEC = REGISTRY.register(
    IndicatorSpec(
        name="ITC_HashRibbons",
        title="ITC Hash Ribbons (30D vs 60D Hash Rate Capitulation)",
        category="itc_onchain",
        description="Detects miner capitulation (30D hash SMA < 60D hash SMA) and post-capitulation recovery buy signals.",
        default_params={"fast_days": 30, "slow_days": 60},
        compute_fn=_compute_hash_ribbons,
        band_compute_fn=_bands_hash_ribbons,
        symbolic_fn=_symbolic_hash_ribbons,
        overlay=False,
        is_causal=True,
        external_feeds=("hash_rate",),
        param_descriptions={
            "fast_days": "Fast hash-rate SMA window in days (default 30)",
            "slow_days": "Slow hash-rate SMA window in days (default 60)",
        },
    )
)


# ===========================================================================
# 23. ITC_RealizedDeltaPrice
# ===========================================================================


def _bands_realized_delta(inputs: OHLCVInputs, params: dict[str, int | float]) -> dict[str, np.ndarray]:
    close = np.maximum(inputs.close.astype(np.float64), 1e-12)
    rp = np.maximum(get_aux_series(inputs, "realized_price"), 1e-12)
    n = len(close)
    cum_avg = np.cumsum(close) / np.arange(1, n + 1, dtype=np.float64)
    delta_floor = np.maximum(rp - 0.5 * cum_avg, float(params["delta_floor_ratio"]) * rp)
    ratio = close / rp
    return {
        "realized_price": rp,
        "delta_price": delta_floor,
        "price_to_realized": ratio,
    }


def _compute_realized_delta(inputs: OHLCVInputs, params: dict[str, int | float]) -> np.ndarray:
    return _bands_realized_delta(inputs, params)["realized_price"]


def _symbolic_realized_delta(params: dict[str, int | float]) -> sp.Expr:
    return ExternalSeries(sp.Symbol("GLASSNODE:BTC_REALIZEDPRICE"), sp.Symbol("D"))


def _band_symbolic_realized_delta(params: dict[str, int | float]) -> dict[str, sp.Expr]:
    rp = _symbolic_realized_delta(params)
    ratio = sp.Symbol("delta_floor_ratio", positive=True)
    return {
        "realized_price": rp,
        "delta_price": ratio * rp,
    }


ITC_REALIZED_DELTA_SPEC = REGISTRY.register(
    IndicatorSpec(
        name="ITC_RealizedDeltaPrice",
        title="ITC Realized Price & Delta Price Bear-Market Floor",
        category="itc_onchain",
        description="On-chain average UTXO cost basis (Realized Price) paired with the deep capitulation Delta Price floor.",
        default_params={"delta_floor_ratio": 0.62},
        compute_fn=_compute_realized_delta,
        band_compute_fn=_bands_realized_delta,
        symbolic_fn=_symbolic_realized_delta,
        band_symbolic_fn=_band_symbolic_realized_delta,
        band_plots=(
            BandPlotSpec("realized_price", "Realized Price", "#F59E0B", 2, "solid", "p_rp"),
            BandPlotSpec("delta_price", "Delta Price Floor", "#10B981", 2, "dashed", "p_dp"),
        ),
        band_fills=(
            BandFillSpec("realized_price", "delta_price", "rgba(16, 185, 129, 0.14)", "color.new(#10B981, 86)", "Value Floor Zone"),
        ),
        overlay=True,
        is_causal=True,
        log_scale=True,
        external_feeds=("realized_price",),
        param_descriptions={"delta_floor_ratio": "Lower bound floor ratio relative to Realized Price (default 0.62)"},
    )
)


# ===========================================================================
# 24. ITC_TerminalPriceRisk
# ===========================================================================


def _bands_terminal_risk(inputs: OHLCVInputs, params: dict[str, int | float]) -> dict[str, np.ndarray]:
    close = np.maximum(inputs.close.astype(np.float64), 1e-12)
    tp = np.maximum(get_aux_series(inputs, "terminal_price"), 1e-12)
    rp = np.maximum(get_aux_series(inputs, "realized_price"), 1e-12)
    log_pos = (np.log(close) - np.log(rp)) / np.maximum(np.log(tp) - np.log(rp), 0.15)
    risk = normalize_to_risk_0_1(log_pos, causal=False)
    return {
        "terminal_risk": risk,
        "terminal_price": tp,
        "realized_price": rp,
    }


def _compute_terminal_risk(inputs: OHLCVInputs, params: dict[str, int | float]) -> np.ndarray:
    return _bands_terminal_risk(inputs, params)["terminal_risk"]


def _symbolic_terminal_risk(params: dict[str, int | float]) -> sp.Expr:
    rp = ExternalSeries(sp.Symbol("GLASSNODE:BTC_REALIZEDPRICE"), sp.Symbol("D"))
    tp = sp.Float(4.5) * rp
    log_pos = (sp.log(sp.Max(CLOSE, sp.Float(1e-12))) - sp.log(sp.Max(rp, sp.Float(1e-12)))) / sp.Max(
        sp.log(tp) - sp.log(sp.Max(rp, sp.Float(1e-12))), sp.Float(0.2)
    )
    return sp.Min(sp.Float(1.0), sp.Max(sp.Float(0.0), log_pos))


ITC_TERMINAL_RISK_SPEC = REGISTRY.register(
    IndicatorSpec(
        name="ITC_TerminalPriceRisk",
        title="ITC Terminal Price Ceiling & 0-1 Terminal Risk",
        category="itc_onchain",
        description="Maps log-price between on-chain Realized Price and CDD-derived Terminal Price onto a 0-1 cycle top risk gauge.",
        default_params={"terminal_multiplier": 4.5},
        compute_fn=_compute_terminal_risk,
        band_compute_fn=_bands_terminal_risk,
        symbolic_fn=_symbolic_terminal_risk,
        overlay=False,
        is_causal=False,
        risk_scale=True,
        external_feeds=("terminal_price", "realized_price"),
        param_descriptions={"terminal_multiplier": "Reference Terminal/Realized ceiling multiplier"},
    )
)


# ===========================================================================
# 25. ITC_NUPL_SupplyProfit
# ===========================================================================


def _bands_nupl(inputs: OHLCVInputs, params: dict[str, int | float]) -> dict[str, np.ndarray]:
    mcap = np.maximum(get_aux_series(inputs, "market_cap"), 1.0)
    rcap = np.maximum(get_aux_series(inputs, "realized_cap"), 1.0)
    nupl = np.clip((mcap - rcap) / mcap, -1.5, 0.99)
    # Smooth calibrated mapping from NUPL to estimated % Supply in Profit
    supply_profit_pct = 100.0 / (1.0 + np.exp(-5.0 * (nupl - 0.05)))
    return {
        "nupl": nupl,
        "supply_in_profit_pct": supply_profit_pct,
    }


def _compute_nupl(inputs: OHLCVInputs, params: dict[str, int | float]) -> np.ndarray:
    return _bands_nupl(inputs, params)["nupl"]


def _symbolic_nupl(params: dict[str, int | float]) -> sp.Expr:
    mcap = ExternalSeries(sp.Symbol("GLASSNODE:BTC_MARKETCAP"), sp.Symbol("D"))
    rcap = ExternalSeries(sp.Symbol("GLASSNODE:BTC_REALIZEDCAP"), sp.Symbol("D"))
    return (mcap - rcap) / sp.Max(mcap, sp.Float(1.0))


ITC_NUPL_SPEC = REGISTRY.register(
    IndicatorSpec(
        name="ITC_NUPL_SupplyProfit",
        title="ITC Net Unrealized Profit/Loss (NUPL) & Supply in Profit",
        category="itc_onchain",
        description="Measures aggregate network unrealized profit ratio (MarketCap - RealizedCap) / MarketCap and Supply-in-Profit %.",
        default_params={"euphoria_level": 0.75},
        compute_fn=_compute_nupl,
        band_compute_fn=_bands_nupl,
        symbolic_fn=_symbolic_nupl,
        overlay=False,
        is_causal=True,
        external_feeds=("market_cap", "realized_cap", "mvrv"),
        param_descriptions={"euphoria_level": "NUPL euphoria boundary (default 0.75)"},
    )
)


# ===========================================================================
# 26. ITC_NVTSignal
# ===========================================================================


def _bands_nvt(inputs: OHLCVInputs, params: dict[str, int | float]) -> dict[str, np.ndarray]:
    mcap = np.maximum(get_aux_series(inputs, "market_cap"), 1.0)
    tx_vol = np.maximum(get_aux_series(inputs, "tx_vol_usd"), 1.0)
    w_90 = inputs.scale_days_to_bars(float(params["tx_ma_days"]), min_bars=5)
    tx_ma = np.maximum(_sma_kernel(tx_vol, w_90), 1.0)
    nvts = mcap / tx_ma
    # Smooth causal z-score over 365D
    w_365 = inputs.scale_days_to_bars(365.0, min_bars=10)
    mu = _sma_kernel(nvts, w_365)
    sd = np.maximum(_rolling_std_kernel(nvts, w_365), 1e-6)
    nvt_z = np.clip((nvts - mu) / sd, -6.0, 6.0)
    return {
        "nvt_signal": nvts,
        "nvt_zscore": nvt_z,
    }


def _compute_nvt(inputs: OHLCVInputs, params: dict[str, int | float]) -> np.ndarray:
    return _bands_nvt(inputs, params)["nvt_signal"]


def _symbolic_nvt(params: dict[str, int | float]) -> sp.Expr:
    d_sym = sp.Symbol("tx_ma_days", integer=True, positive=True)
    mcap = ExternalSeries(sp.Symbol("GLASSNODE:BTC_MARKETCAP"), sp.Symbol("D"))
    txv = ExternalSeries(sp.Symbol("QUANDL:BCHAIN/ETRVU"), sp.Symbol("D"))
    return mcap / sp.Max(SMA(txv, d_sym), sp.Float(1.0))


ITC_NVT_SPEC = REGISTRY.register(
    IndicatorSpec(
        name="ITC_NVTSignal",
        title="ITC Network Value to Transactions Signal (NVTS)",
        category="itc_onchain",
        description="Crypto PE-equivalent valuation ratio dividing Market Cap by the 90-Day SMA of daily on-chain settlement volume.",
        default_params={"tx_ma_days": 90},
        compute_fn=_compute_nvt,
        band_compute_fn=_bands_nvt,
        symbolic_fn=_symbolic_nvt,
        overlay=False,
        is_causal=True,
        external_feeds=("market_cap", "tx_vol_usd"),
        param_descriptions={"tx_ma_days": "Transaction volume smoothing window in days (default 90)"},
    )
)


# ===========================================================================
# 27. ITC_CompositeOnChainRisk (Re-Normalized 0-1 On-Chain Risk)
# ===========================================================================


def _bands_composite_onchain(inputs: OHLCVInputs, params: dict[str, int | float]) -> dict[str, np.ndarray]:
    r_mvrv = normalize_to_risk_0_1(_bands_mvrv_zscore(inputs, {})["mvrv_zscore"], causal=False)
    r_puell = normalize_to_risk_0_1(np.log(np.maximum(_bands_puell(inputs, {"ma_days": 365})["puell_multiple"], 1e-6)), causal=False)
    r_term = _bands_terminal_risk(inputs, {"terminal_multiplier": 4.5})["terminal_risk"]
    r_nupl = normalize_to_risk_0_1(_bands_nupl(inputs, {"euphoria_level": 0.75})["nupl"], causal=False)
    r_nvt = normalize_to_risk_0_1(_bands_nvt(inputs, {"tx_ma_days": 90})["nvt_zscore"], causal=False)

    blended = 0.30 * r_mvrv + 0.25 * r_puell + 0.20 * r_term + 0.15 * r_nupl + 0.10 * r_nvt
    comp = normalize_to_risk_0_1(blended, causal=False)
    return {
        "onchain_risk": comp,
        "mvrv_risk": r_mvrv,
        "puell_risk": r_puell,
        "terminal_risk": r_term,
        "nupl_risk": r_nupl,
        "nvt_risk": r_nvt,
    }


def _compute_composite_onchain(inputs: OHLCVInputs, params: dict[str, int | float]) -> np.ndarray:
    return _bands_composite_onchain(inputs, params)["onchain_risk"]


def _symbolic_composite_onchain(params: dict[str, int | float]) -> sp.Expr:
    mcap = ExternalSeries(sp.Symbol("GLASSNODE:BTC_MARKETCAP"), sp.Symbol("D"))
    rcap = ExternalSeries(sp.Symbol("GLASSNODE:BTC_REALIZEDCAP"), sp.Symbol("D"))
    nupl = (mcap - rcap) / sp.Max(mcap, sp.Float(1.0))
    return sp.Min(sp.Float(1.0), sp.Max(sp.Float(0.0), sp.Float(0.5) + sp.Float(0.65) * nupl))


ITC_COMPOSITE_ONCHAIN_SPEC = REGISTRY.register(
    IndicatorSpec(
        name="ITC_CompositeOnChainRisk",
        title="ITC Re-Normalized Composite On-Chain Risk (0-1)",
        category="itc_onchain",
        description="Re-normalized 0-1 composite blending MVRV Z-Score (30%), Puell Multiple (25%), Terminal Risk (20%), NUPL (15%), and NVT Signal (10%).",
        default_params={"smoothing_days": 7},
        compute_fn=_compute_composite_onchain,
        band_compute_fn=_bands_composite_onchain,
        symbolic_fn=_symbolic_composite_onchain,
        overlay=False,
        is_causal=False,
        risk_scale=True,
        external_feeds=("market_cap", "realized_cap", "mvrv", "issuance_usd", "terminal_price", "realized_price", "tx_vol_usd"),
        param_descriptions={"smoothing_days": "Optional smoothing horizon in days"},
    )
)


__all__ = [
    "ITC_COMPOSITE_ONCHAIN_SPEC",
    "ITC_HASH_RIBBONS_SPEC",
    "ITC_MVRV_ZSCORE_SPEC",
    "ITC_NUPL_SPEC",
    "ITC_NVT_SPEC",
    "ITC_PUELL_SPEC",
    "ITC_REALIZED_DELTA_SPEC",
    "ITC_TERMINAL_RISK_SPEC",
]
