"""Into The Cryptoverse (ITC) Cross-Asset & Market-Structure Indicators (6 Dual Neuro-Symbolic Indicators)."""

from __future__ import annotations

import numpy as np
import sympy as sp

from quantlab.data.itc_providers import get_aux_series
from quantlab.indicators.baselines import _ema_kernel
from quantlab.indicators.itc_cycle import (
    _sma_kernel,
    fit_non_bubble_log_regression,
    normalize_to_risk_0_1,
)
from quantlab.indicators.registry import (
    CLOSE,
    EMA,
    REGISTRY,
    SMA,
    BandFillSpec,
    BandPlotSpec,
    ExternalSeries,
    IndicatorSpec,
    OHLCVInputs,
)

# ===========================================================================
# 14. ITC_AltVsBTC_Bleed ("Does It Bleed?" Alt/BTC Valuation)
# ===========================================================================


def _bands_alt_bleed(inputs: OHLCVInputs, params: dict[str, int | float]) -> dict[str, np.ndarray]:
    close = np.maximum(inputs.close.astype(np.float64), 1e-12)
    btc = np.maximum(get_aux_series(inputs, "btc_close"), 1e-12)
    ratio = close / btc
    w_sma = inputs.scale_weeks_to_bars(float(params["bmsb_weeks"]), min_bars=4)
    ratio_bmsb = np.maximum(_sma_kernel(ratio, w_sma), 1e-12)
    bleed_ext_pct = ((ratio - ratio_bmsb) / ratio_bmsb) * 100.0
    return {
        "alt_btc_ratio": ratio,
        "alt_btc_bmsb": ratio_bmsb,
        "bleed_extension_pct": bleed_ext_pct,
    }


def _compute_alt_bleed(inputs: OHLCVInputs, params: dict[str, int | float]) -> np.ndarray:
    return _bands_alt_bleed(inputs, params)["bleed_extension_pct"]


def _symbolic_alt_bleed(params: dict[str, int | float]) -> sp.Expr:
    w_bars = sp.Symbol("bmsb_weeks", integer=True, positive=True) * sp.Integer(7)
    btc = ExternalSeries(sp.Symbol("BINANCE:BTCUSDT"), sp.Symbol("D"))
    ratio = CLOSE / sp.Max(btc, sp.Float(1e-12))
    base = sp.Max(SMA(ratio, w_bars), sp.Float(1e-12))
    return sp.Float(100.0) * (ratio - base) / base


ITC_ALT_BLEED_SPEC = REGISTRY.register(
    IndicatorSpec(
        name="ITC_AltVsBTC_Bleed",
        title="ITC 'Does It Bleed?' Altcoin/BTC Valuation",
        category="itc_cross_asset",
        description="Measures whether an asset outperforms or bleeds against Bitcoin relative to its 20-Week Alt/BTC support band.",
        default_params={"bmsb_weeks": 20},
        compute_fn=_compute_alt_bleed,
        band_compute_fn=_bands_alt_bleed,
        symbolic_fn=_symbolic_alt_bleed,
        overlay=False,
        is_causal=True,
        external_feeds=("btc_close",),
        param_descriptions={"bmsb_weeks": "Support band lookback on Alt/BTC ratio in weeks (default 20)"},
    )
)


# ===========================================================================
# 15. ITC_BTCDominance
# ===========================================================================


def _bands_btc_dom(inputs: OHLCVInputs, params: dict[str, int | float]) -> dict[str, np.ndarray]:
    dom = get_aux_series(inputs, "btc_dominance")
    w_sma = inputs.scale_weeks_to_bars(float(params["sma_weeks"]), min_bars=3)
    w_ema = inputs.scale_weeks_to_bars(float(params["ema_weeks"]), min_bars=3)
    sma = _sma_kernel(dom, w_sma)
    ema = _ema_kernel(dom, w_ema)
    return {
        "btc_dominance": dom,
        "dom_sma_20w": sma,
        "dom_ema_21w": ema,
    }


def _compute_btc_dom(inputs: OHLCVInputs, params: dict[str, int | float]) -> np.ndarray:
    return _bands_btc_dom(inputs, params)["btc_dominance"]


def _symbolic_btc_dom(params: dict[str, int | float]) -> sp.Expr:
    return ExternalSeries(sp.Symbol("CRYPTOCAP:BTC.D"), sp.Symbol("D"))


def _band_symbolic_btc_dom(params: dict[str, int | float]) -> dict[str, sp.Expr]:
    dom = ExternalSeries(sp.Symbol("CRYPTOCAP:BTC.D"), sp.Symbol("D"))
    w_s = sp.Symbol("sma_weeks", integer=True, positive=True) * sp.Integer(7)
    w_e = sp.Symbol("ema_weeks", integer=True, positive=True) * sp.Integer(7)
    return {
        "dom_sma_20w": SMA(dom, w_s),
        "dom_ema_21w": EMA(dom, w_e),
    }


ITC_BTC_DOM_SPEC = REGISTRY.register(
    IndicatorSpec(
        name="ITC_BTCDominance",
        title="ITC Bitcoin Dominance (BTC.D) & Support Band",
        category="itc_cross_asset",
        description="Bitcoin share of total crypto market capitalization overlaid with its 20W SMA / 21W EMA cycle trend ribbon.",
        default_params={"sma_weeks": 20, "ema_weeks": 21},
        compute_fn=_compute_btc_dom,
        band_compute_fn=_bands_btc_dom,
        symbolic_fn=_symbolic_btc_dom,
        band_symbolic_fn=_band_symbolic_btc_dom,
        band_plots=(
            BandPlotSpec("dom_sma_20w", "BTC.D 20W SMA", "#EF4444", 1, "solid", "p_dom_sma"),
            BandPlotSpec("dom_ema_21w", "BTC.D 21W EMA", "#10B981", 1, "solid", "p_dom_ema"),
        ),
        band_fills=(
            BandFillSpec("dom_sma_20w", "dom_ema_21w", "rgba(16, 185, 129, 0.2)", "color.new(#10B981, 80)", "BTC.D BMSB"),
        ),
        overlay=False,
        is_causal=True,
        external_feeds=("btc_dominance",),
        param_descriptions={
            "sma_weeks": "BTC.D SMA weeks (default 20)",
            "ema_weeks": "BTC.D EMA weeks (default 21)",
        },
    )
)


# ===========================================================================
# 16. ITC_TotalMarketCapRisk (TOTAL 0-1 Risk & Log Regression)
# ===========================================================================


def _bands_total_risk(inputs: OHLCVInputs, params: dict[str, int | float]) -> dict[str, np.ndarray]:
    total = np.maximum(get_aux_series(inputs, "total_mcap"), 1.0)
    days = inputs.calendar_days_array(genesis_offset_days=float(params["genesis_offset_days"]))
    fit = fit_non_bubble_log_regression(total, days, iterations=3, diminishing_decay=0.22)
    w_50w = inputs.scale_weeks_to_bars(50.0, min_bars=8)
    ma_ext = np.log(total / np.maximum(_sma_kernel(total, w_50w), 1.0))
    risk = normalize_to_risk_0_1(
        0.6 * np.asarray(fit["log_reg_risk"], dtype=np.float64) + 0.4 * normalize_to_risk_0_1(ma_ext, causal=False),
        causal=False,
    )
    return {
        "total_risk": risk,
        "total_mcap": total,
        "total_fair_value": np.asarray(fit["fair_value"], dtype=np.float64),
    }


def _compute_total_risk(inputs: OHLCVInputs, params: dict[str, int | float]) -> np.ndarray:
    return _bands_total_risk(inputs, params)["total_risk"]


def _symbolic_total_risk(params: dict[str, int | float]) -> sp.Expr:
    tot = ExternalSeries(sp.Symbol("CRYPTOCAP:TOTAL"), sp.Symbol("D"))
    ext = sp.log(sp.Max(tot, sp.Float(1.0)) / sp.Max(SMA(tot, 350), sp.Float(1.0)))
    return sp.Min(sp.Float(1.0), sp.Max(sp.Float(0.0), sp.Float(0.5) + sp.Float(0.5) * sp.tanh(sp.Float(1.4) * ext)))


ITC_TOTAL_RISK_SPEC = REGISTRY.register(
    IndicatorSpec(
        name="ITC_TotalMarketCapRisk",
        title="ITC Total Crypto Market Cap (TOTAL) 0-1 Risk Metric",
        category="itc_cross_asset",
        description="Aggregate crypto asset class 0-1 valuation risk combining TOTAL log-regression residuals and 50W extension.",
        default_params={"genesis_offset_days": 365.0},
        compute_fn=_compute_total_risk,
        band_compute_fn=_bands_total_risk,
        symbolic_fn=_symbolic_total_risk,
        overlay=False,
        is_causal=False,
        risk_scale=True,
        external_feeds=("total_mcap",),
        param_descriptions={"genesis_offset_days": "Genesis offset days for TOTAL log regression"},
    )
)


# ===========================================================================
# 17. ITC_AltcoinMarketCapRisk (TOTAL3 ex-BTC/ETH Risk & Alt Season)
# ===========================================================================


def _bands_total3_risk(inputs: OHLCVInputs, params: dict[str, int | float]) -> dict[str, np.ndarray]:
    t3 = np.maximum(get_aux_series(inputs, "total3_mcap"), 1.0)
    tot = np.maximum(get_aux_series(inputs, "total_mcap"), 1.0)
    days = inputs.calendar_days_array(genesis_offset_days=float(params["genesis_offset_days"]))
    fit = fit_non_bubble_log_regression(t3, days, iterations=3, diminishing_decay=0.20)
    alt_share = (t3 / tot) * 100.0
    w_50w = inputs.scale_weeks_to_bars(50.0, min_bars=8)
    ma_ext = np.log(t3 / np.maximum(_sma_kernel(t3, w_50w), 1.0))
    risk = normalize_to_risk_0_1(
        0.55 * np.asarray(fit["log_reg_risk"], dtype=np.float64) + 0.45 * normalize_to_risk_0_1(ma_ext, causal=False),
        causal=False,
    )
    return {
        "altcoin_risk": risk,
        "total3_mcap": t3,
        "altcoin_share_pct": alt_share,
    }


def _compute_total3_risk(inputs: OHLCVInputs, params: dict[str, int | float]) -> np.ndarray:
    return _bands_total3_risk(inputs, params)["altcoin_risk"]


def _symbolic_total3_risk(params: dict[str, int | float]) -> sp.Expr:
    t3 = ExternalSeries(sp.Symbol("CRYPTOCAP:TOTAL3"), sp.Symbol("D"))
    ext = sp.log(sp.Max(t3, sp.Float(1.0)) / sp.Max(SMA(t3, 350), sp.Float(1.0)))
    return sp.Min(sp.Float(1.0), sp.Max(sp.Float(0.0), sp.Float(0.5) + sp.Float(0.5) * sp.tanh(sp.Float(1.4) * ext)))


ITC_ALTCOIN_RISK_SPEC = REGISTRY.register(
    IndicatorSpec(
        name="ITC_AltcoinMarketCapRisk",
        title="ITC Altcoin Market Cap (TOTAL3) 0-1 Risk & Alt Season Gauge",
        category="itc_cross_asset",
        description="Tracks aggregate altcoin (ex-BTC/ETH) market cap risk on a 0-1 scale alongside TOTAL3 share of TOTAL.",
        default_params={"genesis_offset_days": 365.0},
        compute_fn=_compute_total3_risk,
        band_compute_fn=_bands_total3_risk,
        symbolic_fn=_symbolic_total3_risk,
        overlay=False,
        is_causal=False,
        risk_scale=True,
        external_feeds=("total3_mcap", "total_mcap"),
        param_descriptions={"genesis_offset_days": "Genesis offset days for TOTAL3 log regression"},
    )
)


# ===========================================================================
# 18. ITC_AssetInGold (Asset / Gold Purchasing Power)
# ===========================================================================


def _bands_in_gold(inputs: OHLCVInputs, params: dict[str, int | float]) -> dict[str, np.ndarray]:
    close = np.maximum(inputs.close.astype(np.float64), 1e-12)
    gold = np.maximum(get_aux_series(inputs, "gold_close"), 1e-6)
    ratio = close / gold
    w_ma = inputs.scale_weeks_to_bars(float(params["ma_weeks"]), min_bars=5)
    ma = _sma_kernel(ratio, w_ma)
    return {
        "asset_in_gold": ratio,
        "gold_ratio_sma": ma,
    }


def _compute_in_gold(inputs: OHLCVInputs, params: dict[str, int | float]) -> np.ndarray:
    return _bands_in_gold(inputs, params)["asset_in_gold"]


def _symbolic_in_gold(params: dict[str, int | float]) -> sp.Expr:
    gold = ExternalSeries(sp.Symbol("TVC:GOLD"), sp.Symbol("D"))
    return CLOSE / sp.Max(gold, sp.Float(1e-6))


def _band_symbolic_in_gold(params: dict[str, int | float]) -> dict[str, sp.Expr]:
    ratio = _symbolic_in_gold(params)
    w_bars = sp.Symbol("ma_weeks", integer=True, positive=True) * sp.Integer(7)
    return {"gold_ratio_sma": SMA(ratio, w_bars)}


ITC_ASSET_IN_GOLD_SPEC = REGISTRY.register(
    IndicatorSpec(
        name="ITC_AssetInGold",
        title="ITC Asset Priced in Gold (XAU Purchasing Power)",
        category="itc_cross_asset",
        description="Denominates the active asset in ounces of Gold (XAU) with a macro moving-average trend line.",
        default_params={"ma_weeks": 50},
        compute_fn=_compute_in_gold,
        band_compute_fn=_bands_in_gold,
        symbolic_fn=_symbolic_in_gold,
        band_symbolic_fn=_band_symbolic_in_gold,
        band_plots=(BandPlotSpec("gold_ratio_sma", "50W Gold Ratio SMA", "#F59E0B", 2, "dashed", "p_gold_sma"),),
        overlay=False,
        is_causal=True,
        external_feeds=("gold_close",),
        param_descriptions={"ma_weeks": "Moving average horizon in weeks (default 50)"},
    )
)


# ===========================================================================
# 19. ITC_AssetInSPX_M2 (Asset Priced in S&P 500 & US M2 Liquidity)
# ===========================================================================


def _bands_in_spx_m2(inputs: OHLCVInputs, params: dict[str, int | float]) -> dict[str, np.ndarray]:
    close = np.maximum(inputs.close.astype(np.float64), 1e-12)
    spx = np.maximum(get_aux_series(inputs, "spx_close"), 1e-6)
    m2 = np.maximum(get_aux_series(inputs, "fred_m2"), 1.0)
    spx_ratio = close / spx
    m2_ratio = (close / m2) * 1000.0
    w_ma = inputs.scale_weeks_to_bars(float(params["ma_weeks"]), min_bars=5)
    return {
        "asset_in_spx": spx_ratio,
        "spx_ratio_sma": _sma_kernel(spx_ratio, w_ma),
        "asset_in_m2_scaled": m2_ratio,
    }


def _compute_in_spx_m2(inputs: OHLCVInputs, params: dict[str, int | float]) -> np.ndarray:
    return _bands_in_spx_m2(inputs, params)["asset_in_spx"]


def _symbolic_in_spx_m2(params: dict[str, int | float]) -> sp.Expr:
    spx = ExternalSeries(sp.Symbol("SP:SPX"), sp.Symbol("D"))
    return CLOSE / sp.Max(spx, sp.Float(1e-6))


def _band_symbolic_in_spx_m2(params: dict[str, int | float]) -> dict[str, sp.Expr]:
    m2 = ExternalSeries(sp.Symbol("FRED:M2SL"), sp.Symbol("D"))
    return {"asset_in_m2_scaled": sp.Float(1000.0) * CLOSE / sp.Max(m2, sp.Float(1.0))}


ITC_ASSET_IN_SPX_M2_SPEC = REGISTRY.register(
    IndicatorSpec(
        name="ITC_AssetInSPX_M2",
        title="ITC Asset Priced in S&P 500 & US M2 Money Supply",
        category="itc_cross_asset",
        description="Measures real equity-relative performance (Asset/SPX) and monetary-debasement-adjusted price (Asset/M2).",
        default_params={"ma_weeks": 50},
        compute_fn=_compute_in_spx_m2,
        band_compute_fn=_bands_in_spx_m2,
        symbolic_fn=_symbolic_in_spx_m2,
        band_symbolic_fn=_band_symbolic_in_spx_m2,
        band_plots=(BandPlotSpec("asset_in_m2_scaled", "Asset / M2 (x1000)", "#A855F7", 1, "dashed", "p_m2_ratio"),),
        overlay=False,
        is_causal=True,
        external_feeds=("spx_close", "fred_m2"),
        param_descriptions={"ma_weeks": "Moving average horizon in weeks (default 50)"},
    )
)


__all__ = [
    "ITC_ALTCOIN_RISK_SPEC",
    "ITC_ALT_BLEED_SPEC",
    "ITC_ASSET_IN_GOLD_SPEC",
    "ITC_ASSET_IN_SPX_M2_SPEC",
    "ITC_BTC_DOM_SPEC",
    "ITC_TOTAL_RISK_SPEC",
]
