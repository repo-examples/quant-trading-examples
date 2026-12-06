"""Into The Cryptoverse (ITC) Pro Macroeconomic, Liquidity & Equity Valuation Indicators (6 Dual Neuro-Symbolic Indicators)."""

from __future__ import annotations

import numpy as np
import sympy as sp

from quantlab.data.itc_providers import get_aux_series
from quantlab.indicators.itc_cycle import _sma_kernel, normalize_to_risk_0_1
from quantlab.indicators.registry import (
    REGISTRY,
    SMA,
    BandPlotSpec,
    ExternalSeries,
    IndicatorSpec,
    Lag,
    OHLCVInputs,
)

# ===========================================================================
# 28. ITC_NetLiquidity (Fed Balance Sheet - TGA - ONRRP)
# ===========================================================================


def _bands_net_liquidity(inputs: OHLCVInputs, params: dict[str, int | float]) -> dict[str, np.ndarray]:
    # WALCL & TGA are in Millions USD; RRPONTSYD is in Billions USD -> convert all to Billions USD
    walcl_bil = get_aux_series(inputs, "fred_walcl") / 1000.0
    tga_bil = get_aux_series(inputs, "fred_tga") / 1000.0
    rrp_bil = get_aux_series(inputs, "fred_rrp")
    net_liq_tril = (walcl_bil - tga_bil - rrp_bil) / 1000.0

    w_13w = inputs.scale_weeks_to_bars(float(params["impulse_weeks"]), min_bars=3)
    n = len(net_liq_tril)
    impulse_pct = np.zeros(n, dtype=np.float64)
    for t in range(n):
        idx = max(0, t - w_13w)
        base = abs(net_liq_tril[idx])
        impulse_pct[t] = ((net_liq_tril[t] - net_liq_tril[idx]) / max(base, 1e-6)) * 100.0

    return {
        "net_liquidity_tril": net_liq_tril,
        "liquidity_impulse_pct": impulse_pct,
        "fed_assets_tril": walcl_bil / 1000.0,
    }


def _compute_net_liquidity(inputs: OHLCVInputs, params: dict[str, int | float]) -> np.ndarray:
    return _bands_net_liquidity(inputs, params)["net_liquidity_tril"]


def _symbolic_net_liquidity(params: dict[str, int | float]) -> sp.Expr:
    walcl = ExternalSeries(sp.Symbol("FRED:WALCL"), sp.Symbol("D"))
    tga = ExternalSeries(sp.Symbol("FRED:WTREGEN"), sp.Symbol("D"))
    rrp = ExternalSeries(sp.Symbol("FRED:RRPONTSYD"), sp.Symbol("D"))
    return (walcl / sp.Float(1000.0) - tga / sp.Float(1000.0) - rrp) / sp.Float(1000.0)


ITC_NET_LIQUIDITY_SPEC = REGISTRY.register(
    IndicatorSpec(
        name="ITC_NetLiquidity",
        title="ITC US Fed Net Liquidity (WALCL - TGA - ONRRP)",
        category="itc_macro",
        description="Tracks effective USD central-bank liquidity in Trillions (Fed Total Assets minus Treasury General Account and Reverse Repo).",
        default_params={"impulse_weeks": 13},
        compute_fn=_compute_net_liquidity,
        band_compute_fn=_bands_net_liquidity,
        symbolic_fn=_symbolic_net_liquidity,
        overlay=False,
        is_causal=True,
        external_feeds=("fred_walcl", "fred_tga", "fred_rrp"),
        param_descriptions={"impulse_weeks": "Net Liquidity momentum lookback in weeks (default 13W)"},
    )
)


# ===========================================================================
# 29. ITC_M2MoneySupply (US M2 YoY % Growth)
# ===========================================================================


def _bands_m2_supply(inputs: OHLCVInputs, params: dict[str, int | float]) -> dict[str, np.ndarray]:
    m2 = np.maximum(get_aux_series(inputs, "fred_m2"), 1.0)
    w_yr = inputs.scale_days_to_bars(float(params["yoy_days"]), min_bars=4)
    n = len(m2)
    yoy_pct = np.zeros(n, dtype=np.float64)
    for t in range(n):
        idx = max(0, t - w_yr)
        yoy_pct[t] = ((m2[t] - m2[idx]) / max(m2[idx], 1.0)) * 100.0
    return {
        "m2_yoy_pct": yoy_pct,
        "m2_trillions": m2 / 1000.0,
    }


def _compute_m2_supply(inputs: OHLCVInputs, params: dict[str, int | float]) -> np.ndarray:
    return _bands_m2_supply(inputs, params)["m2_yoy_pct"]


def _symbolic_m2_supply(params: dict[str, int | float]) -> sp.Expr:
    d_sym = sp.Symbol("yoy_days", integer=True, positive=True)
    m2 = ExternalSeries(sp.Symbol("FRED:M2SL"), sp.Symbol("D"))
    prev = sp.Max(Lag(m2, d_sym), sp.Float(1.0))
    return sp.Float(100.0) * (m2 - prev) / prev


ITC_M2_SPEC = REGISTRY.register(
    IndicatorSpec(
        name="ITC_M2MoneySupply",
        title="ITC US M2 Money Supply YoY % Growth",
        category="itc_macro",
        description="Year-over-year percentage expansion or contraction of US M2 Money Supply (FRED:M2SL).",
        default_params={"yoy_days": 365},
        compute_fn=_compute_m2_supply,
        band_compute_fn=_bands_m2_supply,
        symbolic_fn=_symbolic_m2_supply,
        overlay=False,
        is_causal=True,
        external_feeds=("fred_m2",),
        param_descriptions={"yoy_days": "Year-over-year lag in calendar days (default 365)"},
    )
)


# ===========================================================================
# 30. ITC_YieldCurveSpreads (10Y-2Y & 10Y-3M)
# ===========================================================================


def _bands_yield_curve(inputs: OHLCVInputs, params: dict[str, int | float]) -> dict[str, np.ndarray]:
    s10_2 = get_aux_series(inputs, "fred_t10y2y")
    s10_3m = get_aux_series(inputs, "fred_t10y3m")
    inverted_flag = ((s10_2 < 0.0) | (s10_3m < 0.0)).astype(np.float64)
    return {
        "spread_10y_2y": s10_2,
        "spread_10y_3m": s10_3m,
        "inversion_flag": inverted_flag,
    }


def _compute_yield_curve(inputs: OHLCVInputs, params: dict[str, int | float]) -> np.ndarray:
    return _bands_yield_curve(inputs, params)["spread_10y_2y"]


def _symbolic_yield_curve(params: dict[str, int | float]) -> sp.Expr:
    return ExternalSeries(sp.Symbol("FRED:T10Y2Y"), sp.Symbol("D"))


def _band_symbolic_yield_curve(params: dict[str, int | float]) -> dict[str, sp.Expr]:
    return {"spread_10y_3m": ExternalSeries(sp.Symbol("FRED:T10Y3M"), sp.Symbol("D"))}


ITC_YIELD_CURVE_SPEC = REGISTRY.register(
    IndicatorSpec(
        name="ITC_YieldCurveSpreads",
        title="ITC Treasury Yield Curve Spreads (10Y-2Y & 10Y-3M)",
        category="itc_macro",
        description="Monitors US Treasury yield curve inversions and macro un-inversion recession transitions.",
        default_params={"inversion_threshold": 0.0},
        compute_fn=_compute_yield_curve,
        band_compute_fn=_bands_yield_curve,
        symbolic_fn=_symbolic_yield_curve,
        band_symbolic_fn=_band_symbolic_yield_curve,
        band_plots=(BandPlotSpec("spread_10y_3m", "10Y-3M Spread", "#F59E0B", 2, "dashed", "p_yc_3m"),),
        overlay=False,
        is_causal=True,
        external_feeds=("fred_t10y2y", "fred_t10y3m"),
        param_descriptions={"inversion_threshold": "Yield spread inversion boundary in percentage points (default 0.0)"},
    )
)


# ===========================================================================
# 31. ITC_FedFundsSahmRule (Monetary Policy & Recession Trigger)
# ===========================================================================


def _bands_fed_sahm(inputs: OHLCVInputs, params: dict[str, int | float]) -> dict[str, np.ndarray]:
    dff = get_aux_series(inputs, "fred_dff")
    unrate = get_aux_series(inputs, "fred_unrate")
    sahm = get_aux_series(inputs, "fred_sahm")
    recession_alert = (sahm >= float(params["sahm_trigger"])).astype(np.float64)
    return {
        "sahm_rule": sahm,
        "fed_funds_rate": dff,
        "unemployment_rate": unrate,
        "recession_alert": recession_alert,
    }


def _compute_fed_sahm(inputs: OHLCVInputs, params: dict[str, int | float]) -> np.ndarray:
    return _bands_fed_sahm(inputs, params)["sahm_rule"]


def _symbolic_fed_sahm(params: dict[str, int | float]) -> sp.Expr:
    return ExternalSeries(sp.Symbol("FRED:SAHMREALTIME"), sp.Symbol("D"))


def _band_symbolic_fed_sahm(params: dict[str, int | float]) -> dict[str, sp.Expr]:
    return {
        "fed_funds_rate": ExternalSeries(sp.Symbol("FRED:DFF"), sp.Symbol("D")),
        "unemployment_rate": ExternalSeries(sp.Symbol("FRED:UNRATE"), sp.Symbol("D")),
    }


ITC_FED_SAHM_SPEC = REGISTRY.register(
    IndicatorSpec(
        name="ITC_FedFundsSahmRule",
        title="ITC Fed Funds Rate, Unemployment & Sahm Rule Recession Signal",
        category="itc_macro",
        description="Tracks the real-time Sahm Rule recession indicator (>= 0.50pp trigger) alongside Federal Funds Rate and US Unemployment.",
        default_params={"sahm_trigger": 0.50},
        compute_fn=_compute_fed_sahm,
        band_compute_fn=_bands_fed_sahm,
        symbolic_fn=_symbolic_fed_sahm,
        band_symbolic_fn=_band_symbolic_fed_sahm,
        band_plots=(
            BandPlotSpec("fed_funds_rate", "Fed Funds Rate (%)", "#38BDF8", 1, "dashed", "p_dff"),
            BandPlotSpec("unemployment_rate", "Unemployment (%)", "#FF2E93", 1, "dotted", "p_unrate"),
        ),
        overlay=False,
        is_causal=True,
        external_feeds=("fred_dff", "fred_unrate", "fred_sahm"),
        param_descriptions={"sahm_trigger": "Sahm Rule recession trigger in percentage points (default 0.50)"},
    )
)


# ===========================================================================
# 32. ITC_FinancialConditions_DXY (NFCI, CPI YoY & US Dollar Index)
# ===========================================================================


def _bands_nfci_dxy(inputs: OHLCVInputs, params: dict[str, int | float]) -> dict[str, np.ndarray]:
    nfci = get_aux_series(inputs, "fred_nfci")
    cpi = np.maximum(get_aux_series(inputs, "fred_cpi"), 1.0)
    dxy = get_aux_series(inputs, "fred_dxy")

    w_yr = inputs.scale_days_to_bars(365.0, min_bars=4)
    n = len(cpi)
    cpi_yoy = np.zeros(n, dtype=np.float64)
    for t in range(n):
        idx = max(0, t - w_yr)
        cpi_yoy[t] = ((cpi[t] - cpi[idx]) / max(cpi[idx], 1.0)) * 100.0

    return {
        "nfci": nfci,
        "cpi_yoy_pct": cpi_yoy,
        "dxy_index": dxy,
    }


def _compute_nfci_dxy(inputs: OHLCVInputs, params: dict[str, int | float]) -> np.ndarray:
    return _bands_nfci_dxy(inputs, params)["nfci"]


def _symbolic_nfci_dxy(params: dict[str, int | float]) -> sp.Expr:
    return ExternalSeries(sp.Symbol("FRED:NFCI"), sp.Symbol("D"))


def _band_symbolic_nfci_dxy(params: dict[str, int | float]) -> dict[str, sp.Expr]:
    return {"dxy_index": ExternalSeries(sp.Symbol("TVC:DXY"), sp.Symbol("D"))}


ITC_NFCI_DXY_SPEC = REGISTRY.register(
    IndicatorSpec(
        name="ITC_FinancialConditions_DXY",
        title="ITC Financial Conditions (NFCI), CPI YoY Inflation & DXY",
        category="itc_macro",
        description="Chicago Fed National Financial Conditions Index (positive = tighter stress) paired with CPI YoY inflation and USD strength.",
        default_params={"stress_threshold": 0.0},
        compute_fn=_compute_nfci_dxy,
        band_compute_fn=_bands_nfci_dxy,
        symbolic_fn=_symbolic_nfci_dxy,
        band_symbolic_fn=_band_symbolic_nfci_dxy,
        band_plots=(BandPlotSpec("dxy_index", "US Dollar Index (DXY)", "#F59E0B", 1, "dashed", "p_dxy"),),
        overlay=False,
        is_causal=True,
        external_feeds=("fred_nfci", "fred_cpi", "fred_dxy"),
        param_descriptions={"stress_threshold": "NFCI tight-conditions boundary (default 0.0)"},
    )
)


# ===========================================================================
# 33. ITC_MacroEquityValuation (Composite 0-1 Macro Stress & Equity Valuation)
# ===========================================================================


def _bands_macro_valuation(inputs: OHLCVInputs, params: dict[str, int | float]) -> dict[str, np.ndarray]:
    spx = np.maximum(get_aux_series(inputs, "spx_close"), 1.0)
    debt_gdp = get_aux_series(inputs, "fred_debt_gdp")
    mort30 = get_aux_series(inputs, "fred_mortgage30")
    nfci = get_aux_series(inputs, "fred_nfci")
    yc = get_aux_series(inputs, "fred_t10y2y")
    sahm = get_aux_series(inputs, "fred_sahm")

    w_200w = inputs.scale_weeks_to_bars(200.0, min_bars=12)
    spx_ext = np.log(spx / np.maximum(_sma_kernel(spx, w_200w), 1.0))

    r_spx = normalize_to_risk_0_1(spx_ext, causal=False)
    r_nfci = normalize_to_risk_0_1(nfci, causal=False)
    r_yc = normalize_to_risk_0_1(-yc, causal=False)
    r_rates = normalize_to_risk_0_1(mort30, causal=False)
    r_sahm = normalize_to_risk_0_1(sahm, causal=False)
    r_debt = normalize_to_risk_0_1(debt_gdp, causal=False)

    macro_risk = normalize_to_risk_0_1(
        0.25 * r_spx + 0.20 * r_nfci + 0.20 * r_yc + 0.15 * r_rates + 0.10 * r_sahm + 0.10 * r_debt,
        causal=False,
    )
    return {
        "macro_risk": macro_risk,
        "spx_valuation_risk": r_spx,
        "debt_to_gdp": debt_gdp,
        "mortgage_30y": mort30,
    }


def _compute_macro_valuation(inputs: OHLCVInputs, params: dict[str, int | float]) -> np.ndarray:
    return _bands_macro_valuation(inputs, params)["macro_risk"]


def _symbolic_macro_valuation(params: dict[str, int | float]) -> sp.Expr:
    spx = ExternalSeries(sp.Symbol("SP:SPX"), sp.Symbol("D"))
    nfci = ExternalSeries(sp.Symbol("FRED:NFCI"), sp.Symbol("D"))
    yc = ExternalSeries(sp.Symbol("FRED:T10Y2Y"), sp.Symbol("D"))
    spx_ext = sp.log(sp.Max(spx, sp.Float(1.0)) / sp.Max(SMA(spx, 1400), sp.Float(1.0)))
    raw = sp.Float(1.2) * spx_ext + sp.Float(0.6) * nfci - sp.Float(0.4) * yc
    return sp.Min(sp.Float(1.0), sp.Max(sp.Float(0.0), sp.Float(0.5) + sp.Float(0.5) * sp.tanh(raw)))


ITC_MACRO_VALUATION_SPEC = REGISTRY.register(
    IndicatorSpec(
        name="ITC_MacroEquityValuation",
        title="ITC Composite Macro Stress & Equity Valuation Risk (0-1)",
        category="itc_macro",
        description="Combines S&P 500 200W valuation extension, NFCI stress, Treasury yield inversion, 30Y mortgage rates, Debt-to-GDP, and Sahm Rule onto [0, 1].",
        default_params={"spx_ma_weeks": 200},
        compute_fn=_compute_macro_valuation,
        band_compute_fn=_bands_macro_valuation,
        symbolic_fn=_symbolic_macro_valuation,
        overlay=False,
        is_causal=False,
        risk_scale=True,
        external_feeds=("spx_close", "fred_debt_gdp", "fred_mortgage30", "fred_nfci", "fred_t10y2y", "fred_sahm"),
        param_descriptions={"spx_ma_weeks": "S&P 500 long-term valuation moving average in weeks (default 200)"},
    )
)


__all__ = [
    "ITC_FED_SAHM_SPEC",
    "ITC_M2_SPEC",
    "ITC_MACRO_VALUATION_SPEC",
    "ITC_NET_LIQUIDITY_SPEC",
    "ITC_NFCI_DXY_SPEC",
    "ITC_YIELD_CURVE_SPEC",
]
