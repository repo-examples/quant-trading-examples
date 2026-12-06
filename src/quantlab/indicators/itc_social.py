"""Into The Cryptoverse (ITC) Social Attention Risk & Master Composite Risk Indicators (2 Dual Neuro-Symbolic Indicators)."""

from __future__ import annotations

import numpy as np
import sympy as sp

from quantlab.data.itc_providers import get_aux_series
from quantlab.indicators.itc_cycle import (
    _sma_kernel,
    compute_price_risk_components,
    normalize_to_risk_0_1,
)
from quantlab.indicators.itc_macro import _bands_macro_valuation
from quantlab.indicators.itc_onchain import _bands_composite_onchain
from quantlab.indicators.registry import (
    CLOSE,
    REGISTRY,
    SMA,
    BandPlotSpec,
    IndicatorSpec,
    InputSource,
    OHLCVInputs,
    Stdev,
)

# ===========================================================================
# 34. ITC_SocialRisk (Fear & Greed + Retail Attention Velocity)
# ===========================================================================


def _bands_social_risk(inputs: OHLCVInputs, params: dict[str, int | float]) -> dict[str, np.ndarray]:
    fg = np.clip(get_aux_series(inputs, "fear_greed"), 0.0, 100.0) / 100.0
    wiki = np.maximum(get_aux_series(inputs, "wiki_views"), 1.0)
    w_smooth = inputs.scale_days_to_bars(float(params["smooth_days"]), min_bars=2)
    log_wiki = np.log(wiki)
    wiki_risk = normalize_to_risk_0_1(_sma_kernel(log_wiki, w_smooth), causal=False)
    fg_smooth = _sma_kernel(fg, w_smooth)

    w_fg = float(params["w_fear_greed"])
    w_wk = float(params["w_attention"])
    w_tot = max(w_fg + w_wk, 1e-9)
    social_risk = normalize_to_risk_0_1((w_fg * fg_smooth + w_wk * wiki_risk) / w_tot, causal=False)
    return {
        "social_risk": social_risk,
        "fear_greed_norm": fg_smooth,
        "attention_velocity_risk": wiki_risk,
    }


def _compute_social_risk(inputs: OHLCVInputs, params: dict[str, int | float]) -> np.ndarray:
    return _bands_social_risk(inputs, params)["social_risk"]


def _symbolic_social_risk(params: dict[str, int | float]) -> sp.Expr:
    s_days = sp.Symbol("smooth_days", integer=True, positive=True)
    feed = InputSource(sp.Symbol("social_sentiment_feed"))
    norm = (SMA(feed, s_days) - SMA(feed, 180)) / sp.Max(Stdev(feed, 180), sp.Float(1e-6))
    return sp.Min(sp.Float(1.0), sp.Max(sp.Float(0.0), sp.Float(0.5) + sp.Float(0.5) * sp.tanh(sp.Float(0.6) * norm)))


ITC_SOCIAL_RISK_SPEC = REGISTRY.register(
    IndicatorSpec(
        name="ITC_SocialRisk",
        title="ITC Social Sentiment & Retail Attention Risk (0-1)",
        category="itc_social",
        description="Measures retail crowd euphoria on a 0-1 scale by blending Alternative.me Fear & Greed (55%) with Wikimedia Pageviews attention velocity (45%).",
        default_params={"smooth_days": 7, "w_fear_greed": 0.55, "w_attention": 0.45},
        compute_fn=_compute_social_risk,
        band_compute_fn=_bands_social_risk,
        symbolic_fn=_symbolic_social_risk,
        overlay=False,
        is_causal=False,
        risk_scale=True,
        external_feeds=("fear_greed", "wiki_views"),
        param_descriptions={
            "smooth_days": "Smoothing horizon in calendar days (default 7)",
            "w_fear_greed": "Weight on Fear & Greed sentiment component",
            "w_attention": "Weight on Wikipedia retail attention component",
        },
    )
)


# ===========================================================================
# 35. ITC_MasterCompositeRisk (Unified 4-Pillar ITC Risk 0-1)
# ===========================================================================


def _bands_master_risk(inputs: OHLCVInputs, params: dict[str, int | float]) -> dict[str, np.ndarray]:
    r_price = compute_price_risk_components(inputs)["risk_score"]
    r_onchain = _bands_composite_onchain(inputs, {"smoothing_days": 7})["onchain_risk"]
    r_social = _bands_social_risk(inputs, {"smooth_days": 7, "w_fear_greed": 0.55, "w_attention": 0.45})["social_risk"]
    r_macro = _bands_macro_valuation(inputs, {"spx_ma_weeks": 200})["macro_risk"]

    wp = float(params["w_price"])
    wo = float(params["w_onchain"])
    ws = float(params["w_social"])
    wm = float(params["w_macro"])
    w_sum = max(wp + wo + ws + wm, 1e-9)

    master_raw = (wp * r_price + wo * r_onchain + ws * r_social + wm * r_macro) / w_sum
    master = np.clip(master_raw, 0.0, 1.0)
    return {
        "master_risk": master,
        "price_risk": r_price,
        "onchain_risk": r_onchain,
        "social_risk": r_social,
        "macro_risk": r_macro,
    }


def _compute_master_risk(inputs: OHLCVInputs, params: dict[str, int | float]) -> np.ndarray:
    return _bands_master_risk(inputs, params)["master_risk"]


def _symbolic_master_risk(params: dict[str, int | float]) -> sp.Expr:
    wp = sp.Symbol("w_price", real=True)
    wo = sp.Symbol("w_onchain", real=True)
    ws = sp.Symbol("w_social", real=True)
    wm = sp.Symbol("w_macro", real=True)
    ext_p = sp.log(sp.Max(CLOSE, sp.Float(1e-12)) / sp.Max(SMA(CLOSE, 350), sp.Float(1e-12)))
    p_risk = sp.Float(0.5) + sp.Float(0.5) * sp.tanh(sp.Float(1.2) * ext_p)
    ext_feed = InputSource(sp.Symbol("itc_external_risk_blend"))
    ext_risk = sp.Min(sp.Float(1.0), sp.Max(sp.Float(0.0), ext_feed))
    return (wp * p_risk + (wo + ws + wm) * ext_risk) / sp.Max(wp + wo + ws + wm, sp.Float(1e-6))


def _band_symbolic_master_risk(params: dict[str, int | float]) -> dict[str, sp.Expr]:
    ext_p = sp.log(sp.Max(CLOSE, sp.Float(1e-12)) / sp.Max(SMA(CLOSE, 350), sp.Float(1e-12)))
    return {"price_risk": sp.Float(0.5) + sp.Float(0.5) * sp.tanh(sp.Float(1.2) * ext_p)}


ITC_MASTER_RISK_SPEC = REGISTRY.register(
    IndicatorSpec(
        name="ITC_MasterCompositeRisk",
        title="ITC Master 4-Pillar Composite Risk (Price + On-Chain + Social + Macro)",
        category="itc_social",
        description=(
            "Unified 0.0-1.0 cycle allocation gauge blending Price Risk (45%), On-Chain Risk (25%), "
            "Social Attention Risk (15%), and Macro Stress Risk (15%)."
        ),
        default_params={
            "w_price": 0.45,
            "w_onchain": 0.25,
            "w_social": 0.15,
            "w_macro": 0.15,
        },
        compute_fn=_compute_master_risk,
        band_compute_fn=_bands_master_risk,
        symbolic_fn=_symbolic_master_risk,
        band_symbolic_fn=_band_symbolic_master_risk,
        band_plots=(BandPlotSpec("price_risk", "Price Risk Component", "#00F5D4", 1, "dashed", "p_m_price"),),
        overlay=False,
        is_causal=False,
        risk_scale=True,
        external_feeds=(
            "market_cap",
            "realized_cap",
            "mvrv",
            "issuance_usd",
            "terminal_price",
            "realized_price",
            "tx_vol_usd",
            "fear_greed",
            "wiki_views",
            "spx_close",
            "fred_debt_gdp",
            "fred_mortgage30",
            "fred_nfci",
            "fred_t10y2y",
            "fred_sahm",
        ),
        param_descriptions={
            "w_price": "Weight on Price Risk pillar (default 0.45)",
            "w_onchain": "Weight on Composite On-Chain Risk pillar (default 0.25)",
            "w_social": "Weight on Social Risk pillar (default 0.15)",
            "w_macro": "Weight on Macro Stress & Equity Valuation pillar (default 0.15)",
        },
    )
)


__all__ = [
    "ITC_MASTER_RISK_SPEC",
    "ITC_SOCIAL_RISK_SPEC",
]
