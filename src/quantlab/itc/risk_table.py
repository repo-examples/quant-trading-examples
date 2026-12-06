"""Into The Cryptoverse (ITC) Multi-Asset Risk Dashboard Table across Crypto, Commodities, Equities & Indices."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from quantlab.data.itc_providers import ITC_WATCHLIST
from quantlab.data.loader import DataProvider, fetch_ohlcv
from quantlab.indicators.itc_cycle import (
    _bands_200wma,
    _bands_bmsb,
    _bands_mayer,
    _bands_stbr,
    compute_price_risk_components,
)
from quantlab.indicators.registry import OHLCVInputs


@dataclass(frozen=True)
class RiskTableRow:
    """Snapshot row for a single asset in the ITC Multi-Asset Risk Table."""

    symbol: str
    label: str
    asset_class: str
    price: float
    price_risk: float
    stbr: float
    bmsb_status: str
    bmsb_ext_pct: float
    mayer_multiple: float
    ext_200w_pct: float
    risk_zone: str
    provider_used: str


# Realistic base price multipliers for synthetic offline Multi-Asset Risk Table demonstration
_SYNTHETIC_PRICE_SCALE: dict[str, float] = {
    "BTC-USD": 680.0,
    "ETH-USD": 32.0,
    "SOL-USD": 1.65,
    "ADA-USD": 0.0065,
    "LINK-USD": 0.16,
    "XRP-USD": 0.0062,
    "AVAX-USD": 0.34,
    "DOT-USD": 0.072,
    "GC=F": 24.5,
    "^GSPC": 55.0,
    "DX-Y.NYB": 1.03,
    "CRYPTO:TOTAL": 2.4e10,
    "CRYPTO:TOTAL3": 7.2e9,
}


def classify_risk_zone(risk_value: float) -> str:
    """Map a 0.0-1.0 risk score onto canonical ITC allocation zones."""
    r = float(risk_value)
    if r < 0.20:
        return "Deep Value"
    if r < 0.40:
        return "Accumulate"
    if r < 0.60:
        return "Neutral"
    if r < 0.80:
        return "Caution"
    return "Bubble"


def build_multi_asset_risk_table(
    symbols: list[dict[str, str]] | None = None,
    provider: DataProvider = "synthetic",
    timeframe: str = "1D",
    bars: int = 450,
    seed: int = 42,
    allow_network: bool = False,
) -> list[RiskTableRow]:
    """Evaluate ITC Risk, STBR, BMSB, Mayer Multiple & 200W Extension across the ITC watchlist."""
    watchlist = symbols if symbols is not None else [dict(item) for item in ITC_WATCHLIST]
    rows: list[RiskTableRow] = []

    for idx, entry in enumerate(watchlist):
        sym = entry["symbol"]
        label = entry.get("label", sym)
        asset_class = entry.get("asset_class", "Crypto")

        eff_provider: DataProvider = provider
        if not allow_network or sym.startswith("CRYPTO:"):
            eff_provider = "synthetic"

        ds = fetch_ohlcv(
            symbol=sym if eff_provider != "synthetic" else f"SYNTH:ITC_{sym}",
            provider=eff_provider,
            timeframe=timeframe,
            bars=bars,
            seed=seed + idx * 17,
            fallback_to_synthetic=True,
        )
        df = ds.df.copy()
        if ds.provider == "synthetic":
            scale = _SYNTHETIC_PRICE_SCALE.get(sym, 1.0)
            for col in ("open", "high", "low", "close"):
                df[col] = df[col].to_numpy(dtype=np.float64) * scale

        inputs = OHLCVInputs.from_dataframe(df, timeframe=ds.canonical_timeframe, symbol=sym)
        price_last = float(inputs.close[-1])

        risk_comp = compute_price_risk_components(inputs)
        price_risk = float(risk_comp["risk_score"][-1])

        stbr_bands = _bands_stbr(inputs, {"sma_weeks": 20})
        stbr_val = float(stbr_bands["stbr"][-1])

        bmsb_bands = _bands_bmsb(inputs, {"sma_weeks": 20, "ema_weeks": 21})
        sma_20w = float(bmsb_bands["sma_20w"][-1])
        ema_21w = float(bmsb_bands["ema_21w"][-1])
        bmsb_hi = max(sma_20w, ema_21w)
        bmsb_lo = min(sma_20w, ema_21w)
        if price_last > bmsb_hi:
            bmsb_status = "Above BMSB"
        elif price_last < bmsb_lo:
            bmsb_status = "Below BMSB"
        else:
            bmsb_status = "Inside BMSB"
        bmsb_ext_pct = float(bmsb_bands["bmsb_extension_pct"][-1])

        mayer_val = float(_bands_mayer(inputs, {"sma_days": 200})["mayer_multiple"][-1])
        w200_bands = _bands_200wma(inputs, {"ma_weeks": 200, "roc_weeks": 4})
        ext_200w_pct = (float(w200_bands["extension_multiple"][-1]) - 1.0) * 100.0

        rows.append(
            RiskTableRow(
                symbol=sym,
                label=label,
                asset_class=asset_class,
                price=price_last,
                price_risk=price_risk,
                stbr=stbr_val,
                bmsb_status=bmsb_status,
                bmsb_ext_pct=bmsb_ext_pct,
                mayer_multiple=mayer_val,
                ext_200w_pct=ext_200w_pct,
                risk_zone=classify_risk_zone(price_risk),
                provider_used=ds.provider,
            )
        )

    rows.sort(key=lambda r: r.price_risk)
    return rows
