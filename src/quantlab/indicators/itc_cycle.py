"""Into The Cryptoverse (ITC) Cycle, Valuation & Price Risk Indicators (13 Dual Neuro-Symbolic Indicators)."""

from __future__ import annotations

import numba
import numpy as np
import sympy as sp

from quantlab.indicators.baselines import _ema_kernel
from quantlab.indicators.registry import (
    BAR_INDEX,
    CLOSE,
    EMA,
    REGISTRY,
    SMA,
    BandFillSpec,
    BandPlotSpec,
    IndicatorSpec,
    Lag,
    Lowest,
    OHLCVInputs,
    Stdev,
)


@numba.njit(cache=True)
def _sma_kernel(series: np.ndarray, window: int) -> np.ndarray:
    """Strictly causal Simple Moving Average with expanding warm-up (finite everywhere)."""
    n = len(series)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    w = max(1, window)
    running = 0.0
    for t in range(n):
        running += series[t]
        if t < w:
            out[t] = running / float(t + 1)
        else:
            running -= series[t - w]
            out[t] = running / float(w)
    return out


@numba.njit(cache=True)
def _rolling_std_kernel(series: np.ndarray, window: int) -> np.ndarray:
    """Strictly causal rolling standard deviation with expanding warm-up."""
    n = len(series)
    out = np.zeros(n, dtype=np.float64)
    if n < 2:
        return out
    w = max(2, window)
    for t in range(1, n):
        start = t - w + 1 if t >= w else 0
        cnt = t - start + 1
        mean = 0.0
        for k in range(start, t + 1):
            mean += series[k]
        mean /= float(cnt)
        var = 0.0
        for k in range(start, t + 1):
            d = series[k] - mean
            var += d * d
        out[t] = np.sqrt(var / float(cnt))
    return out


@numba.njit(cache=True)
def _rolling_lowest_kernel(series: np.ndarray, window: int) -> np.ndarray:
    n = len(series)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    w = max(1, window)
    for t in range(n):
        start = t - w + 1 if t >= w else 0
        mn = series[start]
        for k in range(start + 1, t + 1):
            if series[k] < mn:
                mn = series[k]
        out[t] = mn
    return out


@numba.njit(cache=True)
def _rolling_highest_kernel(series: np.ndarray, window: int) -> np.ndarray:
    n = len(series)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    w = max(1, window)
    for t in range(n):
        start = t - w + 1 if t >= w else 0
        mx = series[start]
        for k in range(start + 1, t + 1):
            if series[k] > mx:
                mx = series[k]
        out[t] = mx
    return out


def _weighted_linreg(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """Closed-form weighted linear regression y = a * x + b."""
    sw = float(np.sum(w))
    if sw <= 1e-15 or len(x) < 2:
        return 0.0, float(np.mean(y)) if len(y) else 0.0
    mx = float(np.sum(w * x) / sw)
    my = float(np.sum(w * y) / sw)
    dx = x - mx
    denom = float(np.sum(w * dx * dx))
    if denom <= 1e-15:
        return 0.0, my
    slope = float(np.sum(w * dx * (y - my)) / denom)
    intercept = my - slope * mx
    return slope, intercept


def fit_non_bubble_log_regression(
    close: np.ndarray,
    days: np.ndarray,
    iterations: int = 3,
    diminishing_decay: float = 0.25,
) -> dict[str, np.ndarray | float]:
    """Fit Benjamin Cowen-style Non-Bubble Iterative Logarithmic Regression (`ln P = a * ln(t) + b`).

    Down-weights euphoric upper-bubble residuals iteratively so macro peaks do not distort
    long-term fair value, and scales corridor bands by diminishing-returns factor `(t/t0)^(-decay)`.
    """
    n = len(close)
    if n == 0:
        empty = np.empty(0, dtype=np.float64)
        return {
            "slope": 0.0,
            "intercept": 0.0,
            "fair_value": empty,
            "log_fair_value": empty,
            "scaled_residual": empty,
            "amp_factor": empty,
            "log_reg_risk": empty,
        }

    log_p = np.log(np.maximum(close.astype(np.float64), 1e-12))
    log_t = np.log(np.maximum(days.astype(np.float64), 1.0))

    if n < 3 or float(np.std(log_p)) < 1e-12:
        fv = np.full(n, float(np.mean(np.maximum(close, 1e-12))), dtype=np.float64)
        return {
            "slope": 0.0,
            "intercept": float(np.mean(log_p)),
            "fair_value": fv,
            "log_fair_value": np.log(fv),
            "scaled_residual": np.zeros(n, dtype=np.float64),
            "amp_factor": np.ones(n, dtype=np.float64),
            "log_reg_risk": np.full(n, 0.5, dtype=np.float64),
        }

    weights = np.ones(n, dtype=np.float64)
    slope, intercept = _weighted_linreg(log_t, log_p, weights)
    for _ in range(max(1, int(iterations))):
        pred = slope * log_t + intercept
        resid = log_p - pred
        scale = max(float(np.median(np.abs(resid))) * 1.4826, float(np.std(resid)) * 0.5, 1e-6)
        # Iteratively down-weight upper bubble spikes (> 0.6 sigma above fair value)
        excess_up = np.maximum(0.0, (resid - 0.6 * scale) / scale)
        weights = 1.0 / (1.0 + excess_up * excess_up)
        slope, intercept = _weighted_linreg(log_t, log_p, weights)

    log_fv = slope * log_t + intercept
    fair_value = np.exp(log_fv)

    # Diminishing returns envelope amplitude
    t_ratio = np.maximum(days / max(float(days[0]), 1.0), 1.0)
    amp = np.power(t_ratio, -max(0.0, float(diminishing_decay)))
    raw_resid = log_p - log_fv
    scaled_resid = raw_resid / np.maximum(amp, 1e-6)
    log_reg_risk = normalize_to_risk_0_1(scaled_resid, causal=False)

    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "fair_value": fair_value,
        "log_fair_value": log_fv,
        "scaled_residual": scaled_resid,
        "amp_factor": amp,
        "log_reg_risk": log_reg_risk,
    }


def normalize_to_risk_0_1(
    raw_score: np.ndarray,
    causal: bool = False,
    min_warmup: int = 20,
) -> np.ndarray:
    """Normalize an arbitrary unbounded valuation score cleanly onto `[0.0, 1.0]`.

    - `causal=False` (default ITC visual fidelity): robust empirical `[p005, p995]` min-max scaling.
    - `causal=True` (walk-forward backtest mode): strictly expanding causal `[min, max]` up to bar `t`.
    """
    arr = np.asarray(raw_score, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    finite = arr[np.isfinite(arr)]
    if len(finite) == 0 or float(np.ptp(finite)) < 1e-12:
        return np.full(n, 0.5, dtype=np.float64)

    if not causal:
        lo = float(np.quantile(finite, 0.005))
        hi = float(np.quantile(finite, 0.995))
        span = hi - lo
        if span < 1e-12:
            lo = float(np.min(finite))
            hi = float(np.max(finite))
            span = max(hi - lo, 1e-12)
        out = np.clip((arr - lo) / span, 0.0, 1.0)
        return np.where(np.isfinite(out), out, 0.5)

    # Strictly causal expanding min-max scaling
    out = np.full(n, 0.5, dtype=np.float64)
    run_min = float(arr[0]) if np.isfinite(arr[0]) else 0.0
    run_max = run_min
    warm = max(5, int(min_warmup))
    for t in range(n):
        v = float(arr[t])
        if not np.isfinite(v):
            out[t] = out[t - 1] if t > 0 else 0.5
            continue
        if v < run_min:
            run_min = v
        if v > run_max:
            run_max = v
        span = run_max - run_min
        if t < warm or span < 1e-12:
            out[t] = 0.5
        else:
            out[t] = min(max((v - run_min) / span, 0.0), 1.0)
    return out


def compute_price_risk_components(
    inputs: OHLCVInputs,
    w_logreg: float = 0.50,
    w_ma: float = 0.35,
    w_vol: float = 0.15,
    diminishing_decay: float = 0.25,
    genesis_offset_days: float = 365.0,
    causal_mode: int = 0,
) -> dict[str, np.ndarray]:
    """Compute ITC Composite 0-1 Price Risk and its sub-components.

    Blends:
      - Non-bubble iterative log-regression diminishing-returns residual (`w_logreg`)
      - Multi-MA diminishing-returns extensions across 20W/50W/200W (`w_ma`)
      - Volatility-normalized 90D log-momentum (`w_vol`)
    """
    n = inputs.length
    close = np.maximum(inputs.close.astype(np.float64), 1e-12)
    log_p = np.log(close)
    days = inputs.calendar_days_array(genesis_offset_days=genesis_offset_days)
    is_causal = bool(int(causal_mode) != 0)

    w20w = inputs.scale_weeks_to_bars(20.0, min_bars=4)
    w50w = inputs.scale_weeks_to_bars(50.0, min_bars=8)
    w200w = inputs.scale_weeks_to_bars(200.0, min_bars=12)
    w90d = inputs.scale_days_to_bars(90.0, min_bars=5)

    sma_20w = np.maximum(_sma_kernel(close, w20w), 1e-12)
    sma_50w = np.maximum(_sma_kernel(close, w50w), 1e-12)
    sma_200w = np.maximum(_sma_kernel(close, w200w), 1e-12)

    t_ratio = np.maximum(days / max(float(days[0]), 1.0), 1.0)
    amp = np.power(t_ratio, -max(0.0, float(diminishing_decay)))

    # 1. Log-Regression Residual Component
    if not is_causal:
        fit = fit_non_bubble_log_regression(
            close=close,
            days=days,
            iterations=3,
            diminishing_decay=diminishing_decay,
        )
        fair_value = np.asarray(fit["fair_value"], dtype=np.float64)
        logreg_raw = np.asarray(fit["scaled_residual"], dtype=np.float64)
    else:
        # Strictly causal expanding OLS in log-log space
        log_t = np.log(np.maximum(days, 1.0))
        fair_value = np.empty(n, dtype=np.float64)
        logreg_raw = np.zeros(n, dtype=np.float64)
        sx = 0.0
        sy = 0.0
        sxx = 0.0
        sxy = 0.0
        for t in range(n):
            xt = float(log_t[t])
            yt = float(log_p[t])
            sx += xt
            sy += yt
            sxx += xt * xt
            sxy += xt * yt
            cnt = float(t + 1)
            denom = cnt * sxx - sx * sx
            if t >= 10 and denom > 1e-12:
                a = (cnt * sxy - sx * sy) / denom
                b = (sy - a * sx) / cnt
                lfv = a * xt + b
            else:
                lfv = sy / cnt
            fair_value[t] = float(np.exp(lfv))
            logreg_raw[t] = (yt - lfv) / max(float(amp[t]), 1e-6)

    # 2. Multi-MA Diminishing-Returns Extension Component (20W, 50W, 200W)
    ext_20w = np.log(close / sma_20w)
    ext_50w = np.log(close / sma_50w)
    ext_200w = np.log(close / sma_200w)
    ma_raw = (0.25 * ext_20w + 0.35 * ext_50w + 0.40 * ext_200w) / np.maximum(amp, 1e-6)

    # 3. Volatility-Normalized 90D Momentum Component
    ret_1 = np.zeros(n, dtype=np.float64)
    if n > 1:
        ret_1[1:] = np.diff(log_p)
    roll_vol = np.maximum(_rolling_std_kernel(ret_1, w90d), 1e-4)
    mom_90 = np.zeros(n, dtype=np.float64)
    for t in range(n):
        idx_lag = max(0, t - w90d)
        mom_90[t] = (log_p[t] - log_p[idx_lag]) / (roll_vol[t] * np.sqrt(float(max(1, t - idx_lag))))

    comp_logreg = normalize_to_risk_0_1(logreg_raw, causal=is_causal)
    comp_ma = normalize_to_risk_0_1(ma_raw, causal=is_causal)
    comp_vol = normalize_to_risk_0_1(mom_90, causal=is_causal)

    w_sum = max(float(w_logreg) + float(w_ma) + float(w_vol), 1e-9)
    blended = (
        float(w_logreg) * comp_logreg + float(w_ma) * comp_ma + float(w_vol) * comp_vol
    ) / w_sum
    risk_score = normalize_to_risk_0_1(blended, causal=is_causal)

    return {
        "risk_score": risk_score,
        "logreg_component": comp_logreg,
        "ma_component": comp_ma,
        "vol_component": comp_vol,
        "fair_value": fair_value,
    }


def project_risk_price_levels(
    inputs: OHLCVInputs,
    risk_levels: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
    genesis_offset_days: float = 365.0,
    diminishing_decay: float = 0.25,
) -> dict[float, float]:
    """Project USD price targets corresponding to each 0.1 risk level at the latest bar."""
    n = inputs.length
    if n == 0:
        return {float(r): 0.0 for r in risk_levels}
    close = np.maximum(inputs.close.astype(np.float64), 1e-12)
    days = inputs.calendar_days_array(genesis_offset_days=genesis_offset_days)
    fit = fit_non_bubble_log_regression(close, days, iterations=3, diminishing_decay=diminishing_decay)
    scaled_res = np.asarray(fit["scaled_residual"], dtype=np.float64)
    log_fv_last = float(np.asarray(fit["log_fair_value"], dtype=np.float64)[-1])
    amp_last = float(np.asarray(fit["amp_factor"], dtype=np.float64)[-1])

    lo = float(np.quantile(scaled_res, 0.01)) if n > 10 else -0.5
    hi = float(np.quantile(scaled_res, 0.99)) if n > 10 else 0.8
    if hi - lo < 1e-6:
        lo, hi = -0.4, 0.6

    out: dict[float, float] = {}
    for lvl in risk_levels:
        target_res = lo + float(lvl) * (hi - lo)
        out[float(lvl)] = float(np.exp(log_fv_last + target_res * amp_last))
    return out


# ===========================================================================
# 1. ITC_PriceRisk
# ===========================================================================


def _compute_price_risk(inputs: OHLCVInputs, params: dict[str, int | float]) -> np.ndarray:
    return compute_price_risk_components(
        inputs,
        w_logreg=float(params["w_logreg"]),
        w_ma=float(params["w_ma"]),
        w_vol=float(params["w_vol"]),
        diminishing_decay=float(params["diminishing_decay"]),
        genesis_offset_days=float(params["genesis_offset_days"]),
        causal_mode=int(params["causal_mode"]),
    )["risk_score"]


def _bands_price_risk(inputs: OHLCVInputs, params: dict[str, int | float]) -> dict[str, np.ndarray]:
    return compute_price_risk_components(
        inputs,
        w_logreg=float(params["w_logreg"]),
        w_ma=float(params["w_ma"]),
        w_vol=float(params["w_vol"]),
        diminishing_decay=float(params["diminishing_decay"]),
        genesis_offset_days=float(params["genesis_offset_days"]),
        causal_mode=int(params["causal_mode"]),
    )


def _symbolic_price_risk(params: dict[str, int | float]) -> sp.Expr:
    w_lr = sp.Symbol("w_logreg", real=True)
    w_ma = sp.Symbol("w_ma", real=True)
    w_vol = sp.Symbol("w_vol", real=True)
    decay = sp.Symbol("diminishing_decay", real=True)
    g_off = sp.Symbol("genesis_offset_days", positive=True)

    log_c = sp.log(sp.Max(CLOSE, sp.Float(1e-12)))
    amp = ((BAR_INDEX + g_off) / g_off) ** (-decay)
    ma_ext = (
        sp.Float(0.25) * sp.log(CLOSE / sp.Max(SMA(CLOSE, 140), sp.Float(1e-12)))
        + sp.Float(0.35) * sp.log(CLOSE / sp.Max(SMA(CLOSE, 350), sp.Float(1e-12)))
        + sp.Float(0.40) * sp.log(CLOSE / sp.Max(SMA(CLOSE, 1400), sp.Float(1e-12)))
    ) / sp.Max(amp, sp.Float(1e-6))
    lr_proxy = (log_c - SMA(log_c, 350)) / sp.Max(Stdev(log_c, 350), sp.Float(1e-6))
    vol_mom = (log_c - Lag(log_c, 90)) / sp.Max(Stdev(log_c - Lag(log_c, 1), 90) * sp.Float(9.4868), sp.Float(1e-4))
    raw = (w_lr * lr_proxy + w_ma * ma_ext + w_vol * vol_mom) / sp.Max(w_lr + w_ma + w_vol, sp.Float(1e-6))
    return sp.Min(sp.Float(1.0), sp.Max(sp.Float(0.0), sp.Float(0.5) + sp.Float(0.5) * sp.tanh(sp.Float(0.65) * raw)))


ITC_PRICE_RISK_SPEC = REGISTRY.register(
    IndicatorSpec(
        name="ITC_PriceRisk",
        title="ITC Composite 0-1 Price Risk Metric",
        category="itc_cycle",
        description=(
            "Into The Cryptoverse flagship 0.0-1.0 Price Risk Metric blending non-bubble iterative "
            "logarithmic regression residuals (50%), diminishing-returns 20W/50W/200W MA extensions (35%), "
            "and volatility-normalized 90D momentum (15%)."
        ),
        default_params={
            "w_logreg": 0.50,
            "w_ma": 0.35,
            "w_vol": 0.15,
            "diminishing_decay": 0.25,
            "genesis_offset_days": 365.0,
            "causal_mode": 0,
        },
        compute_fn=_compute_price_risk,
        band_compute_fn=_bands_price_risk,
        symbolic_fn=_symbolic_price_risk,
        overlay=False,
        is_causal=False,
        risk_scale=True,
        param_descriptions={
            "w_logreg": "Weight on non-bubble log-regression residual",
            "w_ma": "Weight on diminishing-returns 20W/50W/200W MA extensions",
            "w_vol": "Weight on volatility-normalized 90D momentum",
            "diminishing_decay": "Diminishing returns amplitude exponent",
            "genesis_offset_days": "Calendar offset days from asset genesis",
            "causal_mode": "0 = Full-sample ITC visual fit; 1 = Strict causal expanding fit",
        },
    )
)


# ===========================================================================
# 2. ITC_LogRegressionBands (Cowen Corridor & 9-Band Rainbow)
# ===========================================================================


def _bands_log_regression(inputs: OHLCVInputs, params: dict[str, int | float]) -> dict[str, np.ndarray]:
    close = np.maximum(inputs.close.astype(np.float64), 1e-12)
    days = inputs.calendar_days_array(genesis_offset_days=float(params["genesis_offset_days"]))
    fit = fit_non_bubble_log_regression(
        close=close,
        days=days,
        iterations=int(params["fit_iterations"]),
        diminishing_decay=float(params["diminishing_decay"]),
    )
    log_fv = np.asarray(fit["log_fair_value"], dtype=np.float64)
    amp = np.asarray(fit["amp_factor"], dtype=np.float64)
    scaled_res = np.asarray(fit["scaled_residual"], dtype=np.float64)

    lo = float(np.quantile(scaled_res, 0.01)) if len(scaled_res) > 10 else -0.5
    hi = float(np.quantile(scaled_res, 0.99)) if len(scaled_res) > 10 else 0.8
    if hi - lo < 1e-6:
        lo, hi = -0.35, 0.55

    out: dict[str, np.ndarray] = {
        "fair_value": np.asarray(fit["fair_value"], dtype=np.float64),
        "log_reg_risk": np.asarray(fit["log_reg_risk"], dtype=np.float64),
    }
    levels = np.linspace(lo, hi, 9)
    for idx, lvl in enumerate(levels):
        out[f"band_{idx}"] = np.exp(log_fv + float(lvl) * amp)
    return out


def _compute_log_regression(inputs: OHLCVInputs, params: dict[str, int | float]) -> np.ndarray:
    return _bands_log_regression(inputs, params)["fair_value"]


def _symbolic_log_regression(params: dict[str, int | float]) -> sp.Expr:
    g_off = sp.Symbol("genesis_offset_days", positive=True)
    log_c = sp.log(sp.Max(CLOSE, sp.Float(1e-12)))
    return sp.exp(EMA(log_c, 350) + sp.Float(0.0) * sp.log(BAR_INDEX + g_off))


def _band_symbolic_log_regression(params: dict[str, int | float]) -> dict[str, sp.Expr]:
    fv = _symbolic_log_regression(params)
    decay = sp.Symbol("diminishing_decay", real=True)
    g_off = sp.Symbol("genesis_offset_days", positive=True)
    amp = ((BAR_INDEX + g_off) / g_off) ** (-decay)
    sigma = sp.Max(Stdev(sp.log(sp.Max(CLOSE, sp.Float(1e-12))), 350), sp.Float(0.15))
    return {
        "band_0": fv * sp.exp(-sp.Float(1.8) * sigma * amp),
        "band_2": fv * sp.exp(-sp.Float(0.9) * sigma * amp),
        "fair_value": fv,
        "band_6": fv * sp.exp(sp.Float(1.1) * sigma * amp),
        "band_8": fv * sp.exp(sp.Float(2.2) * sigma * amp),
    }


ITC_LOG_REGRESSION_SPEC = REGISTRY.register(
    IndicatorSpec(
        name="ITC_LogRegressionBands",
        title="ITC Non-Bubble Logarithmic Regression Rainbow & Cowen Corridor",
        category="itc_cycle",
        description=(
            "Iterative non-bubble logarithmic regression curve ln(P) = a·ln(t) + b with 9 diminishing-returns "
            "rainbow valuation bands spanning macro capitulation floor to bubble ceiling."
        ),
        default_params={
            "genesis_offset_days": 365.0,
            "diminishing_decay": 0.25,
            "fit_iterations": 3,
        },
        compute_fn=_compute_log_regression,
        band_compute_fn=_bands_log_regression,
        symbolic_fn=_symbolic_log_regression,
        band_symbolic_fn=_band_symbolic_log_regression,
        band_plots=(
            BandPlotSpec("band_0", "Floor Band 0", "#2563EB", 1, "solid", "p_lr_0"),
            BandPlotSpec("band_2", "Accumulation Band 2", "#10B981", 1, "dashed", "p_lr_2"),
            BandPlotSpec("fair_value", "Fair Value Curve", "#F59E0B", 2, "solid", "p_lr_fv"),
            BandPlotSpec("band_6", "Euphoria Band 6", "#F97316", 1, "dashed", "p_lr_6"),
            BandPlotSpec("band_8", "Bubble Ceiling Band 8", "#EF4444", 2, "solid", "p_lr_8"),
        ),
        band_fills=(
            BandFillSpec("band_0", "band_8", "rgba(59, 130, 246, 0.08)", "color.new(#3B82F6, 92)", "Cowen Corridor"),
        ),
        overlay=True,
        is_causal=False,
        log_scale=True,
        param_descriptions={
            "genesis_offset_days": "Calendar days from asset genesis to series start",
            "diminishing_decay": "Diminishing returns corridor taper exponent",
            "fit_iterations": "Robust non-bubble down-weighting iterations",
        },
    )
)


# ===========================================================================
# 3. ITC_ShortTermBubbleRisk (STBR)
# ===========================================================================


def _bands_stbr(inputs: OHLCVInputs, params: dict[str, int | float]) -> dict[str, np.ndarray]:
    close = np.maximum(inputs.close.astype(np.float64), 1e-12)
    w_sma = inputs.scale_weeks_to_bars(float(params["sma_weeks"]), min_bars=4)
    sma_20w = np.maximum(_sma_kernel(close, w_sma), 1e-12)
    ratio = close / sma_20w
    log_ext = np.log(ratio)
    stbr = normalize_to_risk_0_1(log_ext, causal=False)
    return {
        "stbr": stbr,
        "bmsb_ratio": ratio,
        "sma_20w": sma_20w,
    }


def _compute_stbr(inputs: OHLCVInputs, params: dict[str, int | float]) -> np.ndarray:
    return _bands_stbr(inputs, params)["stbr"]


def _symbolic_stbr(params: dict[str, int | float]) -> sp.Expr:
    w_bars = sp.Symbol("sma_weeks", integer=True, positive=True) * sp.Integer(7)
    log_ext = sp.log(sp.Max(CLOSE, sp.Float(1e-12)) / sp.Max(SMA(CLOSE, w_bars), sp.Float(1e-12)))
    return sp.Min(sp.Float(1.0), sp.Max(sp.Float(0.0), sp.Float(0.5) + sp.Float(0.5) * sp.tanh(sp.Float(2.0) * log_ext)))


ITC_STBR_SPEC = REGISTRY.register(
    IndicatorSpec(
        name="ITC_ShortTermBubbleRisk",
        title="ITC Short-Term Bubble Risk (STBR)",
        category="itc_cycle",
        description="Measures tactical overheating via log-extension of price relative to the 20-Week SMA normalized onto [0, 1].",
        default_params={"sma_weeks": 20},
        compute_fn=_compute_stbr,
        band_compute_fn=_bands_stbr,
        symbolic_fn=_symbolic_stbr,
        overlay=False,
        is_causal=False,
        risk_scale=True,
        param_descriptions={"sma_weeks": "Baseline weekly SMA window (default 20W)"},
    )
)


# ===========================================================================
# 4. ITC_BullMarketSupportBand (20W SMA + 21W EMA)
# ===========================================================================


def _bands_bmsb(inputs: OHLCVInputs, params: dict[str, int | float]) -> dict[str, np.ndarray]:
    close = np.maximum(inputs.close.astype(np.float64), 1e-12)
    w_sma = inputs.scale_weeks_to_bars(float(params["sma_weeks"]), min_bars=3)
    w_ema = inputs.scale_weeks_to_bars(float(params["ema_weeks"]), min_bars=3)
    sma_20w = _sma_kernel(close, w_sma)
    ema_21w = _ema_kernel(close, w_ema)
    mid = 0.5 * (sma_20w + ema_21w)
    ext_pct = ((close - mid) / np.maximum(mid, 1e-12)) * 100.0
    return {
        "sma_20w": sma_20w,
        "ema_21w": ema_21w,
        "bmsb_mid": mid,
        "bmsb_extension_pct": ext_pct,
    }


def _compute_bmsb(inputs: OHLCVInputs, params: dict[str, int | float]) -> np.ndarray:
    return _bands_bmsb(inputs, params)["bmsb_mid"]


def _symbolic_bmsb(params: dict[str, int | float]) -> sp.Expr:
    sma_w = sp.Symbol("sma_weeks", integer=True, positive=True) * sp.Integer(7)
    ema_w = sp.Symbol("ema_weeks", integer=True, positive=True) * sp.Integer(7)
    return sp.Float(0.5) * (SMA(CLOSE, sma_w) + EMA(CLOSE, ema_w))


def _band_symbolic_bmsb(params: dict[str, int | float]) -> dict[str, sp.Expr]:
    sma_w = sp.Symbol("sma_weeks", integer=True, positive=True) * sp.Integer(7)
    ema_w = sp.Symbol("ema_weeks", integer=True, positive=True) * sp.Integer(7)
    return {
        "sma_20w": SMA(CLOSE, sma_w),
        "ema_21w": EMA(CLOSE, ema_w),
    }


ITC_BMSB_SPEC = REGISTRY.register(
    IndicatorSpec(
        name="ITC_BullMarketSupportBand",
        title="ITC Bull Market Support Band (20W SMA / 21W EMA)",
        category="itc_cycle",
        description=(
            "Benjamin Cowen's signature macro trend ribbon combining the 20-Week SMA and 21-Week EMA "
            "with calendar-aware timeframe auto-alignment."
        ),
        default_params={"sma_weeks": 20, "ema_weeks": 21},
        compute_fn=_compute_bmsb,
        band_compute_fn=_bands_bmsb,
        symbolic_fn=_symbolic_bmsb,
        band_symbolic_fn=_band_symbolic_bmsb,
        band_plots=(
            BandPlotSpec("sma_20w", "20W SMA", "#EF4444", 2, "solid", "p_bmsb_sma"),
            BandPlotSpec("ema_21w", "21W EMA", "#10B981", 2, "solid", "p_bmsb_ema"),
        ),
        band_fills=(
            BandFillSpec("sma_20w", "ema_21w", "rgba(16, 185, 129, 0.22)", "color.new(#10B981, 78)", "BMSB Ribbon"),
        ),
        overlay=True,
        is_causal=True,
        log_scale=True,
        param_descriptions={
            "sma_weeks": "Simple Moving Average span in weeks (default 20)",
            "ema_weeks": "Exponential Moving Average span in weeks (default 21)",
        },
    )
)


# ===========================================================================
# 5. ITC_200WMA_Heatmap
# ===========================================================================


def _bands_200wma(inputs: OHLCVInputs, params: dict[str, int | float]) -> dict[str, np.ndarray]:
    close = np.maximum(inputs.close.astype(np.float64), 1e-12)
    w_200w = inputs.scale_weeks_to_bars(float(params["ma_weeks"]), min_bars=10)
    w_4w = inputs.scale_weeks_to_bars(float(params["roc_weeks"]), min_bars=2)
    sma_200w = np.maximum(_sma_kernel(close, w_200w), 1e-12)
    n = len(close)
    roc = np.zeros(n, dtype=np.float64)
    for t in range(n):
        idx = max(0, t - w_4w)
        roc[t] = ((sma_200w[t] - sma_200w[idx]) / max(sma_200w[idx], 1e-12)) * 100.0
    ext = close / sma_200w
    return {
        "sma_200w": sma_200w,
        "monthly_roc_pct": roc,
        "extension_multiple": ext,
    }


def _compute_200wma(inputs: OHLCVInputs, params: dict[str, int | float]) -> np.ndarray:
    return _bands_200wma(inputs, params)["sma_200w"]


def _symbolic_200wma(params: dict[str, int | float]) -> sp.Expr:
    w_bars = sp.Symbol("ma_weeks", integer=True, positive=True) * sp.Integer(7)
    return SMA(CLOSE, w_bars)


ITC_200WMA_SPEC = REGISTRY.register(
    IndicatorSpec(
        name="ITC_200WMA_Heatmap",
        title="ITC 200-Week Moving Average & Monthly Heatmap",
        category="itc_cycle",
        description="Long-term 200-Week Simple Moving Average macro floor paired with its 4-week rate-of-change heatmap.",
        default_params={"ma_weeks": 200, "roc_weeks": 4},
        compute_fn=_compute_200wma,
        band_compute_fn=_bands_200wma,
        symbolic_fn=_symbolic_200wma,
        overlay=True,
        is_causal=True,
        log_scale=True,
        param_descriptions={
            "ma_weeks": "Moving average lookback in weeks (default 200)",
            "roc_weeks": "Heatmap rate-of-change lookback in weeks (default 4)",
        },
    )
)


# ===========================================================================
# 6. ITC_MayerMultiple
# ===========================================================================


def _bands_mayer(inputs: OHLCVInputs, params: dict[str, int | float]) -> dict[str, np.ndarray]:
    close = np.maximum(inputs.close.astype(np.float64), 1e-12)
    w_200d = inputs.scale_days_to_bars(float(params["sma_days"]), min_bars=5)
    sma_200d = np.maximum(_sma_kernel(close, w_200d), 1e-12)
    mm = close / sma_200d
    n = len(close)
    return {
        "mayer_multiple": mm,
        "sma_200d": sma_200d,
        "oversold_08": np.full(n, 0.8, dtype=np.float64),
        "fair_10": np.full(n, 1.0, dtype=np.float64),
        "overheated_24": np.full(n, 2.4, dtype=np.float64),
    }


def _compute_mayer(inputs: OHLCVInputs, params: dict[str, int | float]) -> np.ndarray:
    return _bands_mayer(inputs, params)["mayer_multiple"]


def _symbolic_mayer(params: dict[str, int | float]) -> sp.Expr:
    d_sym = sp.Symbol("sma_days", integer=True, positive=True)
    return CLOSE / sp.Max(SMA(CLOSE, d_sym), sp.Float(1e-12))


ITC_MAYER_SPEC = REGISTRY.register(
    IndicatorSpec(
        name="ITC_MayerMultiple",
        title="ITC Mayer Multiple (Price / 200D SMA)",
        category="itc_cycle",
        description="Ratio of spot price to its 200-Day Simple Moving Average with canonical 0.8 (value) and 2.4 (bubble) thresholds.",
        default_params={"sma_days": 200},
        compute_fn=_compute_mayer,
        band_compute_fn=_bands_mayer,
        symbolic_fn=_symbolic_mayer,
        overlay=False,
        is_causal=True,
        param_descriptions={"sma_days": "Simple Moving Average window in calendar days (default 200)"},
    )
)


# ===========================================================================
# 7. ITC_PiCycleTop
# ===========================================================================


def _bands_pi_top(inputs: OHLCVInputs, params: dict[str, int | float]) -> dict[str, np.ndarray]:
    close = np.maximum(inputs.close.astype(np.float64), 1e-12)
    w_fast = inputs.scale_days_to_bars(float(params["fast_days"]), min_bars=4)
    w_slow = inputs.scale_days_to_bars(float(params["slow_days"]), min_bars=8)
    mult = float(params["slow_multiplier"])
    ma_fast = _sma_kernel(close, w_fast)
    ma_slow_x2 = _sma_kernel(close, w_slow) * mult
    ratio = ma_fast / np.maximum(ma_slow_x2, 1e-12)
    cross = (ma_fast >= ma_slow_x2).astype(np.float64)
    return {
        "sma_111d": ma_fast,
        "sma_350d_x2": ma_slow_x2,
        "pi_ratio": ratio,
        "top_signal": cross,
    }


def _compute_pi_top(inputs: OHLCVInputs, params: dict[str, int | float]) -> np.ndarray:
    return _bands_pi_top(inputs, params)["sma_111d"]


def _symbolic_pi_top(params: dict[str, int | float]) -> sp.Expr:
    f_sym = sp.Symbol("fast_days", integer=True, positive=True)
    return SMA(CLOSE, f_sym)


def _band_symbolic_pi_top(params: dict[str, int | float]) -> dict[str, sp.Expr]:
    f_sym = sp.Symbol("fast_days", integer=True, positive=True)
    s_sym = sp.Symbol("slow_days", integer=True, positive=True)
    m_sym = sp.Symbol("slow_multiplier", positive=True)
    return {
        "sma_111d": SMA(CLOSE, f_sym),
        "sma_350d_x2": m_sym * SMA(CLOSE, s_sym),
    }


ITC_PI_TOP_SPEC = REGISTRY.register(
    IndicatorSpec(
        name="ITC_PiCycleTop",
        title="ITC Pi Cycle Top Indicator (111D SMA vs 2x 350D SMA)",
        category="itc_cycle",
        description="Classic macro cycle peak indicator flagging when the 111-Day SMA crosses above 2.0 x 350-Day SMA.",
        default_params={"fast_days": 111, "slow_days": 350, "slow_multiplier": 2.0},
        compute_fn=_compute_pi_top,
        band_compute_fn=_bands_pi_top,
        symbolic_fn=_symbolic_pi_top,
        band_symbolic_fn=_band_symbolic_pi_top,
        band_plots=(
            BandPlotSpec("sma_111d", "111D SMA", "#F59E0B", 2, "solid", "p_pit_fast"),
            BandPlotSpec("sma_350d_x2", "2x 350D SMA", "#10B981", 2, "solid", "p_pit_slow"),
        ),
        band_fills=(
            BandFillSpec("sma_111d", "sma_350d_x2", "rgba(245, 158, 11, 0.14)", "color.new(#F59E0B, 85)", "Pi Top Gap"),
        ),
        overlay=True,
        is_causal=True,
        log_scale=True,
        param_descriptions={
            "fast_days": "Fast SMA calendar days (default 111)",
            "slow_days": "Slow SMA calendar days (default 350)",
            "slow_multiplier": "Multiplier on slow SMA (default 2.0)",
        },
    )
)


# ===========================================================================
# 8. ITC_PiCycleBottom
# ===========================================================================


def _bands_pi_bottom(inputs: OHLCVInputs, params: dict[str, int | float]) -> dict[str, np.ndarray]:
    close = np.maximum(inputs.close.astype(np.float64), 1e-12)
    w_fast = inputs.scale_days_to_bars(float(params["fast_days"]), min_bars=4)
    w_slow = inputs.scale_days_to_bars(float(params["slow_days"]), min_bars=8)
    mult = float(params["slow_multiplier"])
    ema_fast = _ema_kernel(close, w_fast)
    sma_slow_scaled = _sma_kernel(close, w_slow) * mult
    ratio = ema_fast / np.maximum(sma_slow_scaled, 1e-12)
    cross = (ema_fast <= sma_slow_scaled).astype(np.float64)
    return {
        "ema_150d": ema_fast,
        "sma_471d_x0745": sma_slow_scaled,
        "pi_bottom_ratio": ratio,
        "bottom_signal": cross,
    }


def _compute_pi_bottom(inputs: OHLCVInputs, params: dict[str, int | float]) -> np.ndarray:
    return _bands_pi_bottom(inputs, params)["ema_150d"]


def _symbolic_pi_bottom(params: dict[str, int | float]) -> sp.Expr:
    f_sym = sp.Symbol("fast_days", integer=True, positive=True)
    return EMA(CLOSE, f_sym)


def _band_symbolic_pi_bottom(params: dict[str, int | float]) -> dict[str, sp.Expr]:
    f_sym = sp.Symbol("fast_days", integer=True, positive=True)
    s_sym = sp.Symbol("slow_days", integer=True, positive=True)
    m_sym = sp.Symbol("slow_multiplier", positive=True)
    return {
        "ema_150d": EMA(CLOSE, f_sym),
        "sma_471d_x0745": m_sym * SMA(CLOSE, s_sym),
    }


ITC_PI_BOTTOM_SPEC = REGISTRY.register(
    IndicatorSpec(
        name="ITC_PiCycleBottom",
        title="ITC Pi Cycle Bottom Indicator (150D EMA vs 0.745x 471D SMA)",
        category="itc_cycle",
        description="Macro bear-market capitulation detector flagging when the 150-Day EMA crosses below 0.745 x 471-Day SMA.",
        default_params={"fast_days": 150, "slow_days": 471, "slow_multiplier": 0.745},
        compute_fn=_compute_pi_bottom,
        band_compute_fn=_bands_pi_bottom,
        symbolic_fn=_symbolic_pi_bottom,
        band_symbolic_fn=_band_symbolic_pi_bottom,
        band_plots=(
            BandPlotSpec("ema_150d", "150D EMA", "#38BDF8", 2, "solid", "p_pib_fast"),
            BandPlotSpec("sma_471d_x0745", "0.745x 471D SMA", "#A855F7", 2, "solid", "p_pib_slow"),
        ),
        band_fills=(
            BandFillSpec("ema_150d", "sma_471d_x0745", "rgba(168, 85, 247, 0.14)", "color.new(#A855F7, 85)", "Pi Bottom Gap"),
        ),
        overlay=True,
        is_causal=True,
        log_scale=True,
        param_descriptions={
            "fast_days": "Fast EMA calendar days (default 150)",
            "slow_days": "Slow SMA calendar days (default 471)",
            "slow_multiplier": "Multiplier on slow SMA (default 0.745)",
        },
    )
)


# ===========================================================================
# 9. ITC_RunningROI
# ===========================================================================


def _running_roi(close: np.ndarray, lag_bars: int) -> np.ndarray:
    n = len(close)
    out = np.ones(n, dtype=np.float64)
    w = max(1, int(lag_bars))
    for t in range(n):
        idx = max(0, t - w)
        out[t] = close[t] / max(close[idx], 1e-12)
    return out


def _bands_running_roi(inputs: OHLCVInputs, params: dict[str, int | float]) -> dict[str, np.ndarray]:
    close = np.maximum(inputs.close.astype(np.float64), 1e-12)
    return {
        "roi_30d": _running_roi(close, inputs.scale_days_to_bars(30.0, min_bars=2)),
        "roi_90d": _running_roi(close, inputs.scale_days_to_bars(90.0, min_bars=3)),
        "roi_1y": _running_roi(close, inputs.scale_days_to_bars(float(params["primary_days"]), min_bars=5)),
        "roi_2y": _running_roi(close, inputs.scale_days_to_bars(730.0, min_bars=8)),
        "roi_4y": _running_roi(close, inputs.scale_days_to_bars(1460.0, min_bars=12)),
    }


def _compute_running_roi(inputs: OHLCVInputs, params: dict[str, int | float]) -> np.ndarray:
    return _bands_running_roi(inputs, params)["roi_1y"]


def _symbolic_running_roi(params: dict[str, int | float]) -> sp.Expr:
    d_sym = sp.Symbol("primary_days", integer=True, positive=True)
    return CLOSE / sp.Max(Lag(CLOSE, d_sym), sp.Float(1e-12))


ITC_RUNNING_ROI_SPEC = REGISTRY.register(
    IndicatorSpec(
        name="ITC_RunningROI",
        title="ITC Multi-Horizon Running ROI (30D / 90D / 1Y / 2Y / 4Y)",
        category="itc_cycle",
        description="Rolling price return multiple across 30D, 90D, 1Y, 2Y, and 4Y holding horizons to measure diminishing cycle returns.",
        default_params={"primary_days": 365},
        compute_fn=_compute_running_roi,
        band_compute_fn=_bands_running_roi,
        symbolic_fn=_symbolic_running_roi,
        overlay=False,
        is_causal=True,
        param_descriptions={"primary_days": "Primary rolling ROI window in days (default 365)"},
    )
)


# ===========================================================================
# 10. ITC_CycleROI (ROI from Market Cycle Bottom & Drawdown from ATH)
# ===========================================================================


def _bands_cycle_roi(inputs: OHLCVInputs, params: dict[str, int | float]) -> dict[str, np.ndarray]:
    close = np.maximum(inputs.close.astype(np.float64), 1e-12)
    n = len(close)
    w_cycle = inputs.scale_days_to_bars(float(params["cycle_lookback_days"]), min_bars=10)
    cyc_low = np.maximum(_rolling_lowest_kernel(close, w_cycle), 1e-12)
    roi_from_low = close / cyc_low

    ath = np.maximum.accumulate(close)
    drawdown_pct = ((close - ath) / np.maximum(ath, 1e-12)) * 100.0

    # Causal days since rolling cycle low
    step_days = inputs.bar_seconds / 86400.0
    days_since_low = np.zeros(n, dtype=np.float64)
    for t in range(n):
        start = max(0, t - w_cycle + 1)
        sub = close[start : t + 1]
        rel_min_idx = int(np.argmin(sub))
        days_since_low[t] = float(len(sub) - 1 - rel_min_idx) * step_days

    return {
        "roi_from_cycle_low": roi_from_low,
        "drawdown_from_ath_pct": drawdown_pct,
        "days_since_cycle_low": days_since_low,
    }


def _compute_cycle_roi(inputs: OHLCVInputs, params: dict[str, int | float]) -> np.ndarray:
    return _bands_cycle_roi(inputs, params)["roi_from_cycle_low"]


def _symbolic_cycle_roi(params: dict[str, int | float]) -> sp.Expr:
    c_sym = sp.Symbol("cycle_lookback_days", integer=True, positive=True)
    return CLOSE / sp.Max(Lowest(CLOSE, c_sym), sp.Float(1e-12))


ITC_CYCLE_ROI_SPEC = REGISTRY.register(
    IndicatorSpec(
        name="ITC_CycleROI",
        title="ITC Market Cycle ROI from Bottom & Peak Drawdown",
        category="itc_cycle",
        description="Tracks causal ROI expansion from rolling market-cycle lows alongside peak-to-trough ATH drawdown.",
        default_params={"cycle_lookback_days": 1460},
        compute_fn=_compute_cycle_roi,
        band_compute_fn=_bands_cycle_roi,
        symbolic_fn=_symbolic_cycle_roi,
        overlay=False,
        is_causal=True,
        param_descriptions={"cycle_lookback_days": "Market cycle lookback window in days (~4Y = 1460)"},
    )
)


# ===========================================================================
# 11. ITC_MAExtensions (8W / 20W / 50W / 100W / 200W)
# ===========================================================================


def _bands_ma_extensions(inputs: OHLCVInputs, params: dict[str, int | float]) -> dict[str, np.ndarray]:
    close = np.maximum(inputs.close.astype(np.float64), 1e-12)
    ext_map: dict[str, np.ndarray] = {}
    for w_wk in (8, 20, 50, 100, 200):
        bars = inputs.scale_weeks_to_bars(float(w_wk), min_bars=3)
        ma = np.maximum(_sma_kernel(close, bars), 1e-12)
        ext_map[f"ext_{w_wk}w"] = np.log(close / ma) * 100.0
    ext_map["composite_ext"] = (
        0.15 * ext_map["ext_8w"]
        + 0.20 * ext_map["ext_20w"]
        + 0.25 * ext_map["ext_50w"]
        + 0.20 * ext_map["ext_100w"]
        + 0.20 * ext_map["ext_200w"]
    )
    return ext_map


def _compute_ma_extensions(inputs: OHLCVInputs, params: dict[str, int | float]) -> np.ndarray:
    return _bands_ma_extensions(inputs, params)["composite_ext"]


def _symbolic_ma_extensions(params: dict[str, int | float]) -> sp.Expr:
    return sp.Float(100.0) * (
        sp.Float(0.20) * sp.log(CLOSE / sp.Max(SMA(CLOSE, 140), sp.Float(1e-12)))
        + sp.Float(0.30) * sp.log(CLOSE / sp.Max(SMA(CLOSE, 350), sp.Float(1e-12)))
        + sp.Float(0.50) * sp.log(CLOSE / sp.Max(SMA(CLOSE, 1400), sp.Float(1e-12)))
    )


ITC_MA_EXTENSIONS_SPEC = REGISTRY.register(
    IndicatorSpec(
        name="ITC_MAExtensions",
        title="ITC Multi-Horizon Moving Average Extensions (8W-200W)",
        category="itc_cycle",
        description="Log-percentage extensions of price from the 8W, 20W, 50W, 100W, and 200W Simple Moving Averages.",
        default_params={"anchor_weeks": 50},
        compute_fn=_compute_ma_extensions,
        band_compute_fn=_bands_ma_extensions,
        symbolic_fn=_symbolic_ma_extensions,
        overlay=False,
        is_causal=True,
        param_descriptions={"anchor_weeks": "Reference moving average horizon in weeks"},
    )
)


# ===========================================================================
# 12. ITC_GoldenDeathCross (50D / 200D Macro Cross)
# ===========================================================================


def _bands_golden_death(inputs: OHLCVInputs, params: dict[str, int | float]) -> dict[str, np.ndarray]:
    close = np.maximum(inputs.close.astype(np.float64), 1e-12)
    w_fast = inputs.scale_days_to_bars(float(params["fast_days"]), min_bars=3)
    w_slow = inputs.scale_days_to_bars(float(params["slow_days"]), min_bars=6)
    ma_fast = _sma_kernel(close, w_fast)
    ma_slow = np.maximum(_sma_kernel(close, w_slow), 1e-12)
    spread_pct = ((ma_fast - ma_slow) / ma_slow) * 100.0
    regime = np.where(ma_fast >= ma_slow, 1.0, -1.0)
    return {
        "sma_50d": ma_fast,
        "sma_200d": ma_slow,
        "spread_pct": spread_pct,
        "regime_flag": regime,
    }


def _compute_golden_death(inputs: OHLCVInputs, params: dict[str, int | float]) -> np.ndarray:
    return _bands_golden_death(inputs, params)["spread_pct"]


def _symbolic_golden_death(params: dict[str, int | float]) -> sp.Expr:
    f_sym = sp.Symbol("fast_days", integer=True, positive=True)
    s_sym = sp.Symbol("slow_days", integer=True, positive=True)
    return sp.Float(100.0) * (SMA(CLOSE, f_sym) - SMA(CLOSE, s_sym)) / sp.Max(SMA(CLOSE, s_sym), sp.Float(1e-12))


ITC_GOLDEN_DEATH_SPEC = REGISTRY.register(
    IndicatorSpec(
        name="ITC_GoldenDeathCross",
        title="ITC Golden Cross / Death Cross Spread (50D vs 200D SMA)",
        category="itc_cycle",
        description="Percentage separation between the 50-Day and 200-Day Simple Moving Averages tracking Golden/Death Cross regimes.",
        default_params={"fast_days": 50, "slow_days": 200},
        compute_fn=_compute_golden_death,
        band_compute_fn=_bands_golden_death,
        symbolic_fn=_symbolic_golden_death,
        overlay=False,
        is_causal=True,
        param_descriptions={
            "fast_days": "Fast SMA days (default 50)",
            "slow_days": "Slow SMA days (default 200)",
        },
    )
)


# ===========================================================================
# 13. ITC_RiskAdjustedSharpe (Diminishing Volatility, Sharpe & Sortino)
# ===========================================================================


def _bands_risk_sharpe(inputs: OHLCVInputs, params: dict[str, int | float]) -> dict[str, np.ndarray]:
    close = np.maximum(inputs.close.astype(np.float64), 1e-12)
    n = len(close)
    w_bars = inputs.scale_days_to_bars(float(params["window_days"]), min_bars=10)
    rf_annual = float(params["risk_free_rate"])
    bars_per_year = max(365.0 * inputs.bars_per_day, 1.0)

    log_ret = np.zeros(n, dtype=np.float64)
    if n > 1:
        log_ret[1:] = np.diff(np.log(close))

    rf_bar = rf_annual / bars_per_year
    excess = log_ret - rf_bar
    mean_ex = _sma_kernel(excess, w_bars)
    std_ret = _rolling_std_kernel(log_ret, w_bars)
    ann_vol = std_ret * np.sqrt(bars_per_year)

    sharpe = np.where(std_ret > 1e-12, (mean_ex / np.maximum(std_ret, 1e-12)) * np.sqrt(bars_per_year), 0.0)
    downside = np.minimum(excess, 0.0)
    down_std = np.sqrt(_sma_kernel(downside * downside, w_bars))
    sortino = np.where(down_std > 1e-12, (mean_ex / np.maximum(down_std, 1e-12)) * np.sqrt(bars_per_year), 0.0)
    sharpe = np.clip(sharpe, -10.0, 10.0)
    sortino = np.clip(sortino, -15.0, 15.0)
    return {
        "rolling_sharpe": sharpe,
        "rolling_sortino": sortino,
        "ann_volatility": ann_vol * 100.0,
    }


def _compute_risk_sharpe(inputs: OHLCVInputs, params: dict[str, int | float]) -> np.ndarray:
    return _bands_risk_sharpe(inputs, params)["rolling_sharpe"]


def _symbolic_risk_sharpe(params: dict[str, int | float]) -> sp.Expr:
    w_sym = sp.Symbol("window_days", integer=True, positive=True)
    ret = sp.log(sp.Max(CLOSE, sp.Float(1e-12)) / sp.Max(Lag(CLOSE, 1), sp.Float(1e-12)))
    return (SMA(ret, w_sym) / sp.Max(Stdev(ret, w_sym), sp.Float(1e-8))) * sp.Float(19.10497)


ITC_SHARPE_SPEC = REGISTRY.register(
    IndicatorSpec(
        name="ITC_RiskAdjustedSharpe",
        title="ITC Rolling Risk-Adjusted Sharpe, Sortino & Volatility",
        category="itc_cycle",
        description="Annualized rolling Sharpe Ratio, Sortino Ratio, and diminishing volatility envelope.",
        default_params={"window_days": 365, "risk_free_rate": 0.04},
        compute_fn=_compute_risk_sharpe,
        band_compute_fn=_bands_risk_sharpe,
        symbolic_fn=_symbolic_risk_sharpe,
        overlay=False,
        is_causal=True,
        param_descriptions={
            "window_days": "Rolling estimation window in calendar days (default 365)",
            "risk_free_rate": "Annual risk-free yield hurdle (default 0.04)",
        },
    )
)


__all__ = [
    "ITC_200WMA_SPEC",
    "ITC_BMSB_SPEC",
    "ITC_CYCLE_ROI_SPEC",
    "ITC_GOLDEN_DEATH_SPEC",
    "ITC_LOG_REGRESSION_SPEC",
    "ITC_MA_EXTENSIONS_SPEC",
    "ITC_MAYER_SPEC",
    "ITC_PI_BOTTOM_SPEC",
    "ITC_PI_TOP_SPEC",
    "ITC_PRICE_RISK_SPEC",
    "ITC_RUNNING_ROI_SPEC",
    "ITC_SHARPE_SPEC",
    "ITC_STBR_SPEC",
    "_rolling_highest_kernel",
    "_rolling_lowest_kernel",
    "_rolling_std_kernel",
    "_sma_kernel",
    "compute_price_risk_components",
    "fit_non_bubble_log_regression",
    "normalize_to_risk_0_1",
    "project_risk_price_levels",
]
