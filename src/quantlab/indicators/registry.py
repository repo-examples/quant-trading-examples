"""Dual Neuro-Symbolic Indicator Registry & Custom SymPy Time-Series AST Primitives."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
import sympy as sp

if TYPE_CHECKING:
    pass

# Canonical Symbolic Time-Series Variables
OPEN = sp.Symbol("open", real=True)
HIGH = sp.Symbol("high", real=True)
LOW = sp.Symbol("low", real=True)
CLOSE = sp.Symbol("close", real=True)
VOLUME = sp.Symbol("volume", real=True)
HL2 = sp.Symbol("hl2", real=True)
HLC3 = sp.Symbol("hlc3", real=True)
OHLC4 = sp.Symbol("ohlc4", real=True)
BAR_INDEX = sp.Symbol("bar_index", integer=True, nonnegative=True)


# Custom Symbolic Time-Series AST Function Nodes
class Lag(sp.Function):
    """Causal lag operator: Lag(x, k) represents x_{t-k} (Pine v6: nz(x[k], x))."""

    nargs = (2,)


class Change(sp.Function):
    """Causal finite difference: Change(x, k) = x_t - x_{t-k} (Pine v6: ta.change(x, k))."""

    nargs = (1, 2)


class SMA(sp.Function):
    """Causal Simple Moving Average over window n (Pine v6: ta.sma(x, n))."""

    nargs = (2,)


class EMA(sp.Function):
    """Causal Exponential Moving Average over window n (Pine v6: ta.ema(x, n))."""

    nargs = (2,)


class RMA(sp.Function):
    """Causal Wilder's Moving Average over window n (Pine v6: ta.rma(x, n))."""

    nargs = (2,)


class WMA(sp.Function):
    """Causal Weighted Moving Average over window n (Pine v6: ta.wma(x, n))."""

    nargs = (2,)


class Stdev(sp.Function):
    """Causal Rolling Standard Deviation over window n (Pine v6: ta.stdev(x, n))."""

    nargs = (2,)


class Highest(sp.Function):
    """Causal Rolling Maximum over window n (Pine v6: ta.highest(x, n))."""

    nargs = (2,)


class Lowest(sp.Function):
    """Causal Rolling Minimum over window n (Pine v6: ta.lowest(x, n))."""

    nargs = (2,)


class TrueRange(sp.Function):
    """Causal True Range (Pine v6: ta.tr(true))."""

    nargs = (0, 3)


class Nz(sp.Function):
    """Null/NaN coalescing operator (Pine v6: nz(x, fallback))."""

    nargs = (1, 2)


class RollingEntropy(sp.Function):
    """Causal Rolling Shannon Entropy over window n and bins b."""

    nargs = (3,)


class ExternalSeries(sp.Function):
    """External TradingView ticker feed: ExternalSeries(Symbol('FRED:M2SL'), Symbol('D')).

    Compiles in Pine Script v6 to:
      request.security("FRED:M2SL", "D", close, gaps=barmerge.gaps_off, lookahead=barmerge.lookahead_off)
    """

    nargs = (1, 2)


class InputSource(sp.Function):
    """Configurable external input source: InputSource(Symbol('social_feed')).

    Compiles in Pine Script v6 to an `input.source(close, title=...)` declaration.
    """

    nargs = (1,)


@dataclass(frozen=True)
class SymbolicRecurrence:
    """Represents a causal recursive state variable `var float <state_name> = <init_expr>`."""

    state_name: str
    init_expr: sp.Expr | float | int
    update_expr: sp.Expr
    is_Temporary: bool = False
    description: str = ""


@dataclass(frozen=True)
class BandPlotSpec:
    """Metadata descriptor for a secondary band/line plot in charts & Pine Script v6."""

    key: str
    label: str
    color: str = "#00F5D4"
    linewidth: int = 2
    style: Literal["solid", "dashed", "dotted"] = "solid"
    plot_id: str | None = None


@dataclass(frozen=True)
class BandFillSpec:
    """Metadata descriptor for a shaded fill region between two named bands."""

    band_a: str
    band_b: str
    color: str = "rgba(0, 245, 212, 0.18)"
    pine_color: str = "color.new(#00F5D4, 82)"
    title: str = "Band Fill"


_TIMEFRAME_SECONDS: dict[str, float] = {
    "1m": 60.0,
    "5m": 300.0,
    "15m": 900.0,
    "1h": 3600.0,
    "4h": 14400.0,
    "1D": 86400.0,
    "1W": 7.0 * 86400.0,
    "1M": 30.4375 * 86400.0,
    "3M": 91.3125 * 86400.0,
}


def infer_bar_seconds_from_timestamps(
    timestamps: np.ndarray | None,
    timeframe: str = "1D",
) -> float:
    """Infer representative bar duration in seconds from UTC timestamps or timeframe label."""
    if timestamps is not None and len(timestamps) >= 2:
        diffs = np.diff(timestamps.astype(np.float64))
        pos = diffs[diffs > 0.0]
        if len(pos) > 0:
            med = float(np.median(pos))
            if med > 0.0:
                return med
    return _TIMEFRAME_SECONDS.get(timeframe, 86400.0)


def infer_timeframe_label(timestamps: np.ndarray | None) -> str:
    """Infer canonical QuantLab timeframe string from a monotonic UTC Unix timestamp array."""
    if timestamps is None or len(timestamps) < 2:
        return "1D"
    sec = infer_bar_seconds_from_timestamps(timestamps, "1D")
    if sec <= 120.0:
        return "1m"
    if sec <= 600.0:
        return "5m"
    if sec <= 1800.0:
        return "15m"
    if sec <= 5400.0:
        return "1h"
    if sec <= 28800.0:
        return "4h"
    if sec <= 259200.0:
        return "1D"
    if sec <= 1209600.0:
        return "1W"
    if sec <= 4500000.0:
        return "1M"
    return "3M"


@dataclass(frozen=True)
class OHLCVInputs:
    """Point-in-Time aligned 1D float64 OHLCV arrays with optional calendar & external context."""

    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    timestamps: np.ndarray | None = None
    timeframe: str = "1D"
    symbol: str = "BTC-USD"
    aux_series: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = len(self.close)
        for name, arr in (
            ("open", self.open),
            ("high", self.high),
            ("low", self.low),
            ("close", self.close),
            ("volume", self.volume),
        ):
            if arr.ndim != 1 or len(arr) != n:
                raise ValueError(f"OHLCVInputs.{name} must be 1D array of length {n}, got {arr.shape}")
        if self.timestamps is not None and (self.timestamps.ndim != 1 or len(self.timestamps) != n):
            raise ValueError(
                f"OHLCVInputs.timestamps must be 1D array of length {n}, got {self.timestamps.shape}"
            )
        for k, arr in self.aux_series.items():
            if arr.ndim != 1 or len(arr) != n:
                raise ValueError(
                    f"OHLCVInputs.aux_series['{k}'] must be 1D array of length {n}, got {arr.shape}"
                )

    @property
    def length(self) -> int:
        return int(len(self.close))

    @property
    def bar_seconds(self) -> float:
        return infer_bar_seconds_from_timestamps(self.timestamps, self.timeframe)

    @property
    def bars_per_day(self) -> float:
        return max(86400.0 / max(self.bar_seconds, 60.0), 1.0 / 92.0)

    @property
    def bars_per_week(self) -> float:
        return max((7.0 * 86400.0) / max(self.bar_seconds, 60.0), 1.0 / 13.5)

    def scale_days_to_bars(self, days: float, min_bars: int = 2) -> int:
        """Convert a calendar horizon in days to an integer bar count for this dataset's timeframe."""
        scaled = int(round(float(days) * self.bars_per_day))
        return max(min_bars, scaled)

    def scale_weeks_to_bars(self, weeks: float, min_bars: int = 2) -> int:
        """Convert a calendar horizon in weeks to an integer bar count for this dataset's timeframe."""
        scaled = int(round(float(weeks) * self.bars_per_week))
        return max(min_bars, scaled)

    def calendar_days_array(self, genesis_offset_days: float = 365.0) -> np.ndarray:
        """Return strictly positive elapsed calendar days since genesis offset for log-regression."""
        n = self.length
        if n == 0:
            return np.empty(0, dtype=np.float64)
        if self.timestamps is not None and len(self.timestamps) == n:
            elapsed = (self.timestamps.astype(np.float64) - float(self.timestamps[0])) / 86400.0
            return np.maximum(elapsed + float(genesis_offset_days), 1.0)
        step_days = self.bar_seconds / 86400.0
        return np.arange(n, dtype=np.float64) * step_days + float(genesis_offset_days)

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        timeframe: str | None = None,
        symbol: str = "BTC-USD",
        aux_series: dict[str, np.ndarray] | None = None,
    ) -> OHLCVInputs:
        required = ("open", "high", "low", "close", "volume")
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"DataFrame missing required OHLCV columns: {missing}")

        ts_arr: np.ndarray | None = None
        if isinstance(df.index, pd.DatetimeIndex) and len(df) > 0:
            idx_utc = df.index.tz_localize("UTC") if df.index.tz is None else df.index.tz_convert("UTC")
            epoch = pd.Timestamp("1970-01-01", tz="UTC")
            ts_arr = ((idx_utc - epoch) // pd.Timedelta(seconds=1)).to_numpy(dtype=np.int64)

        resolved_tf = timeframe if timeframe is not None else infer_timeframe_label(ts_arr)
        merged_aux: dict[str, np.ndarray] = {}
        # Auto-extract any auxiliary numeric columns embedded in df
        reserved = {"open", "high", "low", "close", "volume", "driver_signal", "regime"}
        for col in df.columns:
            if col not in reserved and pd.api.types.is_numeric_dtype(df[col]):
                merged_aux[str(col)] = np.ascontiguousarray(df[col].to_numpy(dtype=np.float64))
        if aux_series:
            for k, v in aux_series.items():
                merged_aux[k] = np.ascontiguousarray(np.asarray(v, dtype=np.float64))

        return cls(
            open=np.ascontiguousarray(df["open"].to_numpy(dtype=np.float64)),
            high=np.ascontiguousarray(df["high"].to_numpy(dtype=np.float64)),
            low=np.ascontiguousarray(df["low"].to_numpy(dtype=np.float64)),
            close=np.ascontiguousarray(df["close"].to_numpy(dtype=np.float64)),
            volume=np.ascontiguousarray(df["volume"].to_numpy(dtype=np.float64)),
            timestamps=ts_arr,
            timeframe=resolved_tf,
            symbol=symbol,
            aux_series=merged_aux,
        )

    def with_aux(self, extra_aux: dict[str, np.ndarray]) -> OHLCVInputs:
        """Return a new OHLCVInputs instance with additional aligned auxiliary series merged in."""
        merged = dict(self.aux_series)
        for k, v in extra_aux.items():
            merged[k] = np.ascontiguousarray(np.asarray(v, dtype=np.float64))
        return OHLCVInputs(
            open=self.open,
            high=self.high,
            low=self.low,
            close=self.close,
            volume=self.volume,
            timestamps=self.timestamps,
            timeframe=self.timeframe,
            symbol=self.symbol,
            aux_series=merged,
        )

    def slice_to(self, end_bar: int) -> OHLCVInputs:
        """Return causal prefix [0:end_bar] for zero-lookahead verification."""
        ts_slice = (
            np.ascontiguousarray(self.timestamps[:end_bar].copy())
            if self.timestamps is not None
            else None
        )
        aux_slice = {k: np.ascontiguousarray(v[:end_bar].copy()) for k, v in self.aux_series.items()}
        return OHLCVInputs(
            open=np.ascontiguousarray(self.open[:end_bar].copy()),
            high=np.ascontiguousarray(self.high[:end_bar].copy()),
            low=np.ascontiguousarray(self.low[:end_bar].copy()),
            close=np.ascontiguousarray(self.close[:end_bar].copy()),
            volume=np.ascontiguousarray(self.volume[:end_bar].copy()),
            timestamps=ts_slice,
            timeframe=self.timeframe,
            symbol=self.symbol,
            aux_series=aux_slice,
        )


ITC_CATEGORIES: tuple[str, ...] = (
    "itc_cycle",
    "itc_cross_asset",
    "itc_onchain",
    "itc_macro",
    "itc_social",
)

IndicatorCategory = Literal[
    "baseline",
    "physics",
    "custom",
    "itc_cycle",
    "itc_cross_asset",
    "itc_onchain",
    "itc_macro",
    "itc_social",
]

CategoryFilter = Literal[
    "all",
    "baseline",
    "physics",
    "custom",
    "itc",
    "itc_cycle",
    "itc_cross_asset",
    "itc_onchain",
    "itc_macro",
    "itc_social",
]


@dataclass(frozen=True)
class IndicatorSpec:
    """Dual Neuro-Symbolic specification for a technical, physics, or ITC cycle/macro indicator."""

    name: str
    title: str
    category: IndicatorCategory
    description: str
    default_params: dict[str, int | float]
    compute_fn: Callable[[OHLCVInputs, dict[str, int | float]], np.ndarray]
    symbolic_fn: Callable[[dict[str, int | float]], sp.Expr]
    recurrences_fn: Callable[[dict[str, int | float]], tuple[SymbolicRecurrence, ...]] | None = None
    overlay: bool = False
    param_descriptions: dict[str, str] = field(default_factory=dict)
    is_causal: bool = True
    band_compute_fn: Callable[[OHLCVInputs, dict[str, int | float]], dict[str, np.ndarray]] | None = None
    band_symbolic_fn: Callable[[dict[str, int | float]], dict[str, sp.Expr]] | None = None
    band_plots: tuple[BandPlotSpec, ...] = ()
    band_fills: tuple[BandFillSpec, ...] = ()
    risk_scale: bool = False
    log_scale: bool = False
    external_feeds: tuple[str, ...] = ()

    @property
    def is_itc(self) -> bool:
        return self.category in ITC_CATEGORIES

    def resolve_params(self, overrides: dict[str, int | float] | None = None) -> dict[str, int | float]:
        merged: dict[str, int | float] = dict(self.default_params)
        if overrides:
            for k, v in overrides.items():
                if k in merged:
                    default_val = merged[k]
                    merged[k] = (
                        int(v)
                        if isinstance(default_val, int) and not isinstance(default_val, bool)
                        else float(v)
                    )
                else:
                    merged[k] = v
        return merged

    def _coerce_inputs(self, data: OHLCVInputs | pd.DataFrame) -> OHLCVInputs:
        return OHLCVInputs.from_dataframe(data) if isinstance(data, pd.DataFrame) else data

    def evaluate(
        self,
        data: OHLCVInputs | pd.DataFrame,
        **override_params: int | float,
    ) -> np.ndarray:
        """Evaluate the primary 1D numerical indicator kernel on OHLCV (+ optional context) data."""
        inputs = self._coerce_inputs(data)
        params = self.resolve_params(override_params)
        result = self.compute_fn(inputs, params)
        return np.asarray(result, dtype=np.float64)

    def evaluate_bands(
        self,
        data: OHLCVInputs | pd.DataFrame,
        **override_params: int | float,
    ) -> dict[str, np.ndarray]:
        """Evaluate all named bands/lines for multi-band indicators, or primary signal if single-line."""
        inputs = self._coerce_inputs(data)
        params = self.resolve_params(override_params)
        if self.band_compute_fn is None:
            return {self.name: np.asarray(self.compute_fn(inputs, params), dtype=np.float64)}
        raw_bands = self.band_compute_fn(inputs, params)
        return {k: np.asarray(v, dtype=np.float64) for k, v in raw_bands.items()}

    def symbolic_ast(self, **override_params: int | float) -> sp.Expr:
        """Return the canonical SymPy symbolic AST for the primary indicator series."""
        params = self.resolve_params(override_params)
        return self.symbolic_fn(params)

    def band_symbolic_asts(self, **override_params: int | float) -> dict[str, sp.Expr]:
        """Return SymPy ASTs for auxiliary bands/lines if this is a multi-band indicator."""
        if self.band_symbolic_fn is None:
            return {}
        params = self.resolve_params(override_params)
        return self.band_symbolic_fn(params)

    def state_recurrences(self, **override_params: int | float) -> tuple[SymbolicRecurrence, ...]:
        """Return symbolic state recurrence steps if the indicator uses stateful IIR/Kalman memory."""
        if self.recurrences_fn is None:
            return ()
        params = self.resolve_params(override_params)
        return self.recurrences_fn(params)


class IndicatorRegistry:
    """Central registry for dual neuro-symbolic indicators."""

    def __init__(self) -> None:
        self._specs: dict[str, IndicatorSpec] = {}
        self._lookup_lower: dict[str, str] = {}

    def register(self, spec: IndicatorSpec) -> IndicatorSpec:
        self._specs[spec.name] = spec
        self._lookup_lower[spec.name.lower()] = spec.name
        return spec

    def get(self, name: str) -> IndicatorSpec:
        key = name.strip()
        if key in self._specs:
            return self._specs[key]
        canonical = self._lookup_lower.get(key.lower())
        if canonical is not None:
            return self._specs[canonical]
        available = ", ".join(sorted(self._specs.keys()))
        raise KeyError(f"Unknown indicator '{name}'. Available indicators: [{available}]")

    def list_all(self, category: CategoryFilter = "all") -> list[IndicatorSpec]:
        specs = list(self._specs.values())
        if category == "all":
            return specs
        if category == "itc":
            return [s for s in specs if s.category in ITC_CATEGORIES]
        return [s for s in specs if s.category == category]

    def list_core(self) -> list[IndicatorSpec]:
        """Return the core QuantLab benchmark indicators (`baseline` + `physics`)."""
        return [s for s in self._specs.values() if s.category in ("baseline", "physics")]

    def names(self, category: CategoryFilter = "all") -> list[str]:
        return [s.name for s in self.list_all(category=category)]


REGISTRY = IndicatorRegistry()
_BOOTSTRAPPED = False


def get_registry() -> IndicatorRegistry:
    """Return the global IndicatorRegistry with all baseline, physics, and ITC indicators loaded."""
    global _BOOTSTRAPPED
    if not _BOOTSTRAPPED:
        from quantlab.indicators import baselines, custom_examples  # noqa: F401

        for mod_name in (
            "quantlab.indicators.itc_cycle",
            "quantlab.indicators.itc_cross_asset",
            "quantlab.indicators.itc_onchain",
            "quantlab.indicators.itc_macro",
            "quantlab.indicators.itc_social",
        ):
            try:
                __import__(mod_name)
            except ModuleNotFoundError:
                pass

        _BOOTSTRAPPED = True
    return REGISTRY


SYMBOLIC_NAMESPACE: dict[str, object] = {
    "open": OPEN,
    "high": HIGH,
    "low": LOW,
    "close": CLOSE,
    "volume": VOLUME,
    "hl2": HL2,
    "hlc3": HLC3,
    "ohlc4": OHLC4,
    "bar_index": BAR_INDEX,
    "Lag": Lag,
    "Change": Change,
    "SMA": SMA,
    "EMA": EMA,
    "RMA": RMA,
    "WMA": WMA,
    "Stdev": Stdev,
    "Highest": Highest,
    "Lowest": Lowest,
    "TrueRange": TrueRange,
    "Nz": Nz,
    "RollingEntropy": RollingEntropy,
    "ExternalSeries": ExternalSeries,
    "InputSource": InputSource,
    "Abs": sp.Abs,
    "Max": sp.Max,
    "Min": sp.Min,
    "log": sp.log,
    "sqrt": sp.sqrt,
    "exp": sp.exp,
    "sin": sp.sin,
    "cos": sp.cos,
    "tanh": sp.tanh,
    "Piecewise": sp.Piecewise,
}


def parse_symbolic_expression(
    expr_str: str,
    params: dict[str, int | float] | None = None,
) -> sp.Expr:
    """Safely parse a string formula into a QuantLab SymPy AST expression."""
    local_dict = dict(SYMBOLIC_NAMESPACE)
    if params:
        for k in params:
            local_dict[k] = sp.Symbol(k, real=True)
    try:
        parsed = sp.sympify(expr_str, locals=local_dict, evaluate=False)
    except Exception as exc:
        raise ValueError(f"Failed to parse symbolic expression '{expr_str}': {exc}") from exc
    if not isinstance(parsed, sp.Expr):
        raise ValueError(f"Parsed object '{expr_str}' is not a valid SymPy Expr: {type(parsed)}")
    return parsed
