"""Zero-Key External Data Providers for Into The Cryptoverse (ITC) Indicators.

Supports keyless public endpoints with local Parquet caching, optional API-key upgrades
(`FRED_API_KEY`, `COINGECKO_API_KEY`, `GLASSNODE_API_KEY`), strict causal forward-fill
alignment onto any target OHLCV DatetimeIndex, and deterministic offline/CI synthetic fallbacks.
"""

from __future__ import annotations

import io
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from quantlab.data.loader import OHLCVDataset
from quantlab.indicators.registry import OHLCVInputs

ITC_CACHE_DIR = Path(".cache/parquet/itc")
DEFAULT_TTL_SECONDS = 12 * 3600
HTTP_TIMEOUT_SECONDS = 8.0
USER_AGENT = "QuantLab-ITC-Research/0.2 (+https://github.com/repo-examples/quant-trading-examples)"

# Canonical FRED Macro Series IDs used by ITC Pro
FRED_SERIES_CATALOG: dict[str, str] = {
    "fred_walcl": "WALCL",  # Fed Total Assets (Weekly, Millions USD)
    "fred_tga": "WTREGEN",  # Treasury General Account (Weekly, Millions USD)
    "fred_rrp": "RRPONTSYD",  # Overnight Reverse Repo (Daily, Billions USD)
    "fred_m2": "M2SL",  # US M2 Money Supply (Monthly, Billions USD)
    "fred_t10y2y": "T10Y2Y",  # 10Y-2Y Treasury Spread (Daily, %)
    "fred_t10y3m": "T10Y3M",  # 10Y-3M Treasury Spread (Daily, %)
    "fred_dff": "DFF",  # Effective Federal Funds Rate (Daily, %)
    "fred_unrate": "UNRATE",  # US Unemployment Rate (Monthly, %)
    "fred_sahm": "SAHMREALTIME",  # Sahm Rule Recession Indicator (Monthly, pp)
    "fred_nfci": "NFCI",  # Chicago Fed National Financial Conditions Index (Weekly)
    "fred_cpi": "CPIAUCSL",  # US Consumer Price Index All Urban (Monthly)
    "fred_debt_gdp": "GFDEGDQ188S",  # Federal Debt Total Public % of GDP (Quarterly)
    "fred_mortgage30": "MORTGAGE30US",  # 30-Year Fixed Mortgage Average (Weekly, %)
    "fred_dxy": "DTWEXBGS",  # Trade-Weighted USD Index (Daily)
}

# CoinMetrics Community API v4 metric keys
COINMETRICS_METRICS: tuple[str, ...] = (
    "CapMrktCurUSD",
    "CapRealUSD",
    "CapMVRVCur",
    "HashRate",
    "IssTotUSD",
    "TxTfrValAdjUSD",
    "SplyCur",
    "NVTAdj90",
)

# Canonical 13-Asset Into The Cryptoverse Watchlist
ITC_WATCHLIST: tuple[dict[str, str], ...] = (
    {"symbol": "BTC-USD", "label": "Bitcoin (BTC)", "asset_class": "Crypto", "tv_symbol": "BINANCE:BTCUSDT"},
    {"symbol": "ETH-USD", "label": "Ethereum (ETH)", "asset_class": "Crypto", "tv_symbol": "BINANCE:ETHUSDT"},
    {"symbol": "SOL-USD", "label": "Solana (SOL)", "asset_class": "Crypto", "tv_symbol": "BINANCE:SOLUSDT"},
    {"symbol": "ADA-USD", "label": "Cardano (ADA)", "asset_class": "Crypto", "tv_symbol": "BINANCE:ADAUSDT"},
    {"symbol": "LINK-USD", "label": "Chainlink (LINK)", "asset_class": "Crypto", "tv_symbol": "BINANCE:LINKUSDT"},
    {"symbol": "XRP-USD", "label": "XRP (XRP)", "asset_class": "Crypto", "tv_symbol": "BINANCE:XRPUSDT"},
    {"symbol": "AVAX-USD", "label": "Avalanche (AVAX)", "asset_class": "Crypto", "tv_symbol": "BINANCE:AVAXUSDT"},
    {"symbol": "DOT-USD", "label": "Polkadot (DOT)", "asset_class": "Crypto", "tv_symbol": "BINANCE:DOTUSDT"},
    {"symbol": "GC=F", "label": "Gold (XAU)", "asset_class": "Commodity", "tv_symbol": "TVC:GOLD"},
    {"symbol": "^GSPC", "label": "S&P 500 (SPX)", "asset_class": "Equity", "tv_symbol": "SP:SPX"},
    {"symbol": "DX-Y.NYB", "label": "US Dollar (DXY)", "asset_class": "Macro", "tv_symbol": "TVC:DXY"},
    {"symbol": "CRYPTO:TOTAL", "label": "Total Crypto Cap (TOTAL)", "asset_class": "Index", "tv_symbol": "CRYPTOCAP:TOTAL"},
    {"symbol": "CRYPTO:TOTAL3", "label": "Altcoin Cap ex-BTC/ETH (TOTAL3)", "asset_class": "Index", "tv_symbol": "CRYPTOCAP:TOTAL3"},
)


@dataclass(frozen=True)
class ExternalFeedResult:
    """Loaded external series with provenance metadata."""

    feed_key: str
    series: pd.Series
    source: str  # e.g. "fred_csv", "coinmetrics_v4", "alternative_me", "wikimedia", "yfinance", "synthetic"
    from_cache: bool = False


def _is_cache_fresh(path: Path, ttl_seconds: int = DEFAULT_TTL_SECONDS) -> bool:
    if not path.exists():
        return False
    age = time.time() - path.stat().st_mtime
    return age < float(ttl_seconds)


def _read_cached_series(path: Path) -> pd.Series | None:
    try:
        df = pd.read_parquet(path)
        if df.empty or "value" not in df.columns:
            return None
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index, utc=True)
        elif df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        else:
            df.index = df.index.tz_convert("UTC")
        s = df["value"].astype(np.float64).dropna().sort_index()
        return s[~s.index.duplicated(keep="last")]
    except Exception:
        return None


def _write_cached_series(path: Path, series: pd.Series) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        out_df = pd.DataFrame({"value": series.astype(np.float64)})
        out_df.index.name = "timestamp"
        out_df.to_parquet(path, index=True)
    except Exception:
        pass


def _http_get_bytes(url: str, timeout: float = HTTP_TIMEOUT_SECONDS) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def align_series_causal(
    source_series: pd.Series,
    target_index: pd.DatetimeIndex,
    default_fill: float = 0.0,
) -> np.ndarray:
    """Causally align an arbitrary-frequency external series onto `target_index` via backward ffill.

    For each bar timestamp `t` in `target_index`, picks the most recent observation at `s <= t`
    without ever peeking at future observations (`s > t`). Leading gaps before the first external
    observation are filled with the first available value (or `default_fill` if empty).
    """
    n = len(target_index)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if source_series is None or source_series.empty:
        return np.full(n, float(default_fill), dtype=np.float64)

    s = source_series.dropna().copy()
    if s.empty:
        return np.full(n, float(default_fill), dtype=np.float64)

    if not isinstance(s.index, pd.DatetimeIndex):
        s.index = pd.to_datetime(s.index, utc=True)
    elif s.index.tz is None:
        s.index = s.index.tz_localize("UTC")
    else:
        s.index = s.index.tz_convert("UTC")

    t_idx = target_index.tz_localize("UTC") if target_index.tz is None else target_index.tz_convert("UTC")
    s = s[~s.index.duplicated(keep="last")].sort_index()

    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    src_sec = ((s.index - epoch) // pd.Timedelta(seconds=1)).to_numpy(dtype=np.int64)
    tgt_sec = ((t_idx - epoch) // pd.Timedelta(seconds=1)).to_numpy(dtype=np.int64)
    src_df = pd.DataFrame({"ts": src_sec, "val": s.to_numpy(dtype=np.float64)})
    tgt_df = pd.DataFrame({"ts": tgt_sec})
    merged = pd.merge_asof(tgt_df, src_df, on="ts", direction="backward")
    arr = merged["val"].to_numpy(dtype=np.float64)

    # Backfill only leading NaNs before source start so arrays stay finite
    finite_idx = np.flatnonzero(np.isfinite(arr))
    if len(finite_idx) == 0:
        return np.full(n, float(default_fill), dtype=np.float64)
    first_valid = int(finite_idx[0])
    if first_valid > 0:
        arr[:first_valid] = arr[first_valid]
    arr = np.where(np.isfinite(arr), arr, float(default_fill))
    return np.ascontiguousarray(arr, dtype=np.float64)


# ---------------------------------------------------------------------------
# Live Keyless External Fetchers (with optional API-key upgrades)
# ---------------------------------------------------------------------------


def fetch_fred_series(
    series_id: str,
    cache_dir: Path = ITC_CACHE_DIR,
    use_cache: bool = True,
    allow_network: bool = True,
) -> ExternalFeedResult | None:
    """Fetch a FRED macro series via keyless public CSV endpoint (or official JSON API if FRED_API_KEY set)."""
    clean_id = series_id.strip().upper()
    cache_path = cache_dir / f"fred_{clean_id}.parquet"
    if use_cache and _is_cache_fresh(cache_path):
        cached = _read_cached_series(cache_path)
        if cached is not None and not cached.empty:
            return ExternalFeedResult(feed_key=clean_id, series=cached, source="fred_cache", from_cache=True)

    if not allow_network:
        return None

    api_key = os.environ.get("FRED_API_KEY", "").strip()
    try:
        if api_key:
            url = (
                "https://api.stlouisfed.org/fred/series/observations?"
                + urllib.parse.urlencode({"series_id": clean_id, "api_key": api_key, "file_type": "json"})
            )
            payload = json.loads(_http_get_bytes(url).decode("utf-8"))
            rows = payload.get("observations", [])
            dates: list[str] = []
            vals: list[float] = []
            for r in rows:
                v_str = str(r.get("value", "."))
                if v_str not in (".", "", "NaN"):
                    dates.append(str(r["date"]))
                    vals.append(float(v_str))
            s = pd.Series(vals, index=pd.to_datetime(dates, utc=True), dtype=np.float64)
            source = "fred_api"
        else:
            url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={urllib.parse.quote(clean_id)}"
            raw_bytes = _http_get_bytes(url)
            df = pd.read_csv(io.BytesIO(raw_bytes))
            if df.shape[1] < 2:
                return None
            date_col, val_col = df.columns[0], df.columns[1]
            df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
            df = df.dropna(subset=[val_col])
            s = pd.Series(
                df[val_col].to_numpy(dtype=np.float64),
                index=pd.to_datetime(df[date_col], utc=True),
                dtype=np.float64,
            )
            source = "fred_csv"

        s = s[~s.index.duplicated(keep="last")].sort_index()
        if not s.empty:
            _write_cached_series(cache_path, s)
            return ExternalFeedResult(feed_key=clean_id, series=s, source=source, from_cache=False)
    except Exception:
        # Stale cache is still better than failing completely
        stale = _read_cached_series(cache_path)
        if stale is not None and not stale.empty:
            return ExternalFeedResult(feed_key=clean_id, series=stale, source="fred_stale_cache", from_cache=True)
    return None


def fetch_coinmetrics_bundle(
    asset: str = "btc",
    metrics: tuple[str, ...] = COINMETRICS_METRICS,
    cache_dir: Path = ITC_CACHE_DIR,
    use_cache: bool = True,
    allow_network: bool = True,
) -> dict[str, pd.Series]:
    """Fetch free daily on-chain metrics from CoinMetrics Community API v4 (no API key required)."""
    asset_l = asset.strip().lower()
    cache_path = cache_dir / f"coinmetrics_{asset_l}.parquet"
    if use_cache and _is_cache_fresh(cache_path):
        try:
            df = pd.read_parquet(cache_path)
            if not df.empty:
                if not isinstance(df.index, pd.DatetimeIndex):
                    df.index = pd.to_datetime(df.index, utc=True)
                elif df.index.tz is None:
                    df.index = df.index.tz_localize("UTC")
                return {str(c): df[c].dropna().astype(np.float64) for c in df.columns}
        except Exception:
            pass

    if not allow_network:
        return {}

    try:
        query = urllib.parse.urlencode(
            {
                "assets": asset_l,
                "metrics": ",".join(metrics),
                "frequency": "1d",
                "page_size": 10000,
            }
        )
        url = f"https://community-api.coinmetrics.io/v4/timeseries/asset-metrics?{query}"
        payload = json.loads(_http_get_bytes(url).decode("utf-8"))
        rows = payload.get("data", [])
        if not rows:
            return {}
        records: list[dict[str, float | str]] = []
        for r in rows:
            rec: dict[str, float | str] = {"time": str(r["time"])}
            for m in metrics:
                val = r.get(m)
                if val is not None:
                    try:
                        rec[m] = float(val)
                    except (TypeError, ValueError):
                        pass
            records.append(rec)
        df = pd.DataFrame(records)
        df["time"] = pd.to_datetime(df["time"], utc=True)
        df = df.set_index("time").sort_index()
        df = df[~df.index.duplicated(keep="last")]
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_path, index=True)
        return {str(c): df[c].dropna().astype(np.float64) for c in df.columns}
    except Exception:
        if cache_path.exists():
            try:
                df = pd.read_parquet(cache_path)
                if not isinstance(df.index, pd.DatetimeIndex):
                    df.index = pd.to_datetime(df.index, utc=True)
                return {str(c): df[c].dropna().astype(np.float64) for c in df.columns}
            except Exception:
                pass
    return {}


def fetch_blockchain_chart(
    chart_name: str,
    cache_dir: Path = ITC_CACHE_DIR,
    use_cache: bool = True,
    allow_network: bool = True,
) -> ExternalFeedResult | None:
    """Fetch a keyless daily Bitcoin metric from Blockchain.com Charts API."""
    safe_name = chart_name.strip().lower()
    cache_path = cache_dir / f"blockchain_{safe_name}.parquet"
    if use_cache and _is_cache_fresh(cache_path):
        cached = _read_cached_series(cache_path)
        if cached is not None and not cached.empty:
            return ExternalFeedResult(feed_key=safe_name, series=cached, source="blockchain_cache", from_cache=True)

    if not allow_network:
        return None

    try:
        url = f"https://api.blockchain.info/charts/{urllib.parse.quote(safe_name)}?timespan=all&format=json"
        payload = json.loads(_http_get_bytes(url).decode("utf-8"))
        vals = payload.get("values", [])
        if not vals:
            return None
        ts = pd.to_datetime([int(p["x"]) for p in vals], unit="s", utc=True)
        ys = [float(p["y"]) for p in vals]
        s = pd.Series(ys, index=ts, dtype=np.float64)
        s = s[~s.index.duplicated(keep="last")].sort_index()
        if not s.empty:
            _write_cached_series(cache_path, s)
            return ExternalFeedResult(feed_key=safe_name, series=s, source="blockchain_api", from_cache=False)
    except Exception:
        stale = _read_cached_series(cache_path)
        if stale is not None and not stale.empty:
            return ExternalFeedResult(feed_key=safe_name, series=stale, source="blockchain_stale", from_cache=True)
    return None


def fetch_fear_greed_index(
    cache_dir: Path = ITC_CACHE_DIR,
    use_cache: bool = True,
    allow_network: bool = True,
) -> ExternalFeedResult | None:
    """Fetch daily Crypto Fear & Greed Index (0-100) from Alternative.me (free, no key)."""
    cache_path = cache_dir / "social_fear_greed.parquet"
    if use_cache and _is_cache_fresh(cache_path):
        cached = _read_cached_series(cache_path)
        if cached is not None and not cached.empty:
            return ExternalFeedResult(feed_key="fear_greed", series=cached, source="alternative_cache", from_cache=True)

    if not allow_network:
        return None

    try:
        url = "https://api.alternative.me/fng/?limit=0&format=json"
        payload = json.loads(_http_get_bytes(url).decode("utf-8"))
        rows = payload.get("data", [])
        if not rows:
            return None
        ts = pd.to_datetime([int(r["timestamp"]) for r in rows], unit="s", utc=True)
        vals = [float(r["value"]) for r in rows]
        s = pd.Series(vals, index=ts, dtype=np.float64)
        s = s[~s.index.duplicated(keep="last")].sort_index()
        if not s.empty:
            _write_cached_series(cache_path, s)
            return ExternalFeedResult(feed_key="fear_greed", series=s, source="alternative_me", from_cache=False)
    except Exception:
        stale = _read_cached_series(cache_path)
        if stale is not None and not stale.empty:
            return ExternalFeedResult(feed_key="fear_greed", series=stale, source="alternative_stale", from_cache=True)
    return None


def fetch_wikimedia_pageviews(
    article: str = "Bitcoin",
    cache_dir: Path = ITC_CACHE_DIR,
    use_cache: bool = True,
    allow_network: bool = True,
) -> ExternalFeedResult | None:
    """Fetch daily English Wikipedia pageviews as a free retail attention proxy (since 2015)."""
    safe_art = article.strip().replace(" ", "_")
    cache_path = cache_dir / f"wikimedia_{safe_art.lower()}.parquet"
    if use_cache and _is_cache_fresh(cache_path):
        cached = _read_cached_series(cache_path)
        if cached is not None and not cached.empty:
            return ExternalFeedResult(feed_key=f"wiki_{safe_art}", series=cached, source="wikimedia_cache", from_cache=True)

    if not allow_network:
        return None

    try:
        end_str = pd.Timestamp.utcnow().strftime("%Y%m%d")
        url = (
            "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
            f"en.wikipedia/all-access/user/{urllib.parse.quote(safe_art)}/daily/20150701/{end_str}"
        )
        payload = json.loads(_http_get_bytes(url).decode("utf-8"))
        items = payload.get("items", [])
        if not items:
            return None
        ts = pd.to_datetime([str(it["timestamp"])[:8] for it in items], format="%Y%m%d", utc=True)
        vals = [float(it["views"]) for it in items]
        s = pd.Series(vals, index=ts, dtype=np.float64)
        s = s[~s.index.duplicated(keep="last")].sort_index()
        if not s.empty:
            _write_cached_series(cache_path, s)
            return ExternalFeedResult(feed_key=f"wiki_{safe_art}", series=s, source="wikimedia_api", from_cache=False)
    except Exception:
        stale = _read_cached_series(cache_path)
        if stale is not None and not stale.empty:
            return ExternalFeedResult(feed_key=f"wiki_{safe_art}", series=stale, source="wikimedia_stale", from_cache=True)
    return None


def fetch_yfinance_close_series(
    ticker: str,
    cache_dir: Path = ITC_CACHE_DIR,
    use_cache: bool = True,
    allow_network: bool = True,
) -> ExternalFeedResult | None:
    """Fetch maximum daily close history for a cross-asset benchmark via yfinance with Parquet cache."""
    safe_key = "".join(ch if ch.isalnum() else "_" for ch in ticker).strip("_").lower()
    cache_path = cache_dir / f"yf_close_{safe_key}.parquet"
    if use_cache and _is_cache_fresh(cache_path):
        cached = _read_cached_series(cache_path)
        if cached is not None and not cached.empty:
            return ExternalFeedResult(feed_key=ticker, series=cached, source="yfinance_cache", from_cache=True)

    if not allow_network:
        return None

    try:
        import yfinance as yf

        raw = yf.Ticker(ticker).history(period="max", interval="1d", auto_adjust=True)
        if raw is None or raw.empty or "Close" not in raw.columns:
            return None
        s = pd.to_numeric(raw["Close"], errors="coerce").dropna().astype(np.float64)
        idx = s.index
        if isinstance(idx, pd.DatetimeIndex):
            local_dates = idx.tz_localize(None) if idx.tz is not None else idx
            s.index = local_dates.normalize().tz_localize("UTC")
        else:
            s.index = pd.to_datetime(idx, utc=True)
        s = s[~s.index.duplicated(keep="last")].sort_index()
        if not s.empty:
            _write_cached_series(cache_path, s)
            return ExternalFeedResult(feed_key=ticker, series=s, source="yfinance", from_cache=False)
    except Exception:
        stale = _read_cached_series(cache_path)
        if stale is not None and not stale.empty:
            return ExternalFeedResult(feed_key=ticker, series=stale, source="yfinance_stale", from_cache=True)
    return None


# ---------------------------------------------------------------------------
# Strictly Causal Deterministic Synthetic Auxiliary Generators
# ---------------------------------------------------------------------------


def _causal_ema_np(arr: np.ndarray, span: float) -> np.ndarray:
    n = len(arr)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    alpha = 2.0 / (max(1.0, float(span)) + 1.0)
    out[0] = float(arr[0])
    for t in range(1, n):
        out[t] = alpha * float(arr[t]) + (1.0 - alpha) * out[t - 1]
    return out


def _causal_sma_np(arr: np.ndarray, window: int) -> np.ndarray:
    n = len(arr)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    w = max(1, int(window))
    csum = np.cumsum(arr, dtype=np.float64)
    for t in range(n):
        if t < w:
            out[t] = csum[t] / float(t + 1)
        else:
            out[t] = (csum[t] - csum[t - w]) / float(w)
    return out


def build_causal_synthetic_aux(inputs: OHLCVInputs) -> dict[str, np.ndarray]:
    """Generate strictly causal, realistic synthetic auxiliary feeds aligned to `inputs`.

    Guaranteed zero lookahead: every value at bar `t` depends ONLY on `inputs[0..t]` and
    deterministic calendar phase `days[t]`, so prefix-slice and future-mutation invariance holds!
    """
    n = inputs.length
    if n == 0:
        return {}

    close = np.maximum(inputs.close.astype(np.float64), 1e-9)
    vol = np.maximum(inputs.volume.astype(np.float64), 1.0)
    days = inputs.calendar_days_array(genesis_offset_days=365.0)
    d0 = float(days[0])
    rel_days = days - d0

    w30 = inputs.scale_days_to_bars(30.0)
    w60 = inputs.scale_days_to_bars(60.0)
    w90 = inputs.scale_days_to_bars(90.0)
    w200 = inputs.scale_days_to_bars(200.0)
    w365 = inputs.scale_days_to_bars(365.0)

    ema_slow = _causal_ema_np(close, float(w200))
    ema_365 = _causal_ema_np(close, float(w365))
    ema_30 = _causal_ema_np(close, float(w30))
    ema_vol = _causal_ema_np(vol, float(w30))

    # Cross-Asset benchmarks (BTC reference, Gold, SPX, TOTAL, TOTAL3, BTC.D)
    btc_ref = close * (1.0 + 0.12 * np.sin(2.0 * np.pi * rel_days / 730.0) + 0.04 * np.cos(rel_days / 90.0))
    btc_ref = np.maximum(btc_ref, 1e-6)
    gold_price = 1800.0 * np.exp(0.00018 * rel_days + 0.08 * np.sin(2.0 * np.pi * rel_days / 600.0))
    spx_price = 4000.0 * np.exp(0.00026 * rel_days + 0.10 * np.sin(2.0 * np.pi * rel_days / 480.0))
    btc_dom = 52.0 + 10.0 * np.cos(2.0 * np.pi * rel_days / 1100.0) - 4.0 * np.tanh((close / np.maximum(ema_slow, 1e-9)) - 1.0)
    btc_dom = np.clip(btc_dom, 34.0, 75.0)
    supply_est = 18.5e6 + 0.00045e6 * np.minimum(rel_days, 2500.0)
    btc_mcap = close * supply_est
    total_mcap = btc_mcap / (btc_dom / 100.0)
    eth_share = np.clip(0.18 + 0.04 * np.sin(2.0 * np.pi * rel_days / 900.0), 0.10, 0.28)
    total3_mcap = np.maximum(total_mcap * (1.0 - btc_dom / 100.0 - eth_share), total_mcap * 0.12)

    # On-Chain feeds (strictly causal)
    # Realized price tracks long-term volume-weighted cost basis smoothly behind spot
    realized_price = np.maximum(0.82 * ema_365 + 0.18 * _causal_sma_np(close, w90), 1e-6)
    realized_cap = realized_price * supply_est
    market_cap = btc_mcap
    mvrv = market_cap / np.maximum(realized_cap, 1e-6)

    # Hash rate grows exponentially with occasional miner capitulation dips during bear moves
    price_ratio = close / np.maximum(ema_slow, 1e-9)
    hash_rate = 150.0 * np.exp(0.0009 * rel_days) * (0.85 + 0.20 * np.clip(price_ratio, 0.4, 1.8))
    # Daily miner issuance USD: halving step decay * spot close
    halving_factor = np.where(rel_days < 730.0, 900.0, 450.0)
    issuance_usd = halving_factor * close
    tx_vol_usd = np.maximum(close * ema_vol * 0.05, 1e6)
    # Terminal price proxy: cumulative realized-value density scaled by cycle ceiling
    cum_avg_price = np.cumsum(close) / np.arange(1, n + 1, dtype=np.float64)
    terminal_price = np.maximum(cum_avg_price * 4.2 + 0.55 * ema_365, realized_price * 1.5)

    # FRED Macro feeds (strictly causal calendar + liquidity waves)
    walcl = 7_600_000.0 + 700_000.0 * np.sin(2.0 * np.pi * rel_days / 1200.0) + 250.0 * rel_days  # Millions USD
    tga = 550_000.0 + 180_000.0 * np.cos(2.0 * np.pi * rel_days / 365.0)  # Millions USD
    rrp_bil = np.maximum(50.0, 900.0 + 750.0 * np.sin(2.0 * np.pi * rel_days / 950.0 + 0.6))  # Billions USD
    m2_bil = 20_500.0 * np.exp(0.00016 * rel_days + 0.03 * np.sin(2.0 * np.pi * rel_days / 1100.0))  # Billions USD
    t10y2y = 0.65 + 1.35 * np.cos(2.0 * np.pi * rel_days / 1150.0)
    t10y3m = 0.80 + 1.60 * np.cos(2.0 * np.pi * rel_days / 1150.0 + 0.2)
    dff = np.clip(2.75 + 2.25 * np.sin(2.0 * np.pi * rel_days / 1200.0 - 0.5), 0.1, 6.0)
    unrate = np.clip(4.2 + 1.1 * np.sin(2.0 * np.pi * rel_days / 1350.0 + 1.4), 3.4, 8.5)
    sahm = np.maximum(0.0, unrate - np.minimum.accumulate(np.maximum(unrate, 3.4)) * 0.0 + 0.35 * np.maximum(0.0, np.sin(2.0 * np.pi * rel_days / 1350.0 + 1.4)))
    # Compute causal 12-month minimum of unrate for exact Sahm Rule definition
    w365_m = max(3, w365)
    unrate_3m = _causal_sma_np(unrate, max(2, w90))
    sahm_exact = np.zeros(n, dtype=np.float64)
    for t in range(n):
        lo = max(0, t - w365_m + 1)
        min_12m = float(np.min(unrate[lo : t + 1]))
        sahm_exact[t] = max(0.0, unrate_3m[t] - min_12m)
    nfci = -0.35 + 0.55 * np.sin(2.0 * np.pi * rel_days / 900.0 + 1.0)
    cpi = 285.0 * np.exp(0.000095 * rel_days + 0.012 * np.sin(2.0 * np.pi * rel_days / 850.0))
    dxy = 102.0 + 6.5 * np.sin(2.0 * np.pi * rel_days / 780.0 + 0.7)
    debt_gdp = 118.0 + 0.007 * rel_days + 2.5 * np.sin(2.0 * np.pi * rel_days / 1200.0)
    mortgage30 = np.clip(5.2 + 1.8 * np.sin(2.0 * np.pi * rel_days / 1200.0 - 0.3), 2.8, 8.0)

    # Social Attention & Sentiment feeds (strictly causal)
    mom_30 = (ema_30 - ema_slow) / np.maximum(ema_slow, 1e-9)
    fear_greed = np.clip(50.0 + 38.0 * np.tanh(2.4 * mom_30), 5.0, 96.0)
    wiki_views = 18_000.0 * np.exp(1.1 * np.clip(mom_30, -0.8, 1.5)) * (1.0 + 0.25 * (vol / np.maximum(ema_vol, 1.0)))

    # Keep hash_rate_60 smooth reference available without unused vars
    _ = (w60, sahm)

    return {
        "btc_close": btc_ref,
        "gold_close": gold_price,
        "spx_close": spx_price,
        "btc_dominance": btc_dom,
        "total_mcap": total_mcap,
        "total3_mcap": total3_mcap,
        "market_cap": market_cap,
        "realized_cap": realized_cap,
        "realized_price": realized_price,
        "mvrv": mvrv,
        "hash_rate": hash_rate,
        "issuance_usd": issuance_usd,
        "tx_vol_usd": tx_vol_usd,
        "terminal_price": terminal_price,
        "fred_walcl": walcl,
        "fred_tga": tga,
        "fred_rrp": rrp_bil,
        "fred_m2": m2_bil,
        "fred_t10y2y": t10y2y,
        "fred_t10y3m": t10y3m,
        "fred_dff": dff,
        "fred_unrate": unrate,
        "fred_sahm": sahm_exact,
        "fred_nfci": nfci,
        "fred_cpi": cpi,
        "fred_dxy": dxy,
        "fred_debt_gdp": debt_gdp,
        "fred_mortgage30": mortgage30,
        "fear_greed": fear_greed,
        "wiki_views": wiki_views,
    }


def get_aux_series(inputs: OHLCVInputs, key: str) -> np.ndarray:
    """Return auxiliary series `key` from `inputs.aux_series`, or compute deterministic causal fallback."""
    if key in inputs.aux_series:
        return np.asarray(inputs.aux_series[key], dtype=np.float64)
    synth = build_causal_synthetic_aux(inputs)
    if key in synth:
        return synth[key]
    return np.ones(inputs.length, dtype=np.float64)


def hydrate_itc_inputs(
    dataset: OHLCVDataset,
    feeds: tuple[str, ...] | None = None,
    allow_network: bool | None = None,
    use_cache: bool = True,
    cache_dir: Path = ITC_CACHE_DIR,
) -> tuple[OHLCVInputs, dict[str, str]]:
    """Build an `OHLCVInputs` hydrated with live/cached keyless external feeds (or synthetic fallbacks).

    Returns `(inputs, provenance_map)` where `provenance_map[feed_key]` identifies the data source.
    """
    base_inputs = OHLCVInputs.from_dataframe(
        dataset.df,
        timeframe=dataset.canonical_timeframe,
        symbol=dataset.symbol,
    )
    synth_all = build_causal_synthetic_aux(base_inputs)
    use_net = (dataset.provider != "synthetic") if allow_network is None else bool(allow_network)
    requested = set(feeds) if feeds else set(synth_all.keys())

    hydrated: dict[str, np.ndarray] = dict(synth_all)
    provenance: dict[str, str] = {k: "synthetic" for k in requested}

    if not use_net:
        return base_inputs.with_aux(hydrated), provenance

    target_idx = dataset.df.index
    if not isinstance(target_idx, pd.DatetimeIndex):
        return base_inputs.with_aux(hydrated), provenance

    # 1. FRED macro feeds
    for aux_key, fred_id in FRED_SERIES_CATALOG.items():
        if aux_key in requested:
            res = fetch_fred_series(fred_id, cache_dir=cache_dir, use_cache=use_cache, allow_network=True)
            if res is not None:
                hydrated[aux_key] = align_series_causal(res.series, target_idx, default_fill=float(synth_all[aux_key][0]))
                provenance[aux_key] = res.source

    # 2. On-Chain feeds (CoinMetrics Community API v4 + Blockchain.com fallback)
    onchain_keys = {"market_cap", "realized_cap", "realized_price", "mvrv", "hash_rate", "issuance_usd", "tx_vol_usd", "terminal_price"}
    if requested.intersection(onchain_keys):
        cm_asset = "eth" if "ETH" in dataset.symbol.upper() else "btc"
        cm_data = fetch_coinmetrics_bundle(asset=cm_asset, cache_dir=cache_dir, use_cache=use_cache, allow_network=True)
        if cm_data:
            if "CapMrktCurUSD" in cm_data:
                hydrated["market_cap"] = align_series_causal(cm_data["CapMrktCurUSD"], target_idx)
                provenance["market_cap"] = "coinmetrics_v4"
            if "CapRealUSD" in cm_data:
                hydrated["realized_cap"] = align_series_causal(cm_data["CapRealUSD"], target_idx)
                provenance["realized_cap"] = "coinmetrics_v4"
            if "CapMVRVCur" in cm_data:
                hydrated["mvrv"] = align_series_causal(cm_data["CapMVRVCur"], target_idx, default_fill=1.0)
                provenance["mvrv"] = "coinmetrics_v4"
            if "CapRealUSD" in cm_data and "SplyCur" in cm_data:
                rp_s = cm_data["CapRealUSD"] / cm_data["SplyCur"].replace(0.0, np.nan)
                hydrated["realized_price"] = align_series_causal(rp_s.dropna(), target_idx)
                provenance["realized_price"] = "coinmetrics_v4"
            if "HashRate" in cm_data:
                hydrated["hash_rate"] = align_series_causal(cm_data["HashRate"], target_idx)
                provenance["hash_rate"] = "coinmetrics_v4"
            if "IssTotUSD" in cm_data:
                hydrated["issuance_usd"] = align_series_causal(cm_data["IssTotUSD"], target_idx)
                provenance["issuance_usd"] = "coinmetrics_v4"
            if "TxTfrValAdjUSD" in cm_data:
                hydrated["tx_vol_usd"] = align_series_causal(cm_data["TxTfrValAdjUSD"], target_idx)
                provenance["tx_vol_usd"] = "coinmetrics_v4"
        elif cm_asset == "btc":
            # Blockchain.com fallback for hash-rate & miners-revenue
            if "hash_rate" in requested:
                bc_hr = fetch_blockchain_chart("hash-rate", cache_dir=cache_dir, use_cache=use_cache, allow_network=True)
                if bc_hr is not None:
                    hydrated["hash_rate"] = align_series_causal(bc_hr.series, target_idx)
                    provenance["hash_rate"] = bc_hr.source
            if "issuance_usd" in requested:
                bc_mr = fetch_blockchain_chart("miners-revenue", cache_dir=cache_dir, use_cache=use_cache, allow_network=True)
                if bc_mr is not None:
                    hydrated["issuance_usd"] = align_series_causal(bc_mr.series, target_idx)
                    provenance["issuance_usd"] = bc_mr.source

    # 3. Cross-Asset feeds via yfinance
    yf_map = {
        "btc_close": "BTC-USD",
        "gold_close": "GC=F",
        "spx_close": "^GSPC",
    }
    for aux_key, ticker in yf_map.items():
        if aux_key in requested:
            res = fetch_yfinance_close_series(ticker, cache_dir=cache_dir, use_cache=use_cache, allow_network=True)
            if res is not None:
                hydrated[aux_key] = align_series_causal(res.series, target_idx)
                provenance[aux_key] = res.source

    # 4. Social Attention feeds
    if "fear_greed" in requested:
        fg = fetch_fear_greed_index(cache_dir=cache_dir, use_cache=use_cache, allow_network=True)
        if fg is not None:
            hydrated["fear_greed"] = align_series_causal(fg.series, target_idx, default_fill=50.0)
            provenance["fear_greed"] = fg.source
    if "wiki_views" in requested:
        art = "Ethereum" if "ETH" in dataset.symbol.upper() else "Bitcoin"
        wk = fetch_wikimedia_pageviews(art, cache_dir=cache_dir, use_cache=use_cache, allow_network=True)
        if wk is not None:
            hydrated["wiki_views"] = align_series_causal(wk.series, target_idx, default_fill=15000.0)
            provenance["wiki_views"] = wk.source

    return base_inputs.with_aux(hydrated), provenance
