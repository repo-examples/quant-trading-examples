"""Comprehensive unit & integration tests for the 35-indicator Into The Cryptoverse (ITC) Suite."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import sympy as sp
from typer.testing import CliRunner

from quantlab.cli import app
from quantlab.dashboard.app import build_dashboard_bundle, run_dashboard_self_check
from quantlab.dashboard.itc_studio import SPEC_ITC_ID, build_itc_studio_bundle
from quantlab.data.itc_providers import (
    align_series_causal,
    fetch_fred_series,
    hydrate_itc_inputs,
)
from quantlab.data.loader import fetch_ohlcv, generate_synthetic_ohlcv
from quantlab.indicators.registry import OHLCVInputs, get_registry
from quantlab.itc.risk_table import build_multi_asset_risk_table
from quantlab.itc.strategies import (
    build_exit_strategy_ladder,
    build_mpt_dataset,
    run_dynamic_dca_backtest,
    run_mpt_optimization,
)
from quantlab.transpiler.pine_v6 import transpile_to_pine_v6

runner = CliRunner()


def test_itc_registry_has_all_35_indicators_across_5_categories() -> None:
    reg = get_registry()
    assert len(reg.list_all("baseline")) == 5
    assert len(reg.list_all("physics")) == 3
    assert len(reg.list_all("itc_cycle")) == 13
    assert len(reg.list_all("itc_cross_asset")) == 6
    assert len(reg.list_all("itc_onchain")) == 8
    assert len(reg.list_all("itc_macro")) == 6
    assert len(reg.list_all("itc_social")) == 2
    assert len(reg.list_all("itc")) == 35
    assert len(reg.list_all("all")) == 43


def test_all_35_itc_indicators_evaluate_finitely_including_constant_series() -> None:
    reg = get_registry()
    df = generate_synthetic_ohlcv(bars=320, seed=42)
    inputs = OHLCVInputs.from_dataframe(df, timeframe="1D", symbol="BTC-USD")

    const_df = pd.DataFrame(
        {
            "open": np.full(140, 100.0),
            "high": np.full(140, 100.0),
            "low": np.full(140, 100.0),
            "close": np.full(140, 100.0),
            "volume": np.full(140, 1000.0),
        },
        index=pd.date_range("2023-01-01", periods=140, freq="1D", tz="UTC"),
    )
    const_inputs = OHLCVInputs.from_dataframe(const_df, timeframe="1D", symbol="CONST")

    for spec in reg.list_all("itc"):
        ast = spec.symbolic_ast()
        assert isinstance(ast, sp.Expr), f"{spec.name} symbolic_ast is not sp.Expr"

        out = spec.evaluate(inputs)
        assert len(out) == 320
        assert np.all(np.isfinite(out)), f"{spec.name} emitted non-finite values on synthetic data"
        if spec.risk_scale:
            assert float(np.min(out)) >= -1e-9 and float(np.max(out)) <= 1.0 + 1e-9, (
                f"{spec.name} out of [0, 1] risk bounds: [{np.min(out)}, {np.max(out)}]"
            )

        bands = spec.evaluate_bands(inputs)
        assert len(bands) >= 1
        for b_name, b_arr in bands.items():
            assert len(b_arr) == 320
            assert np.all(np.isfinite(b_arr)), f"{spec.name}.{b_name} emitted non-finite values"

        out_const = spec.evaluate(const_inputs)
        assert len(out_const) == 140
        assert np.all(np.isfinite(out_const)), f"{spec.name} non-finite on constant series"


def test_all_causal_itc_indicators_enforce_strict_zero_lookahead() -> None:
    reg = get_registry()
    df = generate_synthetic_ohlcv(bars=260, seed=42)
    inputs_full = OHLCVInputs.from_dataframe(df, timeframe="1D", symbol="BTC-USD")
    cutoff = 150
    inputs_prefix = inputs_full.slice_to(cutoff)

    mutated_df = df.copy()
    for col in ("open", "high", "low", "close", "volume"):
        mutated_df.iloc[cutoff:, mutated_df.columns.get_loc(col)] *= 18.0
    inputs_mutated = OHLCVInputs.from_dataframe(mutated_df, timeframe="1D", symbol="BTC-USD")

    causal_specs = [s for s in reg.list_all("itc") if s.is_causal]
    assert len(causal_specs) >= 20

    for spec in causal_specs:
        out_full = spec.evaluate(inputs_full)
        out_prefix = spec.evaluate(inputs_prefix)
        out_mut = spec.evaluate(inputs_mutated)
        assert np.max(np.abs(out_full[:cutoff] - out_prefix)) < 1e-10, (
            f"{spec.name} violated prefix-slice causality!"
        )
        assert np.max(np.abs(out_full[:cutoff] - out_mut[:cutoff])) < 1e-10, (
            f"{spec.name} violated future-mutation causality!"
        )

    # Also verify ITC_PriceRisk causal_mode=1 is strictly zero-lookahead
    pr_spec = reg.get("ITC_PriceRisk")
    pr_full = pr_spec.evaluate(inputs_full, causal_mode=1)
    pr_prefix = pr_spec.evaluate(inputs_prefix, causal_mode=1)
    pr_mut = pr_spec.evaluate(inputs_mutated, causal_mode=1)
    assert np.max(np.abs(pr_full[:cutoff] - pr_prefix)) < 1e-10
    assert np.max(np.abs(pr_full[:cutoff] - pr_mut[:cutoff])) < 1e-10


def test_calendar_aware_scaling_and_causal_external_alignment() -> None:
    df_1d = generate_synthetic_ohlcv(timeframe="1D", bars=100, seed=42)
    df_1w = generate_synthetic_ohlcv(timeframe="1W", bars=100, seed=42)
    df_4h = generate_synthetic_ohlcv(timeframe="4h", bars=100, seed=42)

    in_1d = OHLCVInputs.from_dataframe(df_1d)
    in_1w = OHLCVInputs.from_dataframe(df_1w)
    in_4h = OHLCVInputs.from_dataframe(df_4h)

    assert in_1d.scale_weeks_to_bars(20.0) == 140
    assert in_1w.scale_weeks_to_bars(20.0) == 20
    assert in_4h.scale_weeks_to_bars(20.0) == 840

    # Verify align_series_causal never peeks ahead at future external observations
    target_idx = pd.date_range("2024-01-01", periods=10, freq="1D", tz="UTC")
    src = pd.Series([10.0, 20.0, 999.0], index=pd.to_datetime(["2024-01-01", "2024-01-05", "2024-01-09"], utc=True))
    aligned = align_series_causal(src, target_idx)
    assert aligned[0] == 10.0
    assert aligned[3] == 10.0  # Jan 4 still sees Jan 1 (10.0), NOT Jan 5 (20.0)
    assert aligned[4] == 20.0  # Jan 5 sees 20.0
    assert aligned[7] == 20.0  # Jan 8 still sees 20.0, NOT Jan 9 (999.0)
    assert aligned[8] == 999.0

    # Mixed resolution DatetimeIndex (datetime64[s, UTC] target vs datetime64[ns, UTC] source)
    target_sec = target_idx.as_unit("s")
    src_ns = pd.Series(
        [10.0, 20.0, 999.0],
        index=pd.to_datetime(["2024-01-01", "2024-01-05", "2024-01-09"], utc=True).as_unit("ns"),
    )
    aligned_mixed = align_series_causal(src_ns, target_sec)
    assert np.allclose(aligned_mixed, aligned)


def test_fred_csv_fetch_and_parquet_cache_mocked(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    csv_payload = b"DATE,M2SL\n2024-01-01,20800.5\n2024-02-01,20910.2\n2024-03-01,.\n2024-04-01,21050.0\n"
    monkeypatch.setattr("quantlab.data.itc_providers._http_get_bytes", lambda url, timeout=8.0: csv_payload)

    res_live = fetch_fred_series("M2SL", cache_dir=tmp_path, use_cache=True, allow_network=True)
    assert res_live is not None
    assert res_live.source == "fred_csv"
    assert len(res_live.series) == 3
    assert float(res_live.series.iloc[-1]) == pytest.approx(21050.0)

    # Subsequent call hits local Parquet cache without network
    res_cached = fetch_fred_series("M2SL", cache_dir=tmp_path, use_cache=True, allow_network=False)
    assert res_cached is not None
    assert res_cached.from_cache is True
    assert len(res_cached.series) == 3


def test_all_35_itc_indicators_transpile_to_valid_pine_v6() -> None:
    reg = get_registry()
    for spec in reg.list_all("itc"):
        art = transpile_to_pine_v6(spec)
        assert art.pine_code.startswith("//@version=6"), f"{spec.name} missing //@version=6"
        assert "indicator(" in art.pine_code
        assert "float ql_signal =" in art.pine_code
        assert "plot(ql_signal" in art.pine_code
        assert "## 3. TradingView Pine Script v6 Implementation" in art.research_card_md

    # Multi-band overlay with fill()
    bmsb_art = transpile_to_pine_v6(reg.get("ITC_BullMarketSupportBand"))
    assert "p_bmsb_sma = plot(" in bmsb_art.pine_code
    assert "p_bmsb_ema = plot(" in bmsb_art.pine_code
    assert "fill(p_bmsb_sma, p_bmsb_ema" in bmsb_art.pine_code

    # External FRED request.security() compilation (deduplicated)
    liq_art = transpile_to_pine_v6(reg.get("ITC_NetLiquidity"))
    assert 'request.security("FRED:WALCL", "D", close' in liq_art.pine_code
    assert 'request.security("FRED:WTREGEN", "D", close' in liq_art.pine_code
    assert 'request.security("FRED:RRPONTSYD", "D", close' in liq_art.pine_code
    assert "lookahead=barmerge.lookahead_off" in liq_art.pine_code

    # Risk gradient & decile lines
    risk_art = transpile_to_pine_v6(reg.get("ITC_PriceRisk"))
    assert "color.from_gradient(ql_signal, 0.0, 1.0" in risk_art.pine_code
    assert 'hline(0.2, title="Deep Value 0.2"' in risk_art.pine_code
    assert 'hline(0.8, title="High Risk 0.8"' in risk_art.pine_code
    assert 'int causal_mode = input.int(0, "causal_mode", minval=0)' in risk_art.pine_code

    # Social input.source fallback
    soc_art = transpile_to_pine_v6(reg.get("ITC_SocialRisk"))
    assert "input.source(close" in soc_art.pine_code


def test_itc_risk_table_dca_exit_ladder_and_mpt() -> None:
    # 1. 13-Asset Risk Table
    rows = build_multi_asset_risk_table(provider="synthetic", bars=300, seed=42, allow_network=False)
    assert len(rows) == 13
    risks = [r.price_risk for r in rows]
    assert risks == sorted(risks)
    assert all(0.0 <= r <= 1.0 for r in risks)
    assert all(r.bmsb_status in ("Above BMSB", "Inside BMSB", "Below BMSB") for r in rows)

    # 2. Dynamic DCA Backtester (Full-Sample vs Causal Walk-Forward)
    ds = fetch_ohlcv(symbol="SYNTH:COUPLED_OU", provider="synthetic", bars=500, seed=42, use_cache=False)
    inputs, prov = hydrate_itc_inputs(ds, allow_network=False)
    assert prov["fred_m2"] == "synthetic"

    dca_full = run_dynamic_dca_backtest(inputs, base_contribution=100.0, fee_bps=10.0, causal_risk_mode=False)
    assert dca_full.lookahead_warning is not None
    assert dca_full.dynamic_dca.total_contributed == pytest.approx(dca_full.regular_dca.total_contributed)
    assert float(np.min(dca_full.dynamic_dca.cash_curve)) >= -1e-9
    assert dca_full.dynamic_dca.final_value > 0.0

    dca_causal = run_dynamic_dca_backtest(inputs, base_contribution=100.0, fee_bps=10.0, causal_risk_mode=True)
    assert dca_causal.lookahead_warning is None
    assert dca_causal.causal_risk_mode is True

    # 3. Exit Strategy Ladder
    ladder = build_exit_strategy_ladder(inputs, initial_units=2.0, fee_bps=10.0)
    assert len(ladder.tiers) == 5
    proj_prices = [t.projected_price for t in ladder.tiers]
    assert proj_prices == sorted(proj_prices)
    total_sold = sum(t.units_sold for t in ladder.tiers)
    assert total_sold + ladder.remaining_moonbag_units == pytest.approx(2.0, rel=1e-6)
    assert ladder.total_extracted_usd > 0.0

    # 4. Modern Portfolio Theory Optimizer & Weighted Risk
    ret_map, r_map, mc_map, bpy = build_mpt_dataset(
        symbols=["BTC-USD", "ETH-USD", "SOL-USD", "ADA-USD", "LINK-USD"],
        provider="synthetic",
        bars=320,
        seed=42,
        allow_network=False,
    )
    mpt = run_mpt_optimization(ret_map, r_map, mc_map, bars_per_year=bpy, max_weight=0.65, seed=42)
    assert len(mpt.symbols) == 5
    for alloc in (mpt.max_sharpe, mpt.min_volatility, mpt.risk_parity, mpt.market_cap_weighted):
        assert sum(alloc.weights.values()) == pytest.approx(1.0, abs=1e-5)
        assert 0.0 <= alloc.weighted_risk <= 1.0
    assert mpt.min_volatility.annual_volatility_pct <= mpt.max_sharpe.annual_volatility_pct + 0.5


def test_itc_cli_subcommands_and_unified_dashboard(tmp_path: Path) -> None:
    res_list = runner.invoke(app, ["indicators", "--category", "itc"])
    assert res_list.exit_code == 0
    assert "ITC_PriceRisk" in res_list.stdout
    assert "ITC_BullMarketSupportBand" in res_list.stdout
    assert "ITC_NetLiquidity" in res_list.stdout
    assert "ITC_MasterCompositeRisk" in res_list.stdout

    rt_json = tmp_path / "risk_table.json"
    res_rt = runner.invoke(app, ["itc", "risk-table", "--bars", "220", "--json-out", str(rt_json)])
    assert res_rt.exit_code == 0
    assert rt_json.exists()
    assert len(json.loads(rt_json.read_text(encoding="utf-8"))) == 13

    dca_json = tmp_path / "dca.json"
    res_dca = runner.invoke(app, ["itc", "dca", "--bars", "300", "--causal", "--json-out", str(dca_json)])
    assert res_dca.exit_code == 0
    assert dca_json.exists()
    assert json.loads(dca_json.read_text(encoding="utf-8"))["causal_risk_mode"] is True

    res_exit = runner.invoke(app, ["itc", "exit-ladder", "--bars", "300", "--units", "1.5"])
    assert res_exit.exit_code == 0
    assert "Total Extracted" in res_exit.stdout

    mpt_json = tmp_path / "mpt.json"
    res_mpt = runner.invoke(app, ["itc", "mpt", "--bars", "240", "--json-out", str(mpt_json)])
    assert res_mpt.exit_code == 0
    assert mpt_json.exists()
    assert "Max Sharpe" in json.loads(mpt_json.read_text(encoding="utf-8"))["portfolios"]

    # Verify ITC multi-band indicator works inside 4-Quadrant Dashboard Bundle
    bundle_bmsb = build_dashboard_bundle(
        symbol="SYNTH:COUPLED_OU",
        provider="synthetic",
        timeframe="1D",
        bars=240,
        indicator_name="ITC_BullMarketSupportBand",
        n_surrogates=10,
        seed=42,
    )
    assert len(bundle_bmsb.fig_q1_ohlcv.data) >= 5  # OHLCV + mid + 20W SMA + 21W EMA + stationary
    assert bundle_bmsb.fig_q1_ohlcv.layout.yaxis.type == "log"
    assert len(bundle_bmsb.all_proofs) == 9  # 8 core + 1 active ITC indicator

    # Verify headless ITC Studio bundle + self-check
    studio = build_itc_studio_bundle(bundle_bmsb.dataset, allow_network=False, seed=42)
    assert len(studio.risk_table) == 13
    assert len(studio.fig_log_regression_rainbow.data) >= 10
    assert len(studio.fig_dca_comparison.data) == 4
    assert len(studio.fig_mpt_frontier.data) == 6

    check_summary = run_dashboard_self_check()
    assert check_summary["itc_spec_id"] == SPEC_ITC_ID
    assert check_summary["itc_indicators_registered"] == 35
    assert check_summary["itc_risk_table_assets"] == 13
    assert check_summary["itc_studio_verified"] is True
