"""QuantLab Typer + Rich Command-Line Interface."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from quantlab.dashboard.app import run_dashboard_self_check
from quantlab.data.itc_providers import hydrate_itc_inputs
from quantlab.data.loader import DataProvider, fetch_ohlcv
from quantlab.data.stationarity import find_min_ffd_d
from quantlab.indicators.registry import get_registry
from quantlab.itc.risk_table import build_multi_asset_risk_table
from quantlab.itc.strategies import (
    build_exit_strategy_ladder,
    build_mpt_dataset,
    run_dynamic_dca_backtest,
    run_mpt_optimization,
)
from quantlab.proofs.entropy import SurrogateMethod
from quantlab.proofs.stats_gate import (
    ProofSuiteResult,
    evaluate_multiple_indicators,
    run_proof_suite,
)
from quantlab.transpiler.pine_v6 import transpile_to_pine_v6

app = typer.Typer(
    name="quantlab",
    help="Information-Theoretic Technical Indicator Research CLI, Into The Cryptoverse Suite & Pine v6 Transpiler.",
    add_completion=False,
    no_args_is_help=True,
)
itc_app = typer.Typer(
    name="itc",
    help="Into The Cryptoverse (ITC) Multi-Asset Risk Table, Dynamic DCA, Exit Ladder & MPT Portfolio Tools.",
    add_completion=False,
    no_args_is_help=True,
)
app.add_typer(itc_app, name="itc")
console = Console()

VALID_CATEGORIES = (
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
)


def _badge(passed: bool) -> str:
    return "[bold green]PASS[/bold green]" if passed else "[bold red]FAIL[/bold red]"


@app.command("fetch")
def cmd_fetch(
    symbol: str = typer.Option("SYNTH:COUPLED_OU", "--symbol", "-s", help="Ticker or synthetic stochastic process"),
    provider: str = typer.Option("synthetic", "--provider", "-p", help="Data provider: synthetic | yfinance | ccxt"),
    timeframe: str = typer.Option("1D", "--timeframe", "-t", help="Bar timeframe (15m, 1h, 4h, 1D, 1W, 1M, 3M)"),
    bars: int = typer.Option(1000, "--bars", "-n", help="Number of historical PIT bars"),
    seed: int = typer.Option(42, "--seed", help="Random seed for deterministic synthetic processes"),
    fracdiff: bool = typer.Option(True, "--fracdiff/--no-fracdiff", help="Run FracDiff + ADF stationarity search"),
) -> None:
    """Fetch Point-in-Time (PIT) OHLCV market data, cache to Parquet, and verify stationarity."""
    prov: DataProvider = provider if provider in ("yfinance", "ccxt", "synthetic") else "synthetic"  # type: ignore[assignment]
    ds = fetch_ohlcv(symbol=symbol, provider=prov, timeframe=timeframe, bars=bars, seed=seed)

    table = Table(title=f"QuantLab PIT Dataset — {ds.symbol} ({ds.provider})", show_lines=True)
    table.add_column("Metric", style="cyan", no_wrap=True)
    table.add_column("Value", style="white")
    table.add_row("Symbol / Provider", f"{ds.symbol} ({ds.provider})")
    tf_bars_val = f"{ds.timeframe} / {ds.n_bars}"
    if ds.is_clamped and ds.requested_bars is not None:
        tf_bars_val += f" (clamped from {ds.requested_bars} requested)"
    if ds.resampled_from:
        tf_bars_val += f" [resampled from {ds.resampled_from}]"
    table.add_row("Timeframe / Bars", tf_bars_val)
    table.add_row("Start UTC", str(ds.df.index[0]))
    table.add_row("End UTC", str(ds.df.index[-1]))
    table.add_row("Close Range", f"[{ds.df['close'].min():.4f}, {ds.df['close'].max():.4f}]")
    table.add_row("Parquet Cache", str(ds.cache_path))

    if fracdiff:
        st_res = find_min_ffd_d(ds.log_close)
        table.add_row("Optimal FracDiff d*", f"{st_res.d_optimal:.4f} (window={len(st_res.weights)} bars)")
        table.add_row("ADF Stat / p-value", f"{st_res.adf_stat:.4f} / p={st_res.p_value:.4e}")
        table.add_row("Memory Correlation", f"{st_res.memory_correlation:.4f}")
        table.add_row("Stationarity Gate", _badge(st_res.passed))

    console.print(table)


@app.command("indicators")
def cmd_indicators(
    category: str = typer.Option(
        "all",
        "--category",
        "-c",
        help="Filter by category: all | baseline | physics | itc | itc_cycle | itc_cross_asset | itc_onchain | itc_macro | itc_social",
    ),
) -> None:
    """List all registered dual neuro-symbolic indicators and their SymPy AST expressions."""
    reg = get_registry()
    cat_filter = category.lower()
    if cat_filter not in VALID_CATEGORIES:
        raise typer.BadParameter(f"Category must be one of: {', '.join(VALID_CATEGORIES)}")

    specs = reg.list_all(category=cat_filter)  # type: ignore[arg-type]
    table = Table(title=f"QuantLab Neuro-Symbolic Indicator Registry ({len(specs)} indicators)", show_lines=True)
    table.add_column("Name", style="bold cyan", no_wrap=True)
    table.add_column("Category", style="magenta", no_wrap=True)
    table.add_column("Causal", justify="center")
    table.add_column("Overlay", justify="center")
    table.add_column("Default Params", style="yellow")
    table.add_column("Canonical SymPy AST", style="white")

    for spec in specs:
        ast_str = str(spec.symbolic_ast())
        rec_count = len(spec.state_recurrences())
        if rec_count > 0:
            ast_str += f" [+{rec_count} state recurrence(s)]"
        table.add_row(
            spec.name,
            spec.category,
            "[green]PIT[/green]" if spec.is_causal else "[yellow]Full[/yellow]",
            "Yes" if spec.overlay else "No",
            json.dumps(spec.default_params),
            ast_str,
        )
    console.print(table)


def _render_proof_results(results: list[ProofSuiteResult]) -> None:
    table = Table(title="QuantLab Information-Theoretic, Statistical & DSP Proof Scorecard", show_lines=True)
    table.add_column("Indicator", style="bold cyan", no_wrap=True)
    table.add_column("Cat", style="magenta")
    table.add_column("Stationarity\n(d* / ADF p)", justify="center")
    table.add_column("Transfer Entropy\n(TE / Surr p)", justify="center")
    table.add_column("Predictive IC\n(Max |IC| @ h)", justify="center")
    table.add_column("Regime W1", justify="right")
    table.add_column("Ortho VIF", justify="center")
    table.add_column("DSP Lag / Jerk", justify="center")
    table.add_column("Gate", justify="center")

    for r in results:
        st = r.stationarity
        en = r.entropy
        sg = r.stats_gate
        dp = r.dsp
        pareto_tag = "[bold cyan]PARETO[/bold cyan]" if dp.pareto_optimal else "[dim]DOM[/dim]"
        table.add_row(
            r.indicator_name,
            r.category,
            f"d*={st.d_optimal:.2f}\np={st.p_value:.3f} {_badge(st.passed)}",
            f"TE={en.symbolic_te:.4f}\np={en.p_value:.3f} {_badge(en.passed)}",
            f"|IC|={sg.max_abs_ic:.4f} (h={sg.best_horizon})\n{_badge(sg.ic_passed)}",
            f"{sg.wasserstein_regime_distance:.4f}",
            f"VIF={sg.vif_score:.2f}\n{_badge(sg.vif_passed)}",
            f"Lag={dp.mean_phase_lag_bars:.2f}b | J={dp.jerk_energy:.3f}\n{pareto_tag}",
            _badge(r.overall_passed),
        )
    console.print(table)


@app.command("evaluate")
def cmd_evaluate(
    indicator: str = typer.Option("all", "--indicator", "-i", help="Indicator name, 'all' (core), or 'itc'"),
    symbol: str = typer.Option("SYNTH:COUPLED_OU", "--symbol", "-s", help="Symbol or synthetic process"),
    provider: str = typer.Option("synthetic", "--provider", "-p", help="Data provider: synthetic | yfinance | ccxt"),
    timeframe: str = typer.Option("1D", "--timeframe", "-t", help="Timeframe (15m, 1h, 4h, 1D, 1W, 1M, 3M)"),
    bars: int = typer.Option(1000, "--bars", "-n", help="Number of historical bars"),
    surrogates: int = typer.Option(50, "--surrogates", "-m", help="Number of Monte Carlo surrogates"),
    surrogate_method: str = typer.Option("iaaft", "--surrogate-method", help="Null generator: iaaft | block_shuffle"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    json_out: Path | None = typer.Option(None, "--json-out", help="Optional path to export JSON scorecard"),
) -> None:
    """Run the Stationarity, Transfer Entropy Surrogate, Rank IC, VIF, and DSP Proof Suite."""
    prov: DataProvider = provider if provider in ("yfinance", "ccxt", "synthetic") else "synthetic"  # type: ignore[assignment]
    s_method: SurrogateMethod = "block_shuffle" if surrogate_method == "block_shuffle" else "iaaft"

    ds = fetch_ohlcv(symbol=symbol, provider=prov, timeframe=timeframe, bars=bars, seed=seed)
    reg = get_registry()

    if indicator.lower() == "all":
        specs = reg.list_core()
        results = evaluate_multiple_indicators(
            specs=specs,
            dataset=ds,
            n_surrogates=surrogates,
            surrogate_method=s_method,
            seed=seed,
        )
    elif indicator.lower() == "itc":
        specs = reg.list_all("itc")
        results = evaluate_multiple_indicators(
            specs=specs,
            dataset=ds,
            n_surrogates=surrogates,
            surrogate_method=s_method,
            seed=seed,
        )
    else:
        spec = reg.get(indicator)
        results = [
            run_proof_suite(
                spec=spec,
                dataset=ds,
                n_surrogates=surrogates,
                surrogate_method=s_method,
                seed=seed,
            )
        ]

    _render_proof_results(results)

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = [
            {
                "indicator": r.indicator_name,
                "category": r.category,
                "symbol": r.symbol,
                "timeframe": ds.timeframe,
                "bars": ds.n_bars,
                "overall_passed": r.overall_passed,
                "stationarity": {
                    "d_optimal": r.stationarity.d_optimal,
                    "adf_stat": r.stationarity.adf_stat,
                    "p_value": r.stationarity.p_value,
                    "memory_correlation": r.stationarity.memory_correlation,
                    "passed": r.stationarity.passed,
                },
                "entropy": {
                    "shannon_entropy": r.entropy.shannon_entropy,
                    "permutation_entropy": r.entropy.permutation_entropy,
                    "mutual_information": r.entropy.mutual_information,
                    "symbolic_te": r.entropy.symbolic_te,
                    "knn_te": r.entropy.knn_te,
                    "z_score": r.entropy.z_score,
                    "p_value": r.entropy.p_value,
                    "passed": r.entropy.passed,
                },
                "stats_gate": {
                    "max_abs_ic": r.stats_gate.max_abs_ic,
                    "best_horizon": r.stats_gate.best_horizon,
                    "wasserstein_regime_distance": r.stats_gate.wasserstein_regime_distance,
                    "vif_score": r.stats_gate.vif_score,
                    "passed": r.stats_gate.passed,
                },
                "dsp": {
                    "mean_phase_lag_bars": r.dsp.mean_phase_lag_bars,
                    "jerk_energy": r.dsp.jerk_energy,
                    "pareto_optimal": r.dsp.pareto_optimal,
                },
            }
            for r in results
        ]
        json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        console.print(f"[green]Saved JSON scorecard to {json_out}[/green]")


@app.command("prove")
def cmd_prove(
    indicator: str = typer.Option("all", "--indicator", "-i", help="Indicator name, 'all', or 'itc'"),
    symbol: str = typer.Option("SYNTH:COUPLED_OU", "--symbol", "-s", help="Symbol or synthetic process"),
    provider: str = typer.Option("synthetic", "--provider", "-p", help="Data provider"),
    timeframe: str = typer.Option("1D", "--timeframe", "-t", help="Timeframe (15m, 1h, 4h, 1D, 1W, 1M, 3M)"),
    bars: int = typer.Option(1000, "--bars", "-n", help="Number of historical bars"),
    surrogates: int = typer.Option(50, "--surrogates", "-m", help="Number of Monte Carlo surrogates"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
) -> None:
    """Alias for `quantlab evaluate`: run the mathematical proof suite."""
    cmd_evaluate(
        indicator=indicator,
        symbol=symbol,
        provider=provider,
        timeframe=timeframe,
        bars=bars,
        surrogates=surrogates,
        surrogate_method="iaaft",
        seed=seed,
        json_out=None,
    )


@app.command("transpile")
def cmd_transpile(
    indicator: str = typer.Option("KalmanFilter", "--indicator", "-i", help="Registered indicator name"),
    expr: str | None = typer.Option(None, "--expr", "-e", help="Custom SymPy formula string to transpile"),
    symbol: str = typer.Option("SYNTH:COUPLED_OU", "--symbol", "-s", help="Dataset for Research Card scorecard"),
    bars: int = typer.Option(600, "--bars", "-n", help="Number of bars for Research Card evaluation"),
    evaluate_card: bool = typer.Option(True, "--evaluate-card/--no-evaluate-card", help="Embed proof scorecard"),
    out_pine: Path | None = typer.Option(None, "--out-pine", help="Optional path to save .pine file"),
    out_card: Path | None = typer.Option(None, "--out-card", help="Optional path to save .md Research Card"),
) -> None:
    """Compile a registered indicator or custom SymPy AST to TradingView Pine Script v6 + Research Card."""
    reg = get_registry()
    if expr is not None and expr.strip():
        artifact = transpile_to_pine_v6(
            expr.strip(),
            name="CustomFormula",
            title="QuantLab Custom Symbolic Formula",
        )
    else:
        spec = reg.get(indicator)
        proof_res = None
        if evaluate_card:
            ds = fetch_ohlcv(symbol=symbol, provider="synthetic", bars=bars, seed=42)
            proof_res = run_proof_suite(spec=spec, dataset=ds, n_surrogates=25, seed=42)
        artifact = transpile_to_pine_v6(spec, proof_result=proof_res)

    console.print(Panel(artifact.pine_code, title=f"Pine Script v6 — {artifact.title}", border_style="cyan"))

    if out_pine is not None:
        out_pine.parent.mkdir(parents=True, exist_ok=True)
        out_pine.write_text(artifact.pine_code, encoding="utf-8")
        console.print(f"[green]Saved Pine Script v6 to {out_pine}[/green]")

    if out_card is not None:
        out_card.parent.mkdir(parents=True, exist_ok=True)
        out_card.write_text(artifact.research_card_md, encoding="utf-8")
        console.print(f"[green]Saved Markdown Research Card to {out_card}[/green]")


# ---------------------------------------------------------------------------
# ITC CLI Subcommand Group (`quantlab itc risk-table | dca | exit-ladder | mpt`)
# ---------------------------------------------------------------------------


@itc_app.command("risk-table")
def cmd_itc_risk_table(
    provider: str = typer.Option("synthetic", "--provider", "-p", help="Data provider: synthetic | yfinance"),
    timeframe: str = typer.Option("1D", "--timeframe", "-t", help="Timeframe (1D, 1W)"),
    bars: int = typer.Option(450, "--bars", "-n", help="History bars per asset"),
    live: bool = typer.Option(False, "--live/--offline", help="Enable live network requests when provider != synthetic"),
    seed: int = typer.Option(42, "--seed", help="Deterministic seed"),
    json_out: Path | None = typer.Option(None, "--json-out", help="Optional JSON output path"),
) -> None:
    """Display the 13-Asset Into The Cryptoverse Multi-Asset Risk Table."""
    prov: DataProvider = provider if provider in ("yfinance", "ccxt", "synthetic") else "synthetic"  # type: ignore[assignment]
    rows = build_multi_asset_risk_table(
        provider=prov,
        timeframe=timeframe,
        bars=bars,
        seed=seed,
        allow_network=live and prov != "synthetic",
    )

    table = Table(title="Into The Cryptoverse (ITC) Multi-Asset Risk Dashboard Table", show_lines=True)
    table.add_column("Symbol", style="bold cyan", no_wrap=True)
    table.add_column("Asset", style="white")
    table.add_column("Class", style="magenta")
    table.add_column("Price", justify="right")
    table.add_column("Risk (0-1)", justify="right", style="bold")
    table.add_column("STBR", justify="right")
    table.add_column("BMSB Status", justify="center")
    table.add_column("Mayer", justify="right")
    table.add_column("Zone", justify="center")

    for r in rows:
        r_style = "green" if r.price_risk < 0.35 else ("yellow" if r.price_risk < 0.70 else "red")
        table.add_row(
            r.symbol,
            r.label,
            r.asset_class,
            f"{r.price:,.4f}" if r.price < 10.0 else f"{r.price:,.2f}",
            f"[{r_style}]{r.price_risk:.3f}[/{r_style}]",
            f"{r.stbr:.3f}",
            r.bmsb_status,
            f"{r.mayer_multiple:.2f}",
            f"[{r_style}]{r.risk_zone}[/{r_style}]",
        )
    console.print(table)

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(
            json.dumps([r.__dict__ for r in rows], indent=2),
            encoding="utf-8",
        )
        console.print(f"[green]Saved Risk Table JSON to {json_out}[/green]")


@itc_app.command("dca")
def cmd_itc_dca(
    symbol: str = typer.Option("SYNTH:COUPLED_OU", "--symbol", "-s", help="Ticker or synthetic symbol"),
    provider: str = typer.Option("synthetic", "--provider", "-p", help="Data provider: synthetic | yfinance | ccxt"),
    timeframe: str = typer.Option("1D", "--timeframe", "-t", help="Timeframe"),
    bars: int = typer.Option(600, "--bars", "-n", help="History bars"),
    contribution: float = typer.Option(100.0, "--contribution", help="Periodic cash budget ($ USD)"),
    cadence_days: float = typer.Option(7.0, "--cadence-days", help="Contribution interval in calendar days"),
    fee_bps: float = typer.Option(10.0, "--fee-bps", help="Trading fee in basis points"),
    slippage_bps: float = typer.Option(5.0, "--slippage-bps", help="Execution slippage in basis points"),
    causal: bool = typer.Option(False, "--causal/--full-sample", help="Use strict causal walk-forward risk (no lookahead)"),
    seed: int = typer.Option(42, "--seed", help="Deterministic seed"),
    json_out: Path | None = typer.Option(None, "--json-out", help="Optional JSON output path"),
) -> None:
    """Run the ITC Dynamic Risk-Based DCA Backtester vs. Regular DCA & Lump-Sum."""
    prov: DataProvider = provider if provider in ("yfinance", "ccxt", "synthetic") else "synthetic"  # type: ignore[assignment]
    ds = fetch_ohlcv(symbol=symbol, provider=prov, timeframe=timeframe, bars=bars, seed=seed)
    inputs, _ = hydrate_itc_inputs(ds, allow_network=(prov != "synthetic"))
    res = run_dynamic_dca_backtest(
        inputs,
        base_contribution=contribution,
        cadence_days=cadence_days,
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
        causal_risk_mode=causal,
    )

    if res.lookahead_warning:
        console.print(Panel(res.lookahead_warning, title="Backtest Causality Notice", border_style="yellow"))

    table = Table(title=f"ITC Dynamic DCA Comparison — {res.symbol} ({res.timeframe})", show_lines=True)
    table.add_column("Strategy", style="bold cyan")
    table.add_column("Contributed ($)", justify="right")
    table.add_column("Final Equity ($)", justify="right")
    table.add_column("Total Return", justify="right")
    table.add_column("CAGR", justify="right")
    table.add_column("Max DD", justify="right")
    table.add_column("Sharpe", justify="right")
    table.add_column("Buys / Sells", justify="center")

    for strat in (res.dynamic_dca, res.regular_dca, res.lump_sum):
        table.add_row(
            strat.name,
            f"${strat.total_contributed:,.2f}",
            f"${strat.final_value:,.2f}",
            f"{strat.total_return_pct:+.2f}%",
            f"{strat.cagr_pct:+.2f}%",
            f"{strat.max_drawdown_pct:.2f}%",
            f"{strat.sharpe_ratio:.2f}",
            f"{strat.buy_count} / {strat.sell_count}",
        )
    console.print(table)

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "symbol": res.symbol,
            "timeframe": res.timeframe,
            "causal_risk_mode": res.causal_risk_mode,
            "lookahead_warning": res.lookahead_warning,
            "strategies": {
                k: {
                    "total_contributed": s.total_contributed,
                    "final_value": s.final_value,
                    "total_return_pct": s.total_return_pct,
                    "cagr_pct": s.cagr_pct,
                    "max_drawdown_pct": s.max_drawdown_pct,
                    "sharpe_ratio": s.sharpe_ratio,
                    "buy_count": s.buy_count,
                    "sell_count": s.sell_count,
                }
                for k, s in (
                    ("dynamic_dca", res.dynamic_dca),
                    ("regular_dca", res.regular_dca),
                    ("lump_sum", res.lump_sum),
                )
            },
        }
        json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        console.print(f"[green]Saved DCA Backtest JSON to {json_out}[/green]")


@itc_app.command("exit-ladder")
def cmd_itc_exit_ladder(
    symbol: str = typer.Option("SYNTH:COUPLED_OU", "--symbol", "-s", help="Ticker or synthetic symbol"),
    provider: str = typer.Option("synthetic", "--provider", "-p", help="Data provider"),
    timeframe: str = typer.Option("1D", "--timeframe", "-t", help="Timeframe"),
    bars: int = typer.Option(600, "--bars", "-n", help="History bars"),
    units: float = typer.Option(1.0, "--units", help="Current holdings in asset units"),
    fee_bps: float = typer.Option(10.0, "--fee-bps", help="Trading fee in basis points"),
    seed: int = typer.Option(42, "--seed", help="Deterministic seed"),
) -> None:
    """Compute a staggered ITC Exit Strategy Ladder across 0.1 risk tiers."""
    prov: DataProvider = provider if provider in ("yfinance", "ccxt", "synthetic") else "synthetic"  # type: ignore[assignment]
    ds = fetch_ohlcv(symbol=symbol, provider=prov, timeframe=timeframe, bars=bars, seed=seed)
    inputs, _ = hydrate_itc_inputs(ds, allow_network=False)
    ladder = build_exit_strategy_ladder(inputs, initial_units=units, fee_bps=fee_bps)

    table = Table(
        title=f"ITC Exit Strategy Ladder — {ladder.symbol} (Spot: ${ladder.current_price:,.2f} | Risk: {ladder.current_risk:.3f})",
        show_lines=True,
    )
    table.add_column("Risk Band", style="cyan")
    table.add_column("Target Risk", justify="right")
    table.add_column("Projected Price ($)", justify="right")
    table.add_column("Sell %", justify="right")
    table.add_column("Units Sold", justify="right")
    table.add_column("Net Proceeds ($)", justify="right")
    table.add_column("Cumulative ($)", justify="right", style="green")
    table.add_column("Remaining Units", justify="right")

    for t in ladder.tiers:
        table.add_row(
            t.band_label,
            f"{t.target_risk:.2f}",
            f"${t.projected_price:,.2f}",
            f"{t.sell_pct_of_initial:.1f}%",
            f"{t.units_sold:.4f}",
            f"${t.net_proceeds:,.2f}",
            f"${t.cumulative_proceeds:,.2f}",
            f"{t.remaining_units:.4f}",
        )
    console.print(table)
    console.print(
        f"[bold]Total Extracted:[/bold] ${ladder.total_extracted_usd:,.2f} (Avg Exit: ${ladder.avg_exit_price:,.2f}) | "
        f"[bold]Moonbag:[/bold] {ladder.remaining_moonbag_units:.4f} units (${ladder.remaining_moonbag_value_at_peak:,.2f} at peak)"
    )


@itc_app.command("mpt")
def cmd_itc_mpt(
    symbols: str = typer.Option("BTC-USD,ETH-USD,SOL-USD,ADA-USD,LINK-USD", "--symbols", help="Comma-separated symbols"),
    provider: str = typer.Option("synthetic", "--provider", "-p", help="Data provider: synthetic | yfinance"),
    timeframe: str = typer.Option("1D", "--timeframe", "-t", help="Timeframe"),
    bars: int = typer.Option(400, "--bars", "-n", help="History bars"),
    rf: float = typer.Option(0.04, "--rf", help="Annual risk-free rate"),
    max_weight: float = typer.Option(0.65, "--max-weight", help="Maximum single-asset weight"),
    live: bool = typer.Option(False, "--live/--offline", help="Enable live fetches"),
    seed: int = typer.Option(42, "--seed", help="Deterministic seed"),
    json_out: Path | None = typer.Option(None, "--json-out", help="Optional JSON output path"),
) -> None:
    """Run Modern Portfolio Theory (MPT) Optimization & ITC Portfolio Weighted Risk."""
    prov: DataProvider = provider if provider in ("yfinance", "ccxt", "synthetic") else "synthetic"  # type: ignore[assignment]
    sym_list = [s.strip() for s in symbols.split(",") if s.strip()]
    ret_map, r_map, mc_map, bpy = build_mpt_dataset(
        symbols=sym_list,
        provider=prov,
        timeframe=timeframe,
        bars=bars,
        seed=seed,
        allow_network=live and prov != "synthetic",
    )
    mpt = run_mpt_optimization(
        asset_returns=ret_map,
        asset_risks=r_map,
        market_caps=mc_map,
        bars_per_year=bpy,
        risk_free_rate=rf,
        max_weight=max_weight,
        seed=seed,
    )

    table = Table(title="ITC Modern Portfolio Theory (MPT) & Weighted Risk Allocations", show_lines=True)
    table.add_column("Portfolio", style="bold cyan")
    table.add_column("Exp Return", justify="right")
    table.add_column("Annual Vol", justify="right")
    table.add_column("Sharpe", justify="right")
    table.add_column("Weighted Risk", justify="right", style="yellow")
    table.add_column("Top Weights", style="white")

    for alloc in (mpt.max_sharpe, mpt.min_volatility, mpt.risk_parity, mpt.market_cap_weighted):
        w_str = ", ".join(
            f"{k}:{v * 100.0:.1f}%"
            for k, v in sorted(alloc.weights.items(), key=lambda kv: kv[1], reverse=True)
        )
        table.add_row(
            alloc.name,
            f"{alloc.expected_annual_return_pct:+.2f}%",
            f"{alloc.annual_volatility_pct:.2f}%",
            f"{alloc.sharpe_ratio:.3f}",
            f"{alloc.weighted_risk:.3f}",
            w_str,
        )
    console.print(table)

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "symbols": list(mpt.symbols),
            "asset_risks": mpt.asset_risks,
            "portfolios": {
                p.name: {
                    "weights": p.weights,
                    "expected_annual_return_pct": p.expected_annual_return_pct,
                    "annual_volatility_pct": p.annual_volatility_pct,
                    "sharpe_ratio": p.sharpe_ratio,
                    "weighted_risk": p.weighted_risk,
                }
                for p in (mpt.max_sharpe, mpt.min_volatility, mpt.risk_parity, mpt.market_cap_weighted)
            },
        }
        json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        console.print(f"[green]Saved MPT JSON to {json_out}[/green]")


@app.command("dashboard")
def cmd_dashboard(
    port: int = typer.Option(8501, "--port", help="Local port for Streamlit dashboard"),
    headless: bool = typer.Option(False, "--headless/--no-headless", help="Run Streamlit in headless server mode"),
    check: bool = typer.Option(False, "--check", help="Validate all 4 dashboard quadrants and ITC Studio in headless check mode"),
) -> None:
    """Launch the Unified 4-Quadrant Diagnostic & Into The Cryptoverse Studio Dashboard (`streamlit`)."""
    if check:
        summary = run_dashboard_self_check()
        console.print(
            Panel(
                json.dumps(summary, indent=2),
                title="QuantLab 4-Quadrant + ITC Studio Self-Check Passed",
                border_style="green",
            )
        )
        return

    app_path = Path(__file__).resolve().parent / "dashboard" / "app.py"
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.port",
        str(port),
        "--theme.base",
        "dark",
    ]
    if headless:
        cmd.extend(["--server.headless", "true"])
    console.print(f"[bold cyan]Launching QuantLab + ITC Studio Dashboard on http://localhost:{port} ...[/bold cyan]")
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    app()
