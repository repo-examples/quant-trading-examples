"""Into The Cryptoverse (ITC) 5-Tab Interactive Studio Dashboard & Plotly Chart Builders."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from quantlab.dashboard.chart_help import ChartHelpEntry
from quantlab.data.itc_providers import ITC_WATCHLIST, hydrate_itc_inputs
from quantlab.data.loader import DataProvider, OHLCVDataset
from quantlab.indicators.registry import OHLCVInputs, get_registry
from quantlab.itc.risk_table import RiskTableRow, build_multi_asset_risk_table
from quantlab.itc.strategies import (
    DEFAULT_DCA_BUY_MULTIPLIERS,
    DEFAULT_DCA_SELL_FRACTIONS,
    DCABacktestComparison,
    ExitLadderResult,
    MPTOptimizationResult,
    build_exit_strategy_ladder,
    build_mpt_dataset,
    run_dynamic_dca_backtest,
    run_mpt_optimization,
)

SPEC_ITC_ID = "SPEC-ITC-SUITE-05"

DARK_BG = "#0E1117"
PANEL_BG = "#111827"
GRID_COLOR = "#1E222D"
CYAN = "#00F5D4"
MAGENTA = "#FF2E93"
AMBER = "#F59E0B"
EMERALD = "#10B981"
BLUE = "#3B82F6"
RED = "#EF4444"
PURPLE = "#A855F7"
SLATE = "#94A3B8"

RAINBOW_COLORS: tuple[str, ...] = (
    "#1D4ED8",  # Band 0 - Floor
    "#2563EB",  # Band 1
    "#0EA5E9",  # Band 2
    "#10B981",  # Band 3
    "#84CC16",  # Band 4 - Fair Value
    "#EAB308",  # Band 5
    "#F59E0B",  # Band 6
    "#F97316",  # Band 7
    "#EF4444",  # Band 8 - Bubble Ceiling
)

ITC_CHART_HELP_REGISTRY: dict[str, ChartHelpEntry] = {
    "ITC-RISK": ChartHelpEntry(
        chart_id="ITC-RISK",
        header_title="ITC Risk-Colored Log Price & 0-1 Price Risk Metric",
        what_it_is=(
            "Maps asset log-price color-coded by the composite 0.0-1.0 ITC Price Risk Metric "
            "(Non-Bubble Log Regression 50% + Diminishing-Returns 20W/50W/200W MA Extensions 35% + Vol Momentum 15%)."
        ),
        axes_and_visuals=(
            "Top panel: Logarithmic price markers colored blue (0.0 deep value) through emerald/amber to red (1.0 bubble). "
            "Bottom panel: Continuous 0-1 Risk oscillator with 0.2, 0.5, and 0.8 allocation bands."
        ),
        how_to_interpret=(
            "Risk < 0.30 historically marks deep accumulation zones; Risk > 0.75 signals macro cycle overheating "
            "where staggered take-profit tranches reduce tail drawdown."
        ),
    ),
    "ITC-LOGREG": ChartHelpEntry(
        chart_id="ITC-LOGREG",
        header_title="Non-Bubble Logarithmic Regression Rainbow (Cowen Corridor)",
        what_it_is=(
            "Iteratively down-weights euphoric bubble spikes when fitting ln(P) = a·ln(t) + b, projecting 9 "
            "diminishing-returns valuation bands from capitulation floor to cycle ceiling."
        ),
        axes_and_visuals=(
            "Logarithmic price line overlaid on 9 rainbow corridor curves (Blue = Band 0 floor, Lime = Fair Value, Red = Band 8 ceiling)."
        ),
        how_to_interpret=(
            "Prices below the Fair Value midline denote structural undervaluation; diminishing returns imply successive peaks "
            "reach lower multiples above Fair Value over time."
        ),
    ),
    "ITC-BMSB": ChartHelpEntry(
        chart_id="ITC-BMSB",
        header_title="Bull Market Support Band, 200W SMA & Pi Cycle Suite",
        what_it_is=(
            "Combines the 20W SMA / 21W EMA Bull Market Support Band ribbon, 200W SMA floor, Pi Cycle Top/Bottom "
            "moving averages, and Mayer Multiple oscillator."
        ),
        axes_and_visuals=(
            "Top panel: Log price with filled green/red BMSB ribbon and 200W SMA. Bottom panel: Mayer Multiple with 0.8 and 2.4 thresholds."
        ),
        how_to_interpret=(
            "Sustained closes above the BMSB confirm a macro bull regime; repeated rejections beneath the BMSB confirm a bear market."
        ),
    ),
    "ITC-ONCHAIN": ChartHelpEntry(
        chart_id="ITC-ONCHAIN",
        header_title="ITC On-Chain Fundamental Risk Suite",
        what_it_is=(
            "Aggregates MVRV Z-Score, Puell Multiple, Hash Ribbons, NUPL, NVT Signal, and Terminal Price into a "
            "re-normalized 0-1 Composite On-Chain Risk metric."
        ),
        axes_and_visuals=(
            "Three synced panels showing Composite On-Chain Risk (0-1), MVRV Z-Score & NUPL, and Puell Multiple + Hash Ribbons spread."
        ),
        how_to_interpret=(
            "Confluence of Composite On-Chain Risk < 0.25, Puell < 0.5, and Hash Ribbon recovery signals historically marks cycle lows."
        ),
    ),
    "ITC-MACRO": ChartHelpEntry(
        chart_id="ITC-MACRO",
        header_title="ITC Pro Macroeconomic & Liquidity Suite (FRED)",
        what_it_is=(
            "Tracks US Fed Net Liquidity (WALCL - TGA - ONRRP), M2 YoY % growth, 10Y-2Y/10Y-3M yield curve spreads, "
            "Sahm Rule recession indicator, NFCI, and Composite Macro Stress Risk."
        ),
        axes_and_visuals=(
            "Four synced panels covering Net Liquidity ($T) & M2 YoY (%), Yield Curves (%), Sahm Rule & Fed Funds (%), and NFCI / Macro Risk."
        ),
        how_to_interpret=(
            "Expanding Net Liquidity & rising M2 YoY act as macro tailwinds; yield-curve un-inversion paired with Sahm Rule >= 0.50 warns of recessionary risk-off."
        ),
    ),
    "ITC-DCA": ChartHelpEntry(
        chart_id="ITC-DCA",
        header_title="Dynamic Risk-Based DCA vs. Regular DCA & Lump-Sum",
        what_it_is=(
            "Simulates deploying periodic capital across 10 risk deciles (buying heavier at low risk, holding cash in mid-risk, "
            "and scaling out at high risk) versus Equal-Amount Regular DCA and Lump-Sum Buy-and-Hold."
        ),
        axes_and_visuals=(
            "Top panel: Portfolio Equity Curves ($ USD) with fees & slippage applied. Bottom panel: Dynamic DCA Cash Reserve & 0-1 Risk."
        ),
        how_to_interpret=(
            "Compare full-sample visual risk against the Strict Causal Walk-Forward toggle to validate whether risk-based scaling outperforms without lookahead."
        ),
    ),
    "ITC-MPT": ChartHelpEntry(
        chart_id="ITC-MPT",
        header_title="Modern Portfolio Theory (MPT) Efficient Frontier & Weighted Risk",
        what_it_is=(
            "Solves convex Max Sharpe, Min Volatility, Risk Parity, and Market-Cap Weighted portfolios across the ITC watchlist, "
            "scoring every allocation by ITC Portfolio Weighted Risk."
        ),
        axes_and_visuals=(
            "X-axis: Annualized Volatility (%). Y-axis: Expected Annualized Return (%). Monte Carlo cloud colored by Portfolio Weighted Risk (0-1)."
        ),
        how_to_interpret=(
            "Aim for portfolios along the upper-left Efficient Frontier that simultaneously keep Portfolio Weighted Risk below your cycle risk budget."
        ),
    ),
}


@dataclass(frozen=True)
class ITCStudioBundle:
    """Precomputed figures, tables, and strategy results for the 5-Tab ITC Studio."""

    symbol: str
    timeframe: str
    risk_table: list[RiskTableRow]
    dca_comparison: DCABacktestComparison
    exit_ladder: ExitLadderResult
    mpt_result: MPTOptimizationResult
    feed_provenance: dict[str, str]
    fig_risk_colored_price: go.Figure
    fig_log_regression_rainbow: go.Figure
    fig_bmsb_and_cycle: go.Figure
    fig_onchain_suite: go.Figure
    fig_macro_liquidity: go.Figure
    fig_social_master_risk: go.Figure
    fig_dca_comparison: go.Figure
    fig_mpt_frontier: go.Figure


def _style_itc_fig(fig: go.Figure, height: int = 440) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=DARK_BG,
        plot_bgcolor=PANEL_BG,
        height=height,
        margin={"l": 46, "r": 24, "t": 54, "b": 38},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0.0},
        font={"color": "#E2E8F0", "size": 12},
    )
    fig.update_xaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    fig.update_yaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    return fig


def build_risk_colored_price_figure(dataset: OHLCVDataset, inputs: OHLCVInputs) -> go.Figure:
    """Build signature ITC Log-Price scatter color-coded by 0-1 Price Risk + Risk oscillator panel."""
    reg = get_registry()
    risk_bands = reg.get("ITC_PriceRisk").evaluate_bands(inputs)
    stbr = reg.get("ITC_ShortTermBubbleRisk").evaluate(inputs)
    risk = risk_bands["risk_score"]
    fv = risk_bands["fair_value"]
    close = inputs.close
    idx = dataset.df.index

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        row_heights=[0.66, 0.34],
        subplot_titles=(
            f"{dataset.symbol} Log Price Color-Coded by ITC Risk (Latest Risk: {risk[-1]:.3f})",
            "ITC Composite Price Risk (0-1) vs Short-Term Bubble Risk (STBR)",
        ),
    )
    fig.add_trace(
        go.Scatter(
            x=idx,
            y=fv,
            mode="lines",
            name="Log-Reg Fair Value",
            line={"color": SLATE, "width": 1.4, "dash": "dash"},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=idx,
            y=close,
            mode="markers+lines",
            name="Price (Risk Colored)",
            line={"color": "rgba(148,163,184,0.28)", "width": 1},
            marker={
                "size": 5,
                "color": risk,
                "colorscale": "Turbo",
                "cmin": 0.0,
                "cmax": 1.0,
                "colorbar": {"title": "Risk", "len": 0.55, "y": 0.72, "thickness": 12},
            },
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=idx,
            y=risk,
            mode="lines",
            name="Price Risk (0-1)",
            line={"color": CYAN, "width": 2.0},
            fill="tozeroy",
            fillcolor="rgba(0, 245, 212, 0.10)",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=idx,
            y=stbr,
            mode="lines",
            name="Short-Term Bubble Risk",
            line={"color": MAGENTA, "width": 1.4, "dash": "dot"},
        ),
        row=2,
        col=1,
    )
    for lvl, clr in ((0.2, EMERALD), (0.5, SLATE), (0.8, RED)):
        fig.add_hline(y=lvl, line_dash="dash", line_color=clr, opacity=0.55, row=2, col=1)

    fig.update_yaxes(type="log", title_text="Price (Log)", row=1, col=1)
    fig.update_yaxes(range=[-0.02, 1.04], title_text="Risk (0-1)", row=2, col=1)
    return _style_itc_fig(fig, height=520)


def build_log_regression_rainbow_figure(dataset: OHLCVDataset, inputs: OHLCVInputs) -> go.Figure:
    """Build 9-band Non-Bubble Logarithmic Regression Rainbow (Cowen Corridor)."""
    reg = get_registry()
    bands = reg.get("ITC_LogRegressionBands").evaluate_bands(inputs)
    idx = dataset.df.index

    fig = go.Figure()
    for i in range(9):
        key = f"band_{i}"
        if key in bands:
            fig.add_trace(
                go.Scatter(
                    x=idx,
                    y=bands[key],
                    mode="lines",
                    name=f"Band {i}" if i in (0, 4, 8) else f"Band {i}",
                    line={"color": RAINBOW_COLORS[i], "width": 2.0 if i in (0, 4, 8) else 1.2},
                    fill="tonexty" if i > 0 else None,
                    fillcolor="rgba(59, 130, 246, 0.05)" if i < 4 else "rgba(239, 68, 68, 0.05)",
                    showlegend=(i in (0, 2, 4, 6, 8)),
                )
            )
    fig.add_trace(
        go.Scatter(
            x=idx,
            y=inputs.close,
            mode="lines",
            name=f"{dataset.symbol} Close",
            line={"color": "#F8FAFC", "width": 2.0},
        )
    )
    fig.update_yaxes(type="log", title_text="Price (Log Scale)")
    return _style_itc_fig(fig, height=450)


def build_bmsb_and_cycle_figure(dataset: OHLCVDataset, inputs: OHLCVInputs) -> go.Figure:
    """Build Bull Market Support Band (20W/21W Ribbon) + 200W SMA + Pi Cycle + Mayer Multiple."""
    reg = get_registry()
    bmsb = reg.get("ITC_BullMarketSupportBand").evaluate_bands(inputs)
    w200 = reg.get("ITC_200WMA_Heatmap").evaluate_bands(inputs)
    pi_top = reg.get("ITC_PiCycleTop").evaluate_bands(inputs)
    mayer = reg.get("ITC_MayerMultiple").evaluate_bands(inputs)
    idx = dataset.df.index

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.65, 0.35],
        subplot_titles=(
            "Bull Market Support Band (20W SMA / 21W EMA), 200W SMA & Pi Cycle Top",
            "Mayer Multiple (Close / 200D SMA) & Canonical 0.8 / 2.4 Zones",
        ),
    )
    fig.add_trace(
        go.Scatter(x=idx, y=inputs.close, mode="lines", name="Close", line={"color": "#F8FAFC", "width": 1.8}),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=idx, y=bmsb["sma_20w"], mode="lines", name="20W SMA", line={"color": RED, "width": 1.6}),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=idx,
            y=bmsb["ema_21w"],
            mode="lines",
            name="21W EMA",
            line={"color": EMERALD, "width": 1.6},
            fill="tonexty",
            fillcolor="rgba(16, 185, 129, 0.20)",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=idx,
            y=w200["sma_200w"],
            mode="lines",
            name="200W SMA",
            line={"color": PURPLE, "width": 2.0, "dash": "dash"},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=idx,
            y=pi_top["sma_350d_x2"],
            mode="lines",
            name="2x 350D SMA (Pi Top)",
            line={"color": AMBER, "width": 1.3, "dash": "dot"},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=idx,
            y=mayer["mayer_multiple"],
            mode="lines",
            name="Mayer Multiple",
            line={"color": CYAN, "width": 1.8},
        ),
        row=2,
        col=1,
    )
    fig.add_hline(y=0.8, line_dash="dash", line_color=EMERALD, row=2, col=1)
    fig.add_hline(y=1.0, line_dash="dot", line_color=SLATE, row=2, col=1)
    fig.add_hline(y=2.4, line_dash="dash", line_color=RED, row=2, col=1)
    fig.update_yaxes(type="log", title_text="Price (Log)", row=1, col=1)
    fig.update_yaxes(title_text="Mayer Ratio", row=2, col=1)
    return _style_itc_fig(fig, height=500)


def build_onchain_suite_figure(dataset: OHLCVDataset, inputs: OHLCVInputs) -> go.Figure:
    """Build 3-panel ITC On-Chain Suite (Composite Risk, MVRV Z-Score & NUPL, Puell & Hash Ribbons)."""
    reg = get_registry()
    comp = reg.get("ITC_CompositeOnChainRisk").evaluate_bands(inputs)
    mvrv = reg.get("ITC_MVRV_ZScore").evaluate_bands(inputs)
    puell = reg.get("ITC_PuellMultiple").evaluate_bands(inputs)
    hr = reg.get("ITC_HashRibbons").evaluate_bands(inputs)
    nupl = reg.get("ITC_NUPL_SupplyProfit").evaluate_bands(inputs)
    idx = dataset.df.index

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        subplot_titles=(
            f"Composite On-Chain Risk (0-1) — Latest: {comp['onchain_risk'][-1]:.3f}",
            "MVRV Z-Score & Net Unrealized Profit/Loss (NUPL)",
            "Puell Multiple & Hash Ribbons 30D/60D Spread (%)",
        ),
    )
    fig.add_trace(
        go.Scatter(
            x=idx,
            y=comp["onchain_risk"],
            mode="lines",
            name="On-Chain Risk (0-1)",
            line={"color": CYAN, "width": 2.0},
            fill="tozeroy",
            fillcolor="rgba(0, 245, 212, 0.10)",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=idx, y=mvrv["mvrv_zscore"], mode="lines", name="MVRV Z-Score", line={"color": AMBER, "width": 1.8}),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=idx, y=nupl["nupl"], mode="lines", name="NUPL", line={"color": EMERALD, "width": 1.5, "dash": "dash"}),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=idx, y=puell["puell_multiple"], mode="lines", name="Puell Multiple", line={"color": MAGENTA, "width": 1.8}),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=idx,
            y=hr["hash_spread_pct"],
            mode="lines",
            name="Hash Ribbon Spread %",
            line={"color": BLUE, "width": 1.3, "dash": "dot"},
        ),
        row=3,
        col=1,
    )
    fig.update_yaxes(range=[-0.02, 1.04], row=1, col=1)
    return _style_itc_fig(fig, height=580)


def build_macro_liquidity_figure(dataset: OHLCVDataset, inputs: OHLCVInputs) -> go.Figure:
    """Build 3-panel ITC Pro FRED Macroeconomic & Liquidity Suite."""
    reg = get_registry()
    liq = reg.get("ITC_NetLiquidity").evaluate_bands(inputs)
    m2 = reg.get("ITC_M2MoneySupply").evaluate_bands(inputs)
    yc = reg.get("ITC_YieldCurveSpreads").evaluate_bands(inputs)
    sahm = reg.get("ITC_FedFundsSahmRule").evaluate_bands(inputs)
    macro_val = reg.get("ITC_MacroEquityValuation").evaluate_bands(inputs)
    idx = dataset.df.index

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        subplot_titles=(
            "Fed Net Liquidity ($T) & US M2 YoY % Growth",
            "Treasury Yield Curves (10Y-2Y & 10Y-3M) — Inversion Regime",
            "Sahm Rule Recession Signal, Fed Funds Rate (%) & Macro Risk (0-1)",
        ),
    )
    fig.add_trace(
        go.Scatter(x=idx, y=liq["net_liquidity_tril"], mode="lines", name="Net Liquidity ($T)", line={"color": CYAN, "width": 2.0}),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=idx, y=m2["m2_yoy_pct"], mode="lines", name="M2 YoY (%)", line={"color": EMERALD, "width": 1.5, "dash": "dash"}),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=idx, y=yc["spread_10y_2y"], mode="lines", name="10Y-2Y Spread", line={"color": AMBER, "width": 1.8}),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=idx, y=yc["spread_10y_3m"], mode="lines", name="10Y-3M Spread", line={"color": MAGENTA, "width": 1.4, "dash": "dot"}),
        row=2,
        col=1,
    )
    fig.add_hline(y=0.0, line_dash="dash", line_color=RED, row=2, col=1)
    fig.add_trace(
        go.Scatter(x=idx, y=sahm["sahm_rule"], mode="lines", name="Sahm Rule (pp)", line={"color": RED, "width": 1.8}),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=idx, y=macro_val["macro_risk"], mode="lines", name="Macro Risk (0-1)", line={"color": PURPLE, "width": 1.6}),
        row=3,
        col=1,
    )
    fig.add_hline(y=0.50, line_dash="dash", line_color=AMBER, row=3, col=1)
    return _style_itc_fig(fig, height=580)


def build_social_master_risk_figure(dataset: OHLCVDataset, inputs: OHLCVInputs) -> go.Figure:
    """Build 4-Pillar ITC Master Composite Risk vs Price, On-Chain, Social & Macro Risk pillars."""
    reg = get_registry()
    master = reg.get("ITC_MasterCompositeRisk").evaluate_bands(inputs)
    idx = dataset.df.index

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=idx,
            y=master["master_risk"],
            mode="lines",
            name="Master Composite Risk",
            line={"color": "#F8FAFC", "width": 2.4},
        )
    )
    fig.add_trace(
        go.Scatter(x=idx, y=master["price_risk"], mode="lines", name="Price Risk (45%)", line={"color": CYAN, "width": 1.4})
    )
    fig.add_trace(
        go.Scatter(x=idx, y=master["onchain_risk"], mode="lines", name="On-Chain Risk (25%)", line={"color": AMBER, "width": 1.3, "dash": "dash"})
    )
    fig.add_trace(
        go.Scatter(x=idx, y=master["social_risk"], mode="lines", name="Social Risk (15%)", line={"color": MAGENTA, "width": 1.3, "dash": "dot"})
    )
    fig.add_trace(
        go.Scatter(x=idx, y=master["macro_risk"], mode="lines", name="Macro Risk (15%)", line={"color": PURPLE, "width": 1.3, "dash": "dashdot"})
    )
    fig.update_yaxes(range=[-0.02, 1.04], title_text="Risk Score (0.0 - 1.0)")
    return _style_itc_fig(fig, height=390)


def build_dca_comparison_figure(dataset: OHLCVDataset, dca: DCABacktestComparison) -> go.Figure:
    """Build Dynamic Risk-Based DCA vs Regular DCA vs Lump-Sum equity curves + Cash Reserve."""
    idx = dataset.df.index
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.66, 0.34],
        subplot_titles=(
            "Portfolio Total Equity ($ USD): Dynamic Risk-DCA vs Regular DCA vs Lump-Sum",
            "Dynamic DCA Unspent Cash Reserve ($) & Risk Regime",
        ),
    )
    fig.add_trace(
        go.Scatter(
            x=idx,
            y=dca.dynamic_dca.equity_curve,
            mode="lines",
            name=f"Dynamic DCA ({dca.dynamic_dca.total_return_pct:+.1f}%)",
            line={"color": CYAN, "width": 2.2},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=idx,
            y=dca.regular_dca.equity_curve,
            mode="lines",
            name=f"Regular DCA ({dca.regular_dca.total_return_pct:+.1f}%)",
            line={"color": AMBER, "width": 1.8, "dash": "dash"},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=idx,
            y=dca.lump_sum.equity_curve,
            mode="lines",
            name=f"Lump-Sum ({dca.lump_sum.total_return_pct:+.1f}%)",
            line={"color": SLATE, "width": 1.4, "dash": "dot"},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=idx,
            y=dca.dynamic_dca.cash_curve,
            mode="lines",
            name="Dynamic DCA Cash Reserve ($)",
            line={"color": EMERALD, "width": 1.8},
            fill="tozeroy",
            fillcolor="rgba(16, 185, 129, 0.14)",
        ),
        row=2,
        col=1,
    )
    fig.update_yaxes(title_text="Equity ($)", row=1, col=1)
    fig.update_yaxes(title_text="Cash ($)", row=2, col=1)
    return _style_itc_fig(fig, height=490)


def build_mpt_frontier_figure(mpt: MPTOptimizationResult) -> go.Figure:
    """Build Modern Portfolio Theory Efficient Frontier colored by ITC Portfolio Weighted Risk."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=mpt.mc_vols_pct,
            y=mpt.mc_returns_pct,
            mode="markers",
            name="Random Portfolios",
            marker={
                "size": 6,
                "color": mpt.mc_weighted_risks,
                "colorscale": "Turbo",
                "cmin": 0.0,
                "cmax": 1.0,
                "opacity": 0.65,
                "colorbar": {"title": "Weighted Risk", "thickness": 12},
            },
        )
    )
    fig.add_trace(
        go.Scatter(
            x=mpt.frontier_vols_pct,
            y=mpt.frontier_returns_pct,
            mode="lines",
            name="Efficient Frontier",
            line={"color": "#F8FAFC", "width": 2.4},
        )
    )
    for alloc, color, sym in (
        (mpt.max_sharpe, CYAN, "star"),
        (mpt.min_volatility, EMERALD, "diamond"),
        (mpt.risk_parity, AMBER, "triangle-up"),
        (mpt.market_cap_weighted, MAGENTA, "square"),
    ):
        fig.add_trace(
            go.Scatter(
                x=[alloc.annual_volatility_pct],
                y=[alloc.expected_annual_return_pct],
                mode="markers+text",
                text=[f"{alloc.name} (R={alloc.weighted_risk:.2f})"],
                textposition="top center",
                name=alloc.name,
                marker={"size": 14, "color": color, "symbol": sym, "line": {"width": 2, "color": "#FFFFFF"}},
            )
        )
    fig.update_xaxes(title_text="Annualized Volatility (%)")
    fig.update_yaxes(title_text="Expected Annualized Return (%)")
    return _style_itc_fig(fig, height=470)


def build_itc_studio_bundle(
    dataset: OHLCVDataset,
    allow_network: bool = False,
    causal_dca: bool = False,
    base_contribution: float = 100.0,
    cadence_days: float = 7.0,
    fee_bps: float = 10.0,
    slippage_bps: float = 5.0,
    initial_units: float = 1.0,
    buy_multipliers: tuple[float, ...] = DEFAULT_DCA_BUY_MULTIPLIERS,
    sell_fractions: tuple[float, ...] = DEFAULT_DCA_SELL_FRACTIONS,
    mpt_symbols: list[str] | None = None,
    risk_free_rate: float = 0.04,
    max_weight: float = 0.65,
    seed: int = 42,
) -> ITCStudioBundle:
    """Compute all charts, risk tables, Dynamic DCA, Exit Ladder & MPT models for the ITC Studio."""
    inputs, provenance = hydrate_itc_inputs(dataset, allow_network=allow_network)

    risk_table = build_multi_asset_risk_table(
        provider=dataset.provider if allow_network else "synthetic",
        timeframe=dataset.canonical_timeframe,
        bars=min(dataset.n_bars, 450),
        seed=seed,
        allow_network=allow_network,
    )
    dca = run_dynamic_dca_backtest(
        inputs,
        base_contribution=base_contribution,
        cadence_days=cadence_days,
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
        buy_multipliers=buy_multipliers,
        sell_fractions=sell_fractions,
        causal_risk_mode=causal_dca,
    )
    exit_ladder = build_exit_strategy_ladder(inputs, initial_units=initial_units, fee_bps=fee_bps)

    chosen_mpt = mpt_symbols or [item["symbol"] for item in ITC_WATCHLIST[:6]]
    ret_map, r_map, mc_map, bpy = build_mpt_dataset(
        symbols=chosen_mpt,
        provider=dataset.provider if allow_network else "synthetic",
        timeframe=dataset.canonical_timeframe,
        bars=min(dataset.n_bars, 360),
        seed=seed,
        allow_network=allow_network,
    )
    mpt = run_mpt_optimization(
        asset_returns=ret_map,
        asset_risks=r_map,
        market_caps=mc_map,
        bars_per_year=bpy,
        risk_free_rate=risk_free_rate,
        max_weight=max_weight,
        seed=seed,
    )

    return ITCStudioBundle(
        symbol=dataset.symbol,
        timeframe=dataset.canonical_timeframe,
        risk_table=risk_table,
        dca_comparison=dca,
        exit_ladder=exit_ladder,
        mpt_result=mpt,
        feed_provenance=provenance,
        fig_risk_colored_price=build_risk_colored_price_figure(dataset, inputs),
        fig_log_regression_rainbow=build_log_regression_rainbow_figure(dataset, inputs),
        fig_bmsb_and_cycle=build_bmsb_and_cycle_figure(dataset, inputs),
        fig_onchain_suite=build_onchain_suite_figure(dataset, inputs),
        fig_macro_liquidity=build_macro_liquidity_figure(dataset, inputs),
        fig_social_master_risk=build_social_master_risk_figure(dataset, inputs),
        fig_dca_comparison=build_dca_comparison_figure(dataset, dca),
        fig_mpt_frontier=build_mpt_frontier_figure(mpt),
    )


def render_itc_studio_view(
    st: object,
    dataset: OHLCVDataset,
    provider: DataProvider,
    seed: int = 42,
) -> None:
    """Render the interactive 5-Tab Into The Cryptoverse Studio in Streamlit."""
    allow_net = provider != "synthetic"
    st.markdown(  # type: ignore[attr-defined]
        "### 🌌 Into The Cryptoverse (ITC) Studio — Full 35-Indicator & Strategy Suite"
    )
    st.caption(  # type: ignore[attr-defined]
        f"Active Asset: **{dataset.symbol}** ({dataset.canonical_timeframe}, {dataset.n_bars} bars) • "
        f"Mode: {'Live Keyless Feeds + Cache' if allow_net else 'Deterministic Offline Synthetic'}"
    )

    c_ctrl1, c_ctrl2, c_ctrl3, c_ctrl4 = st.columns(4)  # type: ignore[attr-defined]
    with c_ctrl1:
        base_contrib = float(st.number_input("DCA Periodic Budget ($)", min_value=10.0, max_value=50000.0, value=100.0, step=50.0, key="itc_dca_budget"))  # type: ignore[attr-defined]
    with c_ctrl2:
        fee_bps = float(st.number_input("Trading Fee (bps)", min_value=0.0, max_value=200.0, value=10.0, step=5.0, key="itc_fee_bps"))  # type: ignore[attr-defined]
    with c_ctrl3:
        initial_units = float(st.number_input("Exit Ladder Holdings (Units)", min_value=0.01, max_value=100000.0, value=1.0, step=0.25, key="itc_exit_units"))  # type: ignore[attr-defined]
    with c_ctrl4:
        causal_dca = bool(st.checkbox("Strict Causal Walk-Forward Risk (No Lookahead)", value=False, key="itc_causal_dca"))  # type: ignore[attr-defined]

    studio = build_itc_studio_bundle(
        dataset=dataset,
        allow_network=allow_net,
        causal_dca=causal_dca,
        base_contribution=base_contrib,
        fee_bps=fee_bps,
        initial_units=initial_units,
        seed=seed,
    )

    tab_risk, tab_cycle, tab_onchain_macro, tab_dca, tab_mpt = st.tabs(  # type: ignore[attr-defined]
        [
            "🎯 Risk Price & Multi-Asset Table",
            "🌈 Cycle, Log Regression & BMSB",
            "⛓️ On-Chain & FRED Macro Suite",
            "💰 Dynamic DCA & Exit Ladder",
            "📐 MPT Portfolio & Weighted Risk",
        ]
    )

    with tab_risk:
        st.plotly_chart(studio.fig_risk_colored_price, use_container_width=True, key="itc_fig_risk_price")  # type: ignore[attr-defined]
        st.plotly_chart(studio.fig_social_master_risk, use_container_width=True, key="itc_fig_social_master")  # type: ignore[attr-defined]
        st.markdown("#### Multi-Asset ITC Risk Dashboard Table (13 Watchlist Assets)")  # type: ignore[attr-defined]
        tbl_df = pd.DataFrame(
            [
                {
                    "Symbol": r.symbol,
                    "Asset": r.label,
                    "Class": r.asset_class,
                    "Price": round(r.price, 4),
                    "Price Risk (0-1)": round(r.price_risk, 3),
                    "STBR (0-1)": round(r.stbr, 3),
                    "BMSB Status": r.bmsb_status,
                    "BMSB Ext %": round(r.bmsb_ext_pct, 2),
                    "Mayer": round(r.mayer_multiple, 2),
                    "200W Ext %": round(r.ext_200w_pct, 1),
                    "Zone": r.risk_zone,
                }
                for r in studio.risk_table
            ]
        )
        st.dataframe(tbl_df, use_container_width=True, hide_index=True)  # type: ignore[attr-defined]

    with tab_cycle:
        st.plotly_chart(studio.fig_log_regression_rainbow, use_container_width=True, key="itc_fig_rainbow")  # type: ignore[attr-defined]
        st.plotly_chart(studio.fig_bmsb_and_cycle, use_container_width=True, key="itc_fig_bmsb")  # type: ignore[attr-defined]

    with tab_onchain_macro:
        c_oc, c_mc = st.columns(2)  # type: ignore[attr-defined]
        with c_oc:
            st.markdown("#### On-Chain Fundamental Risk Suite")  # type: ignore[attr-defined]
            st.plotly_chart(studio.fig_onchain_suite, use_container_width=True, key="itc_fig_onchain")  # type: ignore[attr-defined]
        with c_mc:
            st.markdown("#### FRED Macroeconomic & Liquidity Suite")  # type: ignore[attr-defined]
            st.plotly_chart(studio.fig_macro_liquidity, use_container_width=True, key="itc_fig_macro")  # type: ignore[attr-defined]
        with st.expander("External Feed Provenance (Keyless API / Cache / Synthetic)", expanded=False):  # type: ignore[attr-defined]
            prov_df = pd.DataFrame(
                [{"Feed Key": k, "Source": v} for k, v in sorted(studio.feed_provenance.items())]
            )
            st.dataframe(prov_df, use_container_width=True, hide_index=True)  # type: ignore[attr-defined]

    with tab_dca:
        if studio.dca_comparison.lookahead_warning:
            st.warning(studio.dca_comparison.lookahead_warning)  # type: ignore[attr-defined]
        else:
            st.success("Strict Causal Walk-Forward Risk active: zero lookahead bias in Dynamic DCA backtest.")  # type: ignore[attr-defined]

        d_m, r_m, l_m = (
            studio.dca_comparison.dynamic_dca,
            studio.dca_comparison.regular_dca,
            studio.dca_comparison.lump_sum,
        )
        k1, k2, k3, k4 = st.columns(4)  # type: ignore[attr-defined]
        k1.metric("Dynamic DCA Final Value", f"${d_m.final_value:,.2f}", f"{d_m.total_return_pct:+.1f}% (MaxDD {d_m.max_drawdown_pct:.1f}%)")
        k2.metric("Regular DCA Final Value", f"${r_m.final_value:,.2f}", f"{r_m.total_return_pct:+.1f}% (MaxDD {r_m.max_drawdown_pct:.1f}%)")
        k3.metric("Lump-Sum Final Value", f"${l_m.final_value:,.2f}", f"{l_m.total_return_pct:+.1f}% (MaxDD {l_m.max_drawdown_pct:.1f}%)")
        k4.metric("Dynamic Buys / Sells", f"{d_m.buy_count} / {d_m.sell_count}", f"Cash Reserve ${d_m.final_cash:,.0f}")

        st.plotly_chart(studio.fig_dca_comparison, use_container_width=True, key="itc_fig_dca")  # type: ignore[attr-defined]

        st.markdown("#### Staggered Risk-Band Exit Strategy Ladder")  # type: ignore[attr-defined]
        ex = studio.exit_ladder
        exit_df = pd.DataFrame(
            [
                {
                    "Risk Band": t.band_label,
                    "Target Risk": round(t.target_risk, 2),
                    "Projected Price ($)": round(t.projected_price, 2),
                    "Sell %": round(t.sell_pct_of_initial, 1),
                    "Units Sold": round(t.units_sold, 4),
                    "Net Proceeds ($)": round(t.net_proceeds, 2),
                    "Cumulative Cash ($)": round(t.cumulative_proceeds, 2),
                    "Remaining Units": round(t.remaining_units, 4),
                }
                for t in ex.tiers
            ]
        )
        st.dataframe(exit_df, use_container_width=True, hide_index=True)  # type: ignore[attr-defined]
        st.caption(  # type: ignore[attr-defined]
            f"Total Extracted Cash: **${ex.total_extracted_usd:,.2f}** (Avg Exit: ${ex.avg_exit_price:,.2f}) • "
            f"Remaining Moonbag: **{ex.remaining_moonbag_units:.4f} units** (Value at Peak Band: ${ex.remaining_moonbag_value_at_peak:,.2f})"
        )

    with tab_mpt:
        mpt = studio.mpt_result
        st.plotly_chart(studio.fig_mpt_frontier, use_container_width=True, key="itc_fig_mpt")  # type: ignore[attr-defined]
        alloc_rows = []
        for alloc in (mpt.max_sharpe, mpt.min_volatility, mpt.risk_parity, mpt.market_cap_weighted):
            row: dict[str, object] = {
                "Portfolio": alloc.name,
                "Exp Return %": round(alloc.expected_annual_return_pct, 2),
                "Annual Vol %": round(alloc.annual_volatility_pct, 2),
                "Sharpe": round(alloc.sharpe_ratio, 3),
                "Weighted Risk (0-1)": round(alloc.weighted_risk, 3),
            }
            for sym, w in alloc.weights.items():
                row[sym] = f"{w * 100.0:.1f}%"
            alloc_rows.append(row)
        st.dataframe(pd.DataFrame(alloc_rows), use_container_width=True, hide_index=True)  # type: ignore[attr-defined]
