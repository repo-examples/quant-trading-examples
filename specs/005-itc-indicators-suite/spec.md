# Feature Specification: Into The Cryptoverse (ITC) Full Indicator Suite, Multi-Feed Data Engine, Pine v6 Multi-Plot Transpiler & Studio Dashboard

**Feature Branch**: `feat/005-itc-indicators-suite`  
**Spec ID**: `SPEC-ITC-SUITE-05`  
**Base Branch**: `feat/004-chart-ux-timeframes`  
**Status**: Approved via `/grill-me` Design Alignment  

---

## 1. Executive Summary

This feature implements full analytical parity with Benjamin Cowen's **Into The Cryptoverse (`intothecryptoverse.com`)** inside `quantlab`:

1. **Unified Extended Indicator Registry (`quantlab.indicators.registry`)**:
   - Adds 5 ITC categories (`itc_cycle`, `itc_cross_asset`, `itc_onchain`, `itc_macro`, `itc_social`) alongside existing `baseline`, `physics`, and `custom`.
   - Extends `OHLCVInputs` with optional `timestamps` (`int64` UTC Unix seconds), `timeframe`, `symbol`, and `aux_series` (`dict[str, np.ndarray]`) for calendar-aware scaling and external series alignment while remaining 100% backwards-compatible with existing 5-array OHLCV callers.
   - Extends `IndicatorSpec` with `is_causal: bool = True`, optional `band_compute_fn` (`evaluate_bands() -> dict[str, np.ndarray]`), `band_metadata` (`tuple[BandPlotSpec, ...]`), and `external_feeds: tuple[str, ...]`.
2. **Zero-Key External Data Providers with Parquet Caching & Deterministic Synthetic Fallbacks (`quantlab.data.itc_providers`)**:
   - **On-Chain**: CoinMetrics Community API (`community-api.coinmetrics.io/v4`) + Blockchain.com Charts API (`api.blockchain.info/charts`), with optional `GLASSNODE_API_KEY` hook.
   - **Macroeconomic**: FRED public keyless CSV endpoints (`fred.stlouisfed.org/graph/fredgraph.csv?id=<SERIES>`), with optional `FRED_API_KEY` upgrade.
   - **Cross-Asset & Dominance**: `yfinance` / `ccxt` / CoinMetrics market caps with optional `COINGECKO_API_KEY` upgrade.
   - **Social Attention**: Alternative.me Fear & Greed Index API + Wikimedia Pageviews REST API.
   - **Causal Time-Alignment**: Lower-frequency macro/on-chain series are causally forward-filled (`ffill`) onto the active OHLCV timeline; local Parquet caching (`.cache/parquet/itc/`) and deterministic synthetic offline generators ensure fast, reliable CI and offline runs.
3. **35 Registered Dual Neuro-Symbolic ITC Indicators across 5 Modules**:
   - **Category 1 — `itc_cycle` (13 indicators)** (`src/quantlab/indicators/itc_cycle.py`):
     1. `ITC_PriceRisk` — Composite 0–1 Price Risk Metric (Non-Bubble Iterative Log Regression 50% + Diminishing-Returns 50W/200W/BMSB Extensions 35% + Volatility-Adjusted Momentum 15%; full-sample ITC visual fit, `is_causal=False`, plus optional `causal_mode` parameter for walk-forward backtests)
     2. `ITC_LogRegressionBands` — Non-Bubble Iterative Logarithmic Regression Fair Value & 9-Band Cowen Corridor / Rainbow (`is_causal=False`)
     3. `ITC_ShortTermBubbleRisk` — Short-Term Bubble Risk (STBR): 20W SMA / BMSB extension normalized onto `[0, 1]` (`is_causal=False`)
     4. `ITC_BullMarketSupportBand` — Bull Market Support Band (`20W SMA` + `21W EMA` ribbon fill + normalized extension scalar; calendar-aware auto-alignment; `is_causal=True`)
     5. `ITC_200WMA_Heatmap` — 200-Week Simple Moving Average + Monthly 4-Week Rate-of-Change Heatmap (`is_causal=True`)
     6. `ITC_MayerMultiple` — Mayer Multiple (`Close / 200D SMA` + oversold/fair/overextended bands `0.8 / 1.0 / 2.4`; `is_causal=True`)
     7. `ITC_PiCycleTop` — Pi Cycle Top (`111D SMA` vs `2.0 * 350D SMA` + ratio & cross detector; `is_causal=True`)
     8. `ITC_PiCycleBottom` — Pi Cycle Bottom (`150D EMA` vs `0.745 * 471D SMA` + ratio & cross detector; `is_causal=True`)
     9. `ITC_RunningROI` — Multi-Horizon Running ROI (`30D / 90D / 1Y / 2Y / 4Y` rolling return curves; `is_causal=True`)
     10. `ITC_CycleROI` — Market Cycle ROI from Cycle Bottom, Peak Drawdown, and Halving Epochs (`is_causal=True`)
     11. `ITC_MAExtensions` — Multi-Horizon Moving Average Extensions (`8W / 20W / 50W / 100W / 200W` log extensions; `is_causal=True`)
     12. `ITC_GoldenDeathCross` — 50D/200D & 50W/200W Macro Cross Oscillator (`is_causal=True`)
     13. `ITC_RiskAdjustedSharpe` — Rolling Diminishing-Volatility Sharpe & Sortino Risk Regime (`is_causal=True`)
   - **Category 2 — `itc_cross_asset` (6 indicators)** (`src/quantlab/indicators/itc_cross_asset.py`):
     14. `ITC_AltVsBTC_Bleed` — "Does It Bleed?" Altcoin-to-BTC Valuation Ratio & Relative Risk
     15. `ITC_BTCDominance` — Bitcoin Dominance (`BTC.D`) Trend & BMSB Cycle Phase
     16. `ITC_TotalMarketCapRisk` — Total Crypto Market Cap (`TOTAL`) 0–1 Risk & Log Regression Corridor (`is_causal=False`)
     17. `ITC_AltcoinMarketCapRisk` — Altcoin Market Cap (`TOTAL3`, ex-BTC/ETH) 0–1 Risk & Relative Strength (`is_causal=False`)
     18. `ITC_AssetInGold` — Asset Priced in Gold (`Asset / XAU`) Purchasing Power & 200W Band
     19. `ITC_AssetInSPX_M2` — Asset Priced in S&P 500 (`Asset / SPX`) & US M2 Real Liquidity Terms
   - **Category 3 — `itc_onchain` (8 indicators)** (`src/quantlab/indicators/itc_onchain.py`):
     20. `ITC_MVRV_ZScore` — Market Value to Realized Value (`MVRV`) & MVRV Z-Score (`is_causal=False`)
     21. `ITC_PuellMultiple` — Miner Issuance Revenue / 365D SMA Puell Multiple (`is_causal=True`)
     22. `ITC_HashRibbons` — 30D vs 60D Hash Rate SMA Capitulation & Recovery Buy Signals (`is_causal=True`)
     23. `ITC_RealizedDeltaPrice` — Realized Price, Balanced/Delta Price Floor & Price-to-Realized Ratio (`is_causal=True`)
     24. `ITC_TerminalPriceRisk` — Coin-Days-Destroyed Terminal Price Ceiling & 0–1 Terminal Risk (`is_causal=False`)
     25. `ITC_NUPL_SupplyProfit` — Net Unrealized Profit/Loss (`NUPL`) & Supply-in-Profit Proxy (`is_causal=True`)
     26. `ITC_NVTSignal` — Network Value to Transactions Signal (`MarketCap / 90D_MA(TxVolume)`) (`is_causal=True`)
     27. `ITC_CompositeOnChainRisk` — Multi-Factor Re-Normalized 0–1 On-Chain Risk Metric (`is_causal=False`)
   - **Category 4 — `itc_macro` (6 indicators)** (`src/quantlab/indicators/itc_macro.py`):
     28. `ITC_NetLiquidity` — Fed Net Liquidity (`WALCL - TGA - ONRRP`) & 13W/52W Impulse (`is_causal=True`)
     29. `ITC_M2MoneySupply` — US M2 Money Supply YoY Growth & Liquidity Cycle (`is_causal=True`)
     30. `ITC_YieldCurveSpreads` — Treasury Yield Curves (`10Y-2Y` & `10Y-3M`) Inversion & Un-inversion Regime (`is_causal=True`)
     31. `ITC_FedFundsSahmRule` — Federal Funds Rate (`DFF`), Unemployment (`UNRATE`), & Sahm Rule Recession Signal (`is_causal=True`)
     32. `ITC_FinancialConditions_DXY` — Chicago Fed NFCI, CPI YoY Inflation & US Dollar Index (`DXY`) Macro Pressure (`is_causal=True`)
     33. `ITC_MacroEquityValuation` — S&P 500 Valuation (Shiller CAPE / Trailing P/E / Debt-to-GDP / 30Y Mortgage Stress Proxy) & Composite Macro Risk (`is_causal=False`)
   - **Category 5 — `itc_social` (2 indicators)** (`src/quantlab/indicators/itc_social.py`):
     34. `ITC_SocialRisk` — Social Attention & Sentiment Risk 0–1 (Alternative.me Fear & Greed + Wikimedia Retail Pageviews Attention Velocity; `is_causal=False`)
     35. `ITC_MasterCompositeRisk` — Unified ITC Master Risk 0–1 blending Price Risk (45%), On-Chain Risk (25%), Social Risk (15%), and Macro Risk (15%) with user-configurable weights (`is_causal=False`)

4. **Extended SymPy-to-Pine Script v6 Transpiler (`quantlab.transpiler.pine_v6`)**:
   - Adds `ExternalSeries(tv_symbol, timeframe)` SymPy AST node compiling cleanly to `request.security("<tv_symbol>", "<timeframe>", close, gaps=barmerge.gaps_off, lookahead=barmerge.lookahead_off)`.
   - Adds multi-band `BandPlotSpec` & `FillSpec` emission generating multi-`plot(...)`, `fill(...)`, risk-band `hline(...)` levels, and risk color gradient bar/line coloring in Pine v6.
   - Emits `input.source()` fallback annotations for non-native social feeds while keeping every single one of the 43 registered indicators (8 core + 35 ITC) 100% compilable to valid `//@version=6` scripts + Markdown Research Cards.

5. **ITC Strategy, Risk Table & Portfolio Engine (`quantlab.itc`)**:
   - **Multi-Asset Risk Dashboard Table** (`risk_table.py`): Preconfigured 13-asset ITC watchlist (`BTC-USD`, `ETH-USD`, `SOL-USD`, `ADA-USD`, `LINK-USD`, `XRP-USD`, `AVAX-USD`, `DOT-USD`, `GC=F` Gold, `^GSPC` SPX, `DX-Y.NYB` DXY, `CRYPTO:TOTAL`, `CRYPTO:TOTAL3`) displaying Price, Price Risk, STBR, BMSB Status, Mayer Multiple, 200W Extension, and Risk Zone.
   - **Dynamic DCA Backtester** (`strategies.py`): Risk-tiered buy/sell multipliers across 10 decile bands (`0.0–0.1` .. `0.9–1.0`), trading fees/slippage, cash-reserve tracking, benchmark comparison vs. Regular Equal-DCA & Buy-and-Hold, explicit full-sample lookahead banner, and optional **Walk-Forward Causal Risk** comparison toggle.
   - **Exit Strategy Ladder** (`strategies.py`): Projects exact USD price targets for each 0.1 risk band (`0.5`–`1.0`) from the fitted asset model and computes staggered take-profit tranches, extracted cash, and retained moonbag value.
   - **Modern Portfolio Theory (MPT) & Weighted Risk Optimizer** (`strategies.py`): Efficient frontier simulation + `scipy.optimize.minimize` convex solvers for **Max Sharpe**, **Min Volatility**, **Risk Parity**, and **Market-Cap Weighted** allocations with **Portfolio Weighted Risk** (`sum w_i * r_i`).

6. **CLI & Dual-Mode Unified Streamlit Dashboard**:
   - New CLI command group: `quantlab itc risk-table`, `quantlab itc dca`, `quantlab itc mpt`, plus extended `quantlab indicators --category <all|baseline|physics|itc|itc_cycle|itc_cross_asset|itc_onchain|itc_macro|itc_social>`.
   - Preserves existing 4-Quadrant Diagnostic Dashboard (`SPEC-CHART-TV-01`, `SPEC-CTRL-TF-02`, `SPEC-QUANT-LOAD-01`, `SPEC-UI-HELP-03`) with multi-band overlay & log-scale support, plus top-level **Into The Cryptoverse Studio** mode with 5 interactive sub-tabs:
     1. Risk-Colored Log Price & Multi-Asset Risk Table
     2. Cycle, Log Regression Rainbow & ROI Studio
     3. On-Chain & Macro Liquidity Suite
     4. Dynamic DCA & Exit Strategy Simulator
     5. MPT Portfolio & Weighted Risk Optimizer

---

## 2. Backwards Compatibility & Verification Gates

- All existing tests in `tests/test_indicators.py`, `tests/test_proofs.py`, `tests/test_transpiler.py`, `tests/test_data_stationarity.py`, `tests/test_loading_state_ui.py`, `tests/test_chart_ux_and_help.py`, and `tests/test_cli_and_dashboard.py` MUST continue to pass unmodified.
- All `is_causal=True` ITC indicators MUST pass strict zero-lookahead prefix-slice and future-mutation invariance tests.
- All 35 ITC indicators MUST evaluate with finite values (no NaN/Inf crashes on synthetic/real/constant data) and compile cleanly via `transpile_to_pine_v6`.
- `ruff check src tests`, `pytest -v`, and `quantlab dashboard --check` MUST pass 100% locally and in GitHub Actions CI.
