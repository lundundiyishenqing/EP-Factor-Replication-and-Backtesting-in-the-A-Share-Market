# EP Factor Replication and Backtesting in the A-Share Market

[English](#english) · [简体中文](#简体中文)

## English

**Earnings yield in Chinese A-shares** · Python 3.12 · Monthly rebalancing · CSI 800 benchmark

Does a higher earnings yield predict higher returns after accounting for company size and industry? This project ranks eligible A-shares each month, builds ten portfolios, and tracks their returns after trading fees. In the reference sample, G9 earned the highest cumulative return at **15.30%**. G10, the portfolio with the highest scores, returned **12.33%** against **11.92%** for the CSI 800.

[Factor calculation](backtest/Factor.py) · [Run settings](backtest/Framework_test.py) · [Selection and trading](backtest/Function.py) · [Tests](backtest/tests/test_strategy.py) · [User guide and metric definitions](backtest/程序说明.txt)

### Quick start

To inspect the saved results in the local package, open `backtest/Output/分组回测结果.xlsx`. The workbook and charts use Chinese labels. The [user guide](backtest/程序说明.txt) maps each sheet to its English description.

To rerun the backtest on the configured Mac, start in the project root. Save a copy of any results you want to keep before rerunning, since the program replaces files with the same names.

```bash
cd backtest
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python Framework_test.py
```

#### New environment

The 12 tests use synthetic data and run without market files. A full backtest requires the local inputs listed below. When moving the project to a different computer or directory, create a fresh Python 3.12 environment. Start in the project root.

```bash
cd backtest
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python Framework_test.py
```

On Windows, create the environment with `py -3.12 -m venv .venv` and use `.venv\Scripts\python.exe` for the remaining commands. Install a font that supports Chinese, such as Noto Sans CJK SC, for the chart labels.

### Research design

The factor is earnings yield, **EP = 1 / PE_TTM**, where PE_TTM is the trailing twelve-month price-to-earnings ratio. Each portfolio holds stocks with similar residual scores. G1 holds the lowest scores and G10 the highest. The CSI 800 serves as the benchmark. The investment universe extends beyond its constituents.

1. **Date the signal.** Rebalance at the open on the first trading day of each month. Match EP, market capitalization, and industry to the preceding **calendar day**. For example, the 6 May 2024 rebalance uses 5 May data. A missing record or a missing, zero, or nonfinite P/E leaves the stock unscored for that month. The model never carries EP forward.
2. **Screen stocks.** Require six calendar months of listing history by the signal date. Exclude stocks under special treatment (ST) or suspension on either the signal date or the rebalance date. If the signal date is a nontrading day with no trading-status record, use the rebalance date for the suspension check. Exclude both codes associated with a ticker change, `300114.SZ` and `302132.SZ`.
3. **Estimate the score.** For EP and log market capitalization separately, clip observations to five median absolute deviations (MADs) on either side of the median and standardize the results. Regress standardized EP on standardized log market capitalization and industry indicators in one cross-sectional regression. Sort residuals in ascending order and break ties by stock code.
4. **Simulate trades.** Each of ten independent accounts starts with CNY 1 billion. Allocate the available capital equally, sell before buying at adjusted opening prices, and round share counts down. Charge 0.1% on purchases and 0.2% on sales. Value each account at the close using cash plus the market value of holdings. Frozen positions retain their last valid closing marks and stay outside the trading budget.
5. **Evaluate the factor.** Compare each score with the stock’s return before fees between successive rebalance opens. The information coefficient (IC) measures linear correlation, and Rank IC measures correlation between ranks. Portfolio returns include simulated costs. The model uses 252 trading days per year and a 2% annual risk-free rate for the Sharpe ratio. ICIR is the monthly mean IC divided by its sample standard deviation, without annualization.

### Sample results

The sample spans 2 January 2024 to 28 February 2025, covering 278 trading days, 14 rebalances, and 13 complete IC periods. Returns did not rise consistently with the score across all ten groups.

| Portfolio | Cumulative return | Annualized return | Annualized volatility | Max drawdown | Sharpe ratio |
|---|---:|---:|---:|---:|---:|
| G1 | 1.31% | 1.18% | 32.50% | -27.39% | 0.137 |
| G2 | 3.75% | 3.40% | 34.81% | -29.99% | 0.212 |
| G3 | 8.70% | 7.86% | 36.00% | -30.92% | 0.334 |
| G4 | 7.79% | 7.04% | 36.08% | -31.25% | 0.313 |
| G5 | 3.74% | 3.38% | 35.22% | -31.94% | 0.214 |
| G6 | 5.90% | 5.34% | 34.28% | -30.31% | 0.265 |
| G7 | 5.59% | 5.06% | 32.79% | -29.97% | 0.253 |
| G8 | 13.89% | 12.51% | 32.09% | -27.35% | 0.465 |
| G9 | 15.30% | 13.77% | 29.68% | -23.70% | 0.516 |
| G10 | 12.33% | 11.11% | 27.08% | -20.06% | 0.451 |
| CSI 800 | 11.92% | 10.75% | 22.11% | -15.70% | 0.481 |

Mean monthly IC was **0.0333** and mean Rank IC was **0.0600**. Each was positive in 10 of 13 periods. The last portfolio stays invested through the final close. The IC series ends one rebalance earlier because there is no next opening price for the final interval. The short sample limits conclusions about long-run performance.

### Inputs and directory layout

The scripts locate data relative to their own directory and run without a database. Keep `backtest/` alongside the four market data sources. All paths below start at the project root.

| File | Purpose | Encoding or format |
|---|---|---|
| `AShareEODDerivativeIndicator/eodde.csv` | Daily trailing P/E and market capitalization, including nontrading dates | UTF-8 |
| `AShareEODPrices/eod.csv` | Stock prices, adjustment factors, and trading status | GBK |
| `AShareIndustriesClassCITICS.csv` | CITICS industry classifications and effective dates | GBK |
| `AIndexEODPrices.csv` | Previous close and close for the CSI 800, `000906.SH` | UTF-8 |
| `backtest/Input/ListDate.csv` | Stock listing dates | CSV |
| `backtest/Input/ST.csv` | Historical ST intervals, including both endpoints | CSV |
| `backtest/Input/调仓日期（月频）.xlsx` | One trading date per month in the `调仓日期` column | Excel |

See [Factor.py](backtest/Factor.py#L19) and [Function.py](backtest/Function.py#L10) for the exact input columns. The program rebuilds the default `backtest/Input/Factor.pkl` if it is missing or older than the source indicators or factor script. Set `Local=False` to refresh the price, market capitalization, and industry caches.

When changing dates, check coverage across all inputs, including the calendar day before the first rebalance. Set [Calender_file](backtest/Framework_test.py#L20) to `None` to infer the first trading day of each month without reading or updating the saved calendar.

### Reading the results

The program writes to `backtest/Output/`. Set `ShowPlot=True` to display charts as well as saving them.

| Output | Contents |
|---|---|
| `分组回测结果.xlsx` | 13 sheets covering performance, benchmark, fees, daily NAV and assets, screening, frozen positions, turnover, and IC |
| `月度分组与持仓.csv` | 52,392 post-rebalance records, including 52,346 selections and 46 suspended positions carried forward |
| Four PNG charts | Portfolio assets, benchmark return, cumulative excess returns, and portfolio risk with monthly IC |
| `Price.pkl`, `MarketCap.pkl`, `Industry.pkl` | Local caches that can be rebuilt from the source CSV files |
| `调整前/` | Archived results that the backtest does not read |

Cumulative excess return equals portfolio net asset value (NAV) divided by benchmark NAV, minus one. The daily excess return sheet shows the arithmetic difference between daily returns. Opening trades incur fees and have zero recorded turnover. The holdings CSV is a monthly snapshot. Frozen positions can make the number of holdings exceed the number of current selections.

### Scope and limitations

- The model assumes that signal data and trading status are available before the open. It simulates whole shares using adjusted prices and omits board-lot constraints, slippage, price-limit queues, and trading volume limits.
- Suspended or unquoted holdings retain their last valid adjusted closing price. The model does not simulate delisting settlements. The local `docs/` directory includes retrospective delisting checks and stress tests. These do not affect portfolio selection. Data dictionaries are in `docs/data-dictionaries/`.

---

## 简体中文

**A 股盈利收益率因子复现与分组回测** · Python 3.12 · 月频调仓 · 中证 800 基准

在控制市值和行业后，盈利收益率较高的股票，后续收益也更高吗？本项目每月为符合条件的 A 股打分，分成十组，跟踪各组扣除交易费用后的表现。样本中 G9 累计收益最高，为 **15.30%**。得分最高的 G10 收益为 **12.33%**，同期中证 800 收益为 **11.92%**。

[因子计算](backtest/Factor.py) · [回测入口](backtest/Framework_test.py) · [选股与交易](backtest/Function.py) · [测试](backtest/tests/test_strategy.py) · [指标定义](backtest/程序说明.txt)

### 快速开始

在项目根目录打开终端。桌面副本已为本机准备 Python 环境。只查看已有结果时，可以直接打开 `backtest/Output/分组回测结果.xlsx`。重新运行会更新同名结果文件。

```bash
cd backtest
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python Framework_test.py
```

#### 在新环境运行

从项目根目录执行下面的命令。12 项测试使用合成样本，不需要行情数据。完整回测需要下文列出的本地输入文件。将项目迁移到其他路径或电脑时，请用 Python 3.12 重建虚拟环境。

```bash
cd backtest
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python Framework_test.py
```

Windows 可用 `py -3.12 -m venv .venv` 建立环境，再将上述解释器路径换成 `.venv\Scripts\python.exe`。图表包含中文，建议安装支持中文的字体，例如思源黑体或 Noto Sans CJK SC。

### 研究设计

用每只股票过去十二个月的滚动市盈率计算 **EP = 1 / PE_TTM**。每月以股票在当期横截面中的回归残差排序。G1 的残差最低，G10 最高。以中证 800 为基准，股票池也包含指数成分股以外的股票。

1. **确定信号。** 每月首个交易日开盘调仓，按前一自然日精确匹配 EP、市值和行业。例如 2024 年 5 月 6 日调仓取 5 月 5 日的数据。缺少当日记录、PE 为空、为零或非有限值时，本期不打分，不向前填充。
2. **筛选股票。** 信号日须已上市满六个月。按信号日及调仓日检查 ST 和停牌状态。非交易日缺少状态行情时，使用调仓日的停牌记录。剔除换码涉及的 `300114.SZ` 与 `302132.SZ`。
3. **计算分数。** 在有效样本中分别对 EP 和对数市值做 5 倍 MAD 截尾和标准化。以标准化 EP 为因变量，将标准化对数市值和行业虚拟变量放进同一次最小二乘回归。按残差升序分组，同分按代码排序。
4. **交易与估值。** 十个独立账户各以 10 亿元起始。可配置资产在组内等额分配，复权开盘价成交，先卖后买，股数向下取整。买入费率 0.1%，卖出费率 0.2%。收盘时用现金和股票市值汇总账户资产。冻结仓位沿用最近有效收盘价，不占用本次可配置预算。
5. **评价因子。** 用相邻调仓日开盘到开盘的费前个股收益计算 IC 和 Rank IC。IC 衡量因子得分与个股收益的线性相关性，Rank IC 衡量两者排名的相关性。组合净值按实际模拟扣费后的资产计算。年化使用 252 个交易日，夏普比率使用 2% 年化无风险利率。ICIR 按月度 IC 均值除以样本标准差，未年化。

### 样本结果

覆盖 2024-01-02 至 2025-02-28，共 278 个交易日、14 次调仓和 13 个完整的 IC 观察期。十组累计收益没有随得分依次上升。

| 组合 | 累计收益 | 年化收益 | 年化波动 | 最大回撤 | 夏普比率 |
|---|---:|---:|---:|---:|---:|
| G1 | 1.31% | 1.18% | 32.50% | -27.39% | 0.137 |
| G2 | 3.75% | 3.40% | 34.81% | -29.99% | 0.212 |
| G3 | 8.70% | 7.86% | 36.00% | -30.92% | 0.334 |
| G4 | 7.79% | 7.04% | 36.08% | -31.25% | 0.313 |
| G5 | 3.74% | 3.38% | 35.22% | -31.94% | 0.214 |
| G6 | 5.90% | 5.34% | 34.28% | -30.31% | 0.265 |
| G7 | 5.59% | 5.06% | 32.79% | -29.97% | 0.253 |
| G8 | 13.89% | 12.51% | 32.09% | -27.35% | 0.465 |
| G9 | 15.30% | 13.77% | 29.68% | -23.70% | 0.516 |
| G10 | 12.33% | 11.11% | 27.08% | -20.06% | 0.451 |
| 中证800 | 11.92% | 10.75% | 22.11% | -15.70% | 0.481 |

月均 IC 为 **0.0333**，月均 Rank IC 为 **0.0600**，两项各有 10 期大于零。最后一次调仓后的持仓计入组合收益，因缺少下一次调仓开盘价，不计入 IC。结果对应当前参数和数据样本，较短的观察期限制了对长期表现的判断。

### 输入与目录

程序通过脚本的位置查找数据，不需要连接数据库。保留 `backtest/` 和原始文件的相对位置。表中路径都从项目根目录开始。

| 文件 | 用途 | 编码或格式 |
|---|---|---|
| `AShareEODDerivativeIndicator/eodde.csv` | 每日 PE_TTM 和市值，含非交易日的因子观测 | UTF-8 |
| `AShareEODPrices/eod.csv` | 价格、复权因子、交易状态 | GBK |
| `AShareIndustriesClassCITICS.csv` | 中信行业及各段生效区间 | GBK |
| `AIndexEODPrices.csv` | 基准指数 000906.SH 的昨收、收盘点位 | UTF-8 |
| `backtest/Input/ListDate.csv` | 每只股票的上市日期 | CSV |
| `backtest/Input/ST.csv` | ST 历史区间，包含起止日 | CSV |
| `backtest/Input/调仓日期（月频）.xlsx` | 每月一个交易日，列名为“调仓日期” | Excel |

CSV 所需字段和读取方法见 [Factor.py](backtest/Factor.py#L19) 与 [Function.py](backtest/Function.py#L10)。主程序在默认因子文件缺失、原始指标更新或因子算法更新后自动生成 `backtest/Input/Factor.pkl`。设置 `Local=False` 会从源文件刷新行情、市值和行业缓存。

若变更回测区间，请检查所有输入覆盖的日期。将 [Calender_file](backtest/Framework_test.py#L20) 设为 `None` 可忽略已有日历，直接按每月第一个交易日推算。因子数据须覆盖首次调仓的前一自然日。

### 如何查看结果

当前结果保存在 `backtest/Output/`。设置 `ShowPlot=True` 可在保存图片后同时弹窗。运行前如需保留旧结果，请另存输出目录。

| 输出 | 内容 |
|---|---|
| `分组回测结果.xlsx` | 13 张表，涵盖分组绩效、基准、手续费、每日净值和资产、筛选、冻结持仓、换手及 IC |
| `月度分组与持仓.csv` | 52,392 条调仓后持仓记录，含 52,346 条当期入选和 46 条停牌留仓 |
| 4 张 PNG | 各组每日总资产、基准累计收益、各组累计超额、组合风险与月度 IC |
| `Price.pkl`、`MarketCap.pkl`、`Industry.pkl` | 可从原始 CSV 重建的本地缓存 |
| `调整前/` | 历史输出备份，主程序不会读取 |

累计超额 = 组合净值 ÷ 基准净值 − 1。每日超额表显示组合与基准的日收益差。首次建仓计入手续费，换手记为零。持仓 CSV 是月度快照，冻结仓位可能使实际持股数高于当期入选数。

### 复现范围与局限

- 模型假设信号信息和交易状态在开盘前可用，按复权开盘价模拟整数股交易。未模拟整手、滑点、涨跌停排队或成交量限制。
- 持仓遇到停牌或缺行情时沿用最近有效的复权收盘价，未实现退市清算。桌面副本的 `docs/` 收录退市核查及压力测试，均为事后分析，未用于历史选股。`docs/data-dictionaries/` 收录数据字典。

[Back to English](#english) · [返回中文版开头](#简体中文)
