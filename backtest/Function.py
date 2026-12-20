"""手写 EP 策略的函数库。导入本模块不会读取数据或启动回测。"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


# %% 一、读取数据。每次只读回测需要的列，原始数据不随回测区间截断。
def Load_Factor(filename):
    """读取 Factor.py 生成的因子长表，日期是因子观测日。"""
    factor = pd.read_pickle(filename)[["TRADE_DT", "S_INFO_WINDCODE", "FACTOR"]].copy()
    if not pd.api.types.is_datetime64_any_dtype(factor["TRADE_DT"]):
        factor["TRADE_DT"] = pd.to_datetime(factor["TRADE_DT"].astype(str))
    return factor.rename(columns={"FACTOR": "EP"})


def Load_Price(filename):
    """沿用手写版，用当日复权因子处理昨收、开盘和收盘价。"""
    price = pd.read_csv(
        filename, encoding="gbk", parse_dates=["trade_dt"],
        dtype={"s_info_windcode": "category"},
        usecols=["trade_dt", "s_info_windcode", "s_dq_preclose", "s_dq_open",
                 "s_dq_close", "s_dq_adjfactor", "s_dq_tradestatus"],
    )
    price.columns = price.columns.str.upper()
    for name in ("PRECLOSE", "OPEN", "CLOSE"):
        price["S_DQ_ADJ" + name] = price["S_DQ_" + name] * price["S_DQ_ADJFACTOR"]
    return price.drop(columns="S_DQ_ADJFACTOR")


def Load_MarketCap(filename):
    market = pd.read_csv(
        filename, encoding="utf-8", parse_dates=["trade_dt"],
        dtype={"s_info_windcode": "category"},
        usecols=["trade_dt", "s_info_windcode", "s_val_mv"],
    )
    market.columns = market.columns.str.upper()
    return market


def Load_Industry(filename):
    industry = pd.read_csv(
        filename, encoding="gbk", parse_dates=["entry_dt", "remove_dt"],
        usecols=["s_info_windcode", "industriesname", "entry_dt", "remove_dt"],
    )
    return industry.rename(columns={"s_info_windcode": "S_INFO_WINDCODE"})


def Load_LocalData(data_path, output_path, local=True):
    """首次读取本地 CSV。local=True 时复用缓存，源数据更新后重新读取。"""
    output_path.mkdir(parents=True, exist_ok=True)
    sources = [
        ("Price", Load_Price, "AShareEODPrices/eod.csv"),
        ("MarketCap", Load_MarketCap, "AShareEODDerivativeIndicator/eodde.csv"),
        ("Industry", Load_Industry, "AShareIndustriesClassCITICS.csv"),
    ]
    tables = []
    for name, loader, relative_path in sources:
        source = data_path / relative_path
        cache = output_path / (name + ".pkl")
        if local and cache.exists() and cache.stat().st_mtime_ns >= source.stat().st_mtime_ns:
            table = pd.read_pickle(cache)
        else:
            table = loader(source)
            table.to_pickle(cache)
        tables.append(table)
    return tuple(tables)


def Load_Return(filename, bench_code, start_day, end_day):
    """保留首个交易日的涨跌，基准曲线另取区间前一交易日为绘图起点。"""
    data = pd.read_csv(filename, parse_dates=["trade_dt"])
    index = data[data["s_info_windcode"] == bench_code].set_index("trade_dt").sort_index()
    base_day = index.index[index.index < pd.Timestamp(start_day)].max()
    index = index.loc[start_day:end_day]
    prices = index[["s_dq_preclose", "s_dq_close"]].to_numpy()
    if index.empty or not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError(f"请检查 {bench_code} 的日期范围、昨收与收盘点位。")
    return index["s_dq_close"] / index["s_dq_preclose"] - 1, base_day


# %% 二、确定股票池和每月调仓日
def Load_StockInfo(list_file, st_file):
    """上市日期每股一条，ST 允许同一只股票有多段记录。"""
    listings = pd.read_csv(list_file, dtype=str).set_index("S_INFO_WINDCODE", verify_integrity=True)
    dates = pd.to_datetime(listings["S_INFO_LISTDATE"])
    st = pd.read_csv(st_file, dtype=str)
    st["ENTRY_DT"] = pd.to_datetime(st["ENTRY_DT"])
    st["REMOVE_DT"] = pd.to_datetime(st["REMOVE_DT"])
    if st["ENTRY_DT"].isna().any() or (st["REMOVE_DT"] < st["ENTRY_DT"]).any():
        raise ValueError("请检查 ST 的进入日期与移出日期。")
    return dates, st


def Sift_ST(st, day):
    """和参考框架一致，进入日、移出日均算 ST，结束日期为空表示尚未移出。"""
    active = (st["ENTRY_DT"] <= day) & (st["REMOVE_DT"].isna() | (day <= st["REMOVE_DT"]))
    return set(st.loc[active, "S_INFO_WINDCODE"])


def Cal_Sift(price, calendar, listings, st):
    """仅根据本期可用信息筛选。信号日检查资格，调仓日开盘前再检查 ST、停牌。"""
    changed = {"300114.SZ", "302132.SZ"}   # 延续手写版的换码排除名单
    eligible_from = listings + pd.DateOffset(months=6)
    relevant_days = calendar["信号日期"].tolist() + calendar["调仓日期"].tolist()
    status = price.loc[price["TRADE_DT"].isin(relevant_days),
                       ["TRADE_DT", "S_INFO_WINDCODE", "S_DQ_TRADESTATUS"]]
    daily_codes, suspended = {}, {}
    for day, quotes in status.groupby("TRADE_DT"):
        daily_codes[day] = set(quotes["S_INFO_WINDCODE"])
        suspended[day] = set(quotes.loc[quotes["S_DQ_TRADESTATUS"].eq("停牌"), "S_INFO_WINDCODE"])

    pool, audit = {}, []
    for signal_day, trade_day in calendar.itertuples(index=False, name=None):
        candidates = daily_codes[trade_day] - changed
        seasoned = candidates & set(eligible_from.index[eligible_from <= signal_day])
        normal = seasoned - Sift_ST(st, signal_day) - Sift_ST(st, trade_day)
        available = normal - suspended.get(signal_day, set()) - suspended[trade_day]
        pool[trade_day] = available
        audit.append({
            "信号日期": signal_day, "调仓日期": trade_day, "剔除换码后": len(candidates),
            "未满半年或上市日缺失": len(candidates - seasoned),
            "剔除ST": len(seasoned - normal), "剔除停牌": len(normal - available),
            "可参与打分": len(available),
        })
    return pool, pd.DataFrame(audit)


def Load_Calender(price, filename=None):
    """按手写版在区间内取每月首个交易日，或读取指定的月频日历。"""
    days = pd.DatetimeIndex(price["TRADE_DT"].unique()).sort_values()
    if days.empty:
        raise ValueError("筛选后没有可用的股票行情。")
    monthly = days[~days.to_period("M").duplicated()]
    if filename is not None and filename.exists():
        raw = pd.read_excel(filename)["调仓日期"].dropna()
        dates = pd.DatetimeIndex(pd.to_datetime(raw.astype(str))).sort_values()
        dates = dates[(dates >= days[0]) & (dates <= days[-1])]
        if not dates.isin(days).all() or not dates.to_period("M").equals(monthly.to_period("M")):
            raise ValueError("调仓日历须在区间内每月包含一个交易日，或将 Calender_file 设为 None 自动推算。")
    else:
        dates = monthly
        if filename is not None:
            filename.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"调仓日期": dates.strftime("%Y%m%d")}).to_excel(filename, index=False)
    # 严格按前一个自然日取值，周一调仓就取周日记录，不做前向填充。
    return pd.DataFrame({"信号日期": dates - pd.Timedelta(days=1), "调仓日期": dates})


# %% 三、调仓前的股票评分
def Mad_Standard(stocks, mad_multiple=5):
    """同一信号日对 EP、对数市值分别做全截面 5 倍 MAD 截尾和 Z-Score。"""
    stocks = stocks.copy()
    stocks["对数市值"] = np.log(stocks["S_VAL_MV"] / 100)
    for name in ["EP", "对数市值"]:
        values = stocks[name]
        median = values.median()
        width = mad_multiple * (values - median).abs().median()
        # MAD 为 0 时保留原值。常数列标准化为 0，不让除零破坏整个截面。
        clipped = values.clip(median - width, median + width) if width > 0 else values
        std = clipped.std(ddof=0)
        stocks["标准化" + name] = (clipped - clipped.mean()) / std if std > 0 else 0.0
    return stocks


def Get_Residual(stocks):
    """一次横截面 OLS。完整行业虚拟变量已包含截距的作用，无须另设常数项。"""
    stocks = stocks.copy()
    industries = pd.get_dummies(stocks["industriesname"], dtype=float)
    x = np.column_stack((stocks["标准化对数市值"], industries))
    y = stocks["标准化EP"].to_numpy()
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    stocks["最终EP"] = y - x @ beta
    return stocks


def Cal_Stratify(stocks, group_num):
    """最终 EP 从低到高分组，同分按代码排序，余数依次分给前面的组。"""
    codes = stocks.sort_values(["最终EP", "S_INFO_WINDCODE"])["S_INFO_WINDCODE"]
    if not 1 <= group_num <= len(codes):
        raise ValueError(f"有效股票共 {len(codes)} 只，不能分成 {group_num} 个非空组。")
    return {f"G{i}": part.tolist()
            for i, part in enumerate(np.array_split(codes.to_numpy(), group_num), start=1)}


def Cal_Signal(calendar, factor, market, industry, pool, group_num):
    """按信号日和股票代码精确匹配，缺少有效 EP 的股票不进入当期截面。"""
    signal_dates = calendar["信号日期"]
    keys = ["TRADE_DT", "S_INFO_WINDCODE"]
    sample = market.loc[market["TRADE_DT"].isin(signal_dates)]
    ep = factor.loc[factor["TRADE_DT"].isin(signal_dates), keys + ["EP"]]
    if sample.duplicated(keys).any() or ep.duplicated(keys).any():
        raise ValueError("同一只股票同一天的市值和因子各只能有一条记录。")
    sample = sample.merge(ep, how="inner", on=keys)
    valid = np.isfinite(sample["EP"]) & np.isfinite(sample["S_VAL_MV"]) & (sample["S_VAL_MV"] > 0)
    sample = sample.loc[valid]
    scores, groups = {}, {}
    for signal_day, trade_day in calendar.itertuples(index=False, name=None):
        stocks = sample.loc[sample["TRADE_DT"].eq(signal_day)
                            & sample["S_INFO_WINDCODE"].isin(pool[trade_day])]
        if stocks.empty:
            raise ValueError(f"{trade_day:%Y-%m-%d} 调仓缺少 {signal_day:%Y-%m-%d} 的有效候选股票。")
        active = (industry["entry_dt"] <= signal_day) & (
            industry["remove_dt"].isna() | (industry["remove_dt"] >= signal_day)
        ) & industry["industriesname"].notna()
        stocks = stocks.merge(industry.loc[active, ["S_INFO_WINDCODE", "industriesname"]],
                              on="S_INFO_WINDCODE", how="inner", validate="one_to_one")
        stocks = Get_Residual(Mad_Standard(stocks))
        scores[trade_day] = stocks.set_index("S_INFO_WINDCODE")["最终EP"]
        groups[trade_day] = Cal_Stratify(stocks, group_num)
    return groups, scores


# %% 四、各组账户独立，月初开盘交易，每日收盘估值
def Cal_Position(codes, positions, cash, open_prices):
    """先按开盘价重估旧持仓，再把组内总资产等分，目标股数向下取整。"""
    total = cash + sum(shares * open_prices[code] for code, shares in positions.items())
    budget = total / len(codes) if codes else 0.0
    target = {code: int(budget / open_prices[code]) for code in codes}
    return budget, target


def Rebalance(codes, positions, cash, open_prices, buy_fee, sell_fee, *, return_fees=False):
    """先卖后买，原地更新持仓。返回扣费后现金，可同时返回本次实际手续费。"""
    budget, target = Cal_Position(codes, positions, cash, open_prices)
    fees = 0.0
    for code, shares in list(positions.items()):
        keep = target.get(code, 0)
        if shares > keep:
            amount = (shares - keep) * open_prices[code]
            cash += amount * (1 - sell_fee)
            fees += amount * sell_fee
            if keep == 0:
                del positions[code]
            else:
                positions[code] = keep

    gaps = {}
    for code in codes:
        held = positions.get(code, 0)
        if held < target[code]:
            gaps[code] = budget - held * open_prices[code]
    cost = sum(gaps.values()) * (1 + buy_fee)
    scale = min(1, cash / cost) if cost > 0 else 0

    for code, gap in gaps.items():
        price = open_prices[code]
        buy = int(gap * scale / price)
        if buy > 0:
            amount = buy * price
            cash -= amount * (1 + buy_fee)
            fees += amount * buy_fee
            positions[code] = positions.get(code, 0) + buy
    return (cash, fees) if return_fees else cash


def Cal_TurnOver(before, after, cash_before, open_prices, last_close):
    """双边换手率。成交额按股数变化和开盘价计算，冻结持仓只计入调仓前总资产。"""
    assets = cash_before + sum(
        shares * open_prices[code] if code in open_prices else shares * last_close[code]
        for code, shares in before.items()
    )
    traded = sum(
        abs(after.get(code, 0) - before.get(code, 0)) * open_prices[code]
        for code in before.keys() | after.keys()
        if before.get(code, 0) != after.get(code, 0)
    )
    return traded / assets if assets > 0 else np.nan


@dataclass
class Account:
    daily_assets: pd.DataFrame
    monthly_holdings: dict
    monthly_open: dict
    cash: dict
    stale_counts: dict
    frozen: pd.DataFrame
    monthly_turnover: pd.DataFrame
    total_fees: dict


def Back_Testing(price, groups, initial_cash, buy_fee, sell_fee):
    """停牌不成交，沿用上次有效复权收盘价。复牌恢复估值，等下一次月度调仓再交易。"""
    names = list(next(iter(groups.values())))
    cash = {name: initial_cash / len(names) for name in names}
    total_fees = {name: 0.0 for name in names}
    holdings = {name: {} for name in names}
    monthly_holdings, monthly_open, last_close = {}, {}, {}
    daily_assets, frozen_rows, turnover_rows = [], [], []

    for day, today in price.groupby("TRADE_DT", sort=True):
        today = today.set_index("S_INFO_WINDCODE", verify_integrity=True)
        halted = today["S_DQ_TRADESTATUS"].eq("停牌")
        tradable = today.loc[~halted]
        if day in groups:
            prices = tradable["S_DQ_ADJOPEN"]
            open_prices = prices.where(np.isfinite(prices) & (prices > 0))
            # IC 的期末估值可以沿用停牌前收盘价。该价格绝不能拿去成交。
            marks = open_prices.reindex(today.index).astype(float)
            if halted.any():
                marks.loc[halted] = today.index[halted].map(last_close).to_numpy(dtype=float)
            monthly_open[day] = marks
            turnover = {"调仓日期": day}
            for name, codes in groups[day].items():
                positions = holdings[name]
                # 冻结部分不参与调仓预算，也不因落选而卖出。
                locked = {c: n for c, n in positions.items() if c not in tradable.index}
                liquid = {c: n for c, n in positions.items() if c not in locked}
                targets = [c for c in codes if c in tradable.index]
                for code in liquid.keys() | set(targets):
                    if pd.isna(open_prices.get(code)):
                        raise ValueError(f"{day:%Y-%m-%d} {name} {code} 缺少有效复权开盘价。")
                cash_before = cash[name]
                cash[name], fees = Rebalance(
                    targets, liquid, cash_before, open_prices, buy_fee, sell_fee, return_fees=True
                )
                # 首次建仓也收取买入费。账户现金已扣过手续费，这里仅做统计。
                total_fees[name] += fees
                holdings[name] = {**locked, **liquid}
                # 首次建仓不计换手。positions 保留调仓前的股数，只有 liquid 被原地更新。
                turnover[name] = Cal_TurnOver(
                    positions, holdings[name], cash_before, open_prices, last_close
                ) if monthly_holdings else 0.0
            turnover_rows.append(turnover)
            monthly_holdings[day.strftime("%Y-%m")] = {k: v.copy() for k, v in holdings.items()}

        # 即使行情表给出了停牌日的价格，也不能覆盖持仓上一有效收盘价。
        close = tradable["S_DQ_ADJCLOSE"]
        valid_close = close[np.isfinite(close) & (close > 0)]
        last_close.update(valid_close.to_dict())
        row = {"TRADE_DT": day}
        quoted = set(valid_close.index)
        for name, positions in holdings.items():
            stock_value = 0.0
            for code, shares in positions.items():
                if code not in last_close:
                    raise ValueError(f"{day:%Y-%m-%d} {code} 缺少可用于估值的复权收盘价。")
                stock_value += shares * last_close[code]
                if code not in quoted:
                    reason = "停牌留仓" if halted.get(code, False) else "缺行情留仓"
                    frozen_rows.append((day, name, code, reason, shares, last_close[code]))
            row[name] = cash[name] + stock_value
        daily_assets.append(row)

    assets = pd.DataFrame(daily_assets).set_index("TRADE_DT")
    stale_counts = {name: len(set(pos) - quoted) for name, pos in holdings.items()}
    frozen = pd.DataFrame(frozen_rows, columns=["交易日期", "组别", "股票代码", "状态", "持仓股数", "估值单价"])
    monthly_turnover = pd.DataFrame(turnover_rows).set_index("调仓日期")
    return Account(assets, monthly_holdings, monthly_open, cash, stale_counts, frozen,
                   monthly_turnover, total_fees)


# %% 五、收益、风险与月度因子评价
def Cal_IC(monthly_scores, monthly_open):
    """建仓时的最终 EP 对应本次开盘至下次开盘的费前收益，最后一期不补收益。"""
    rows = []
    days = sorted(monthly_open)
    for entry_day, exit_day in zip(days, days[1:]):
        forward_return = monthly_open[exit_day] / monthly_open[entry_day] - 1
        sample = pd.DataFrame({"最终EP": monthly_scores[entry_day], "持有期收益率": forward_return}).dropna()
        x, y = sample["最终EP"], sample["持有期收益率"]
        ic = rank_ic = np.nan
        if x.nunique() > 1 and y.nunique() > 1:
            ic = x.corr(y)
            rank_ic = x.rank().corr(y.rank())
        rows.append([entry_day, exit_day, len(sample), ic, rank_ic])
    monthly_ic = pd.DataFrame(rows, columns=["建仓日", "下次调仓日", "有效股票数", "IC", "Rank IC"])
    monthly_ic = monthly_ic.set_index("建仓日")
    values = monthly_ic[["IC", "Rank IC"]].astype(float)
    summary = pd.DataFrame({
        "有效期数": values.count(),
        "均值": values.mean(),
        "标准差": values.std(ddof=1),
        "正值占比": (values > 0).sum() / values.count().replace(0, np.nan),
    })
    summary["ICIR"] = summary["均值"] / summary["标准差"].replace(0, np.nan)
    return monthly_ic, summary


def PerfStatis(all_returns, all_nav, annual_days, risk_free_rate):
    """首日净值也参与回撤计算。夏普使用日超额收益均值和日收益样本标准差。"""
    daily_rf = (1 + risk_free_rate) ** (1 / annual_days) - 1
    daily_std = all_returns.std(ddof=1)
    peak_nav = all_nav.cummax().clip(lower=1.0)
    drawdown = all_nav / peak_nav - 1
    return pd.DataFrame({
        "年化收益率": all_nav.iloc[-1] ** (annual_days / len(all_nav)) - 1,
        "年化波动率": daily_std * np.sqrt(annual_days),
        "夏普比率": (all_returns.mean() - daily_rf) / daily_std.replace(0, np.nan) * np.sqrt(annual_days),
        "最大回撤": drawdown.min(),
        "回撤谷底日": drawdown.idxmin().where(drawdown.min() < 0),
    })


def Cal_GroupPerformance(risk, bench_name, relative_nav, relative_return, monthly_turnover, annual_days):
    """按参考框架的列顺序汇总。超额指标基于组合净值与基准净值之比。"""
    strategy = risk.loc[relative_nav.columns]
    benchmark = risk.loc[bench_name]
    excess = PerfStatis(relative_return, relative_nav, annual_days, 0.0)

    # 与参考框架一致，收益回撤比使用回撤的绝对值，胜率剔除与基准持平的交易日。
    def return_drawdown_ratio(stats):
        return stats["年化收益率"] / stats["最大回撤"].abs().replace(0, np.nan)

    active_days = relative_return.where(relative_return.ne(0)).count()
    win_rate = relative_return.gt(0).sum() / active_days.replace(0, np.nan)
    performance = pd.DataFrame({
        "年化收益(%)": strategy["年化收益率"],
        "基准年化收益(%)": benchmark["年化收益率"],
        "超额年化收益(%)": excess["年化收益率"],
        "年化波动(%)": strategy["年化波动率"],
        "基准年化波动(%)": benchmark["年化波动率"],
        "超额年化波动(%)": excess["年化波动率"],
        "最大回撤(%)": strategy["最大回撤"],
        "基准最大回撤(%)": benchmark["最大回撤"],
        "超额最大回撤(%)": excess["最大回撤"],
        "夏普比率": strategy["夏普比率"],
        "基准夏普比率": benchmark["夏普比率"],
        "信息比率": excess["年化收益率"] / excess["年化波动率"].replace(0, np.nan),
        "收益回撤比": return_drawdown_ratio(strategy),
        "基准收益回撤比": return_drawdown_ratio(risk).at[bench_name],
        "超额收益回撤比": return_drawdown_ratio(excess),
        "胜率(%)": win_rate,
        "换手率(年均)": monthly_turnover.mean(skipna=False) * 12,
    }, index=relative_nav.columns).rename_axis("组合")
    # 指数只列自身的五项指标，不与自身比较，也不模拟指数交易。
    performance.loc[bench_name] = {
        "年化收益(%)": benchmark["年化收益率"],
        "年化波动(%)": benchmark["年化波动率"],
        "最大回撤(%)": benchmark["最大回撤"],
        "夏普比率": benchmark["夏普比率"],
        "收益回撤比": return_drawdown_ratio(risk).at[bench_name],
    }
    return performance


@dataclass
class Report:
    summary: pd.DataFrame
    risk_summary: pd.DataFrame
    all_nav: pd.DataFrame
    all_returns: pd.DataFrame
    daily_excess: pd.DataFrame
    cum_excess: pd.DataFrame
    monthly_ic: pd.DataFrame
    ic_summary: pd.DataFrame
    performance: pd.DataFrame


def Cal_Performance(account, scores, index_return, bench_name, initial_cash, annual_days, risk_free_rate):
    daily_assets = account.daily_assets
    if not index_return.index.equals(daily_assets.index):
        raise ValueError(f"{bench_name}与组合的交易日期不一致，请核对行情日期。")
    start_cash = initial_cash / len(daily_assets.columns)
    group_return = daily_assets.pct_change(fill_method=None)
    group_return.iloc[0] = daily_assets.iloc[0] / start_cash - 1   # 包括首日买入费用
    group_nav = daily_assets / start_cash
    index_nav = (1 + index_return).cumprod()
    daily_excess = group_return.sub(index_return, axis=0)
    relative_nav = group_nav.div(index_nav, axis=0)
    cum_excess = relative_nav - 1
    # 相对净值日收益 = (1 + 组合收益) / (1 + 基准收益) - 1，首日从净值 1 起算。
    relative_return = daily_excess.div(1 + index_return, axis=0)
    all_returns = group_return.assign(**{bench_name: index_return})
    all_nav = group_nav.assign(**{bench_name: index_nav})
    risk_summary = PerfStatis(all_returns, all_nav, annual_days, risk_free_rate)
    performance = Cal_GroupPerformance(
        risk_summary, bench_name, relative_nav, relative_return, account.monthly_turnover, annual_days
    )
    performance["手续费总和（元）"] = pd.Series(account.total_fees)
    summary = daily_assets.iloc[-1].rename("期末资产（元）").to_frame()
    summary["累计收益率"] = group_nav.iloc[-1] - 1
    summary = summary.join(risk_summary)
    summary["累计超额收益率"] = cum_excess.iloc[-1]
    monthly_ic, ic_summary = Cal_IC(scores, account.monthly_open)
    return Report(summary, risk_summary, all_nav, all_returns, daily_excess, cum_excess,
                  monthly_ic, ic_summary, performance)


# %% 六、输出回测表和可逐股核对的调仓后持仓
def Save_Result(output_path, calendar, scores, groups, account, report, bench_name, audit):
    """沿用参考框架的工作表名称。所有收益率保留小数值，仅在展示时转成百分比。"""
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    output_path.mkdir(parents=True, exist_ok=True)
    assets_risk = report.summary.copy()
    assets_risk.loc[bench_name, report.risk_summary.columns] = report.risk_summary.loc[bench_name]
    assets_risk.loc[bench_name, "累计收益率"] = report.all_nav[bench_name].iloc[-1] - 1
    assets_risk.index.name = "组合"
    schedule = calendar.copy()
    schedule["有效股票数"] = [len(scores[d]) for d in calendar["调仓日期"]]
    for group in account.daily_assets.columns:
        schedule[group] = [len(groups[d][group]) for d in calendar["调仓日期"]]

    tables = {
        "总体绩效": report.performance.reset_index(),
        "资产与风险": assets_risk.reset_index(),
        "净值统计": report.all_nav.reset_index(),
        "每日总资产": account.daily_assets.reset_index(),
        "每日收益率": report.all_returns.reset_index(),
        "每日超额收益率": report.daily_excess.reset_index(),
        "累计超额收益率": report.cum_excess.reset_index(),
        "调仓日历": schedule,
        "月度换手率": account.monthly_turnover.reset_index(),
        "股票池筛选": audit,
        "冻结持仓": account.frozen,
        "月度IC": report.monthly_ic.reset_index(),
        "IC汇总": report.ic_summary.rename_axis("指标").reset_index(),
    }
    filename = output_path / "分组回测结果.xlsx"
    with pd.ExcelWriter(filename, engine="openpyxl") as writer:
        for name, frame in tables.items():
            frame = frame.rename(columns={"TRADE_DT": "交易日期"})
            frame.to_excel(writer, sheet_name=name, index=False)
            sheet = writer.sheets[name]
            sheet.freeze_panes = "B2"
            sheet.auto_filter.ref = sheet.dimensions
            sheet.sheet_view.showGridLines = False
            sheet.row_dimensions[1].height = 24
            for col, title in enumerate(frame.columns, 1):
                header = sheet.cell(1, col)
                header.font = Font(bold=True, color="FFFFFF")
                header.fill = PatternFill("solid", fgColor="224B61")
                header.alignment = Alignment(horizontal="center", vertical="center")
                fmt, width = "General", 16
                if title in {"交易日期", "信号日期", "调仓日期", "回撤谷底日", "建仓日", "下次调仓日"}:
                    fmt = "yyyy-mm-dd"
                elif title in {"期末资产（元）", "手续费总和（元）"} or name == "每日总资产":
                    fmt, width = "#,##0.00", 22
                elif title.endswith("(%)") or name == "月度换手率":
                    fmt, width = "0.00%", max(14, 2 * len(title) + 3)
                elif title == "换手率(年均)":
                    fmt, width = '0.00" 次"', 18
                elif title in {"累计收益率", "年化收益率", "年化波动率", "累计超额收益率",
                               "最大回撤", "正值占比"} or name.endswith("收益率"):
                    fmt = "0.00%"
                elif name in {"调仓日历", "股票池筛选"} or title in {"有效股票数", "有效期数", "持仓股数"}:
                    fmt, width = "#,##0", max(14, 2 * len(title) + 4)
                elif pd.api.types.is_numeric_dtype(frame[title]):
                    fmt = "0.0000"
                if name == "总体绩效":
                    width = max(width, 2 * len(title) + 3) if col > 1 else 14
                sheet.column_dimensions[get_column_letter(col)].width = width
                for row in range(2, len(frame) + 2):
                    cell = sheet.cell(row, col)
                    cell.number_format = fmt
                    if name == "总体绩效" and pd.isna(frame.iat[row - 2, col - 1]):
                        cell.value = None if frame.iat[row - 2, 0] == bench_name else "n.a."

    # 冻结仓位没有当期分数，单独标记，避免与选股名单混淆。
    rows = []
    frozen = account.frozen.set_index(["交易日期", "组别", "股票代码"])["状态"].to_dict()
    for signal_day, day in calendar.itertuples(index=False, name=None):
        positions = account.monthly_holdings[day.strftime("%Y-%m")]
        for group, codes in groups[day].items():
            for rank, code in enumerate(codes, 1):
                rows.append((signal_day, day, group, rank, code, scores[day].at[code],
                             account.monthly_open[day].at[code], positions[group].get(code, 0), "当期入选"))
            for code in sorted(positions[group].keys() - set(codes)):
                rows.append((signal_day, day, group, None, code, None, None, positions[group][code],
                             frozen[day, group, code]))
    details = pd.DataFrame(rows, columns=["信号日期", "调仓日期", "组别", "组内排名", "股票代码",
                                         "最终EP", "复权开盘价", "调仓后股数", "状态"])
    details["组内排名"] = details["组内排名"].astype("Int64")
    details.to_csv(output_path / "月度分组与持仓.csv", index=False, encoding="utf-8-sig")


# %% 七、保留手写版的四张图，运行结束后可在 Output 中查看
def Plot_Result(output_path, account, report, bench_name, base_day, initial_cash,
                annual_days, risk_free_rate, show=False):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.ticker import PercentFormatter
    from matplotlib import font_manager

    fonts = {font.name for font in font_manager.fontManager.ttflist}
    preferred = ["Arial Unicode MS", "PingFang SC", "Microsoft YaHei", "SimHei", "Noto Sans CJK SC"]
    plt.rcParams["font.family"] = [f for f in preferred if f in fonts] + ["sans-serif"]
    daily_assets, stale_counts = account.daily_assets, account.stale_counts
    group_num = len(daily_assets.columns)
    summary, risk_summary = report.summary, report.risk_summary
    cum_excess, index_cum = report.cum_excess, report.all_nav[bench_name] - 1
    monthly_ic, ic_summary = report.monthly_ic, report.ic_summary
    display_summary = pd.DataFrame({
        "期末资产（元）": summary["期末资产（元）"].map("{:,.2f}".format),
        "累计收益率": summary["累计收益率"].map("{:.2%}".format),
        "年化收益率": summary["年化收益率"].map("{:.2%}".format),
    })

    # 图 1 各组每日总资产
    fig, (ax, panel) = plt.subplots(1, 2, figsize=(16, 6.5), layout="constrained",
                                   gridspec_kw={"width_ratios": [2, 1]})
    colors = plt.get_cmap("tab10").colors * ((group_num + 9) // 10)

    for i in range(group_num):
        group = f"G{i + 1}"
        ax.plot(
            daily_assets.index,           # 横轴：交易日期
            daily_assets[group] / 10_000, # 纵轴：把元换算成万元
            color=colors[i],
            label=group,
            linewidth=1.45,
        )

    # 每组的初始资金参考线
    ax.axhline(initial_cash / group_num / 10_000, color="gray", linestyle="--", linewidth=0.9)

    ax.set_title("EP 月度分组 · 每日收盘总资产（复权价）")
    ax.set_xlabel("交易日期")
    ax.set_ylabel("总资产（万元）")

    # 每两个月显示一个日期，图例放在右侧，避免挡住曲线
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.margins(x=0.01, y=0.08)
    ax.grid(axis="y", alpha=0.22)
    panel.axis("off")
    panel.set_title(f"期末表现  |  {daily_assets.index[-1]:%Y-%m-%d}")

    rows = [[group + ("*" if stale_counts[group] else ""), *values]
            for group, values in display_summary.iterrows()]

    table = panel.table(cellText=rows, colLabels=["组别", *display_summary.columns],
                        cellLoc="right", colWidths=[.15, .33, .26, .26],
                        bbox=[0, .15, 1, .78], edges="horizontal")

    table.auto_set_font_size(False)
    table.set_fontsize(10)

    for cell in table.get_celld().values():
        cell.set_edgecolor("#dddddd")
        cell.set_linewidth(.5)
    for i in range(len(rows)):
        label = table[i + 1, 0].get_text()
        label.set_color(colors[i])
        label.set_weight("bold")

    if any(stale_counts.values()):
        panel.text(0, .07, "* 期末有持仓沿用最近有效复权收盘价。", transform=panel.transAxes)


    # 图2和图3共用的收益率坐标轴
    def format_return_axis(chart):
        chart.axhline(0, color="#738C9E", linestyle="--", linewidth=1)
        chart.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        # 从实际交易日中选取刻度，包含首尾两天。
        ticks = np.linspace(0, len(index_cum) - 1, min(8, len(index_cum)), dtype=int)
        chart.set_xticks(index_cum.index[ticks])
        chart.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
        chart.grid(axis="y", color="#DBE4ED", linewidth=0.8)
        chart.set_axisbelow(True)
        chart.spines[:].set_visible(False)
        chart.tick_params(length=0, pad=8, colors="#496477")
        chart.margins(x=0.01, y=0.13)


    # 只在画图时补上回测前一个交易日的零收益起点，不增加每日收益数据的行数。
    plot_returns = cum_excess.copy()
    plot_returns[bench_name] = index_cum
    if pd.notna(base_day):
        plot_returns.loc[base_day] = 0.0
        plot_returns = plot_returns.sort_index()

    period = f"{index_cum.index[0]:%Y-%m-%d} 至 {index_cum.index[-1]:%Y-%m-%d}"
    index_label = f"{bench_name}累计收益率  {index_cum.iloc[-1]:+.2%}"

    # 图2：中证800指数累计收益曲线
    fig2, ax2 = plt.subplots(figsize=(13, 5.8), layout="constrained")
    fig2.get_layout_engine().set(h_pad=0.22, w_pad=0.25)
    ax2.set_title(f"{bench_name}指数累计收益率", loc="left", fontsize=17, pad=20)
    ax2.set_title(f"{period}     期末 {index_cum.iloc[-1]:+.2%}", loc="right", color="#087B70", pad=20)
    ax2.plot(plot_returns.index, plot_returns[bench_name], color="#087B70", linewidth=2)
    ax2.fill_between(plot_returns.index, plot_returns[bench_name].to_numpy(), 0, color="#087B70", alpha=0.08)
    format_return_axis(ax2)

    # 标出区间内累计收益的最高点和最低点。
    for date, offset in [(index_cum.idxmax(), 14), (index_cum.idxmin(), -14)]:
        value = index_cum.loc[date]
        ax2.scatter(date, value, color="#087B70", edgecolors="white", zorder=3)
        ax2.annotate(f"{date:%Y-%m-%d}   {value:+.2%}", (date, value),
                     xytext=(0, offset), textcoords="offset points", ha="center", va="center")


    # 图3：各组累计超额收益曲线，颜色与总资产图相同
    fig3, (ax3, panel3) = plt.subplots(1, 2, figsize=(15, 6.5), layout="constrained",
                                       gridspec_kw={"width_ratios": [3, 1]})
    fig3.get_layout_engine().set(h_pad=0.24, w_pad=0.18)
    ax3.set_title(f"G1–G{group_num} 相对{bench_name}的累计超额收益率", loc="left", fontsize=16, pad=20)
    ax3.set_title(period, loc="right", color="#496477", pad=20)
    for i, group in enumerate(cum_excess.columns):
        ax3.plot(plot_returns.index, plot_returns[group], color=colors[i], linewidth=1.5, label=group)
    format_return_axis(ax3)
    ax3.set_xlabel(f"累计超额 = 组合净值 ÷ {bench_name}净值 − 1，虚线表示与指数持平", labelpad=14)

    # 右侧列出每组的期末收益，同时作为曲线图例。
    panel3.axis("off")
    panel3.set_title(index_label, color="#087B70", pad=20)
    rows3 = [
        [group, f"{summary.loc[group, '累计收益率']:+.2%}", f"{summary.loc[group, '累计超额收益率']:+.2%}"]
        for group in cum_excess.columns
    ]
    table3 = panel3.table(cellText=rows3, colLabels=["组别", "累计收益", "累计超额"],
                          colWidths=[0.24, 0.38, 0.38], bbox=[0, 0.04, 1, 0.92], edges="horizontal")
    table3.auto_set_font_size(False)
    table3.set_fontsize(11)
    for cell in table3.get_celld().values():
        cell.set_edgecolor("#DBE4ED")
        cell.set_linewidth(0.7)
    for i, group in enumerate(cum_excess.columns):
        table3[i + 1, 0].get_text().set_color(colors[i])
        table3[i + 1, 0].get_text().set_weight("bold")


    # 图4：左侧比较组合风险，右侧展示因子每月的预测表现
    fig4, (risk_panel, ic_panel) = plt.subplots(1, 2, figsize=(15.5, 7.3), layout="constrained",
                                                gridspec_kw={"width_ratios": [1.2, 1]})
    fig4.get_layout_engine().set(h_pad=0.25, w_pad=0.25)
    risk_panel.axis("off")
    ic_panel.axis("off")
    risk_panel.set_title("组合收益与风险", loc="left", fontsize=16, pad=16)
    risk_panel.set_title(period, loc="right", color="#496477", pad=16)
    ic_panel.set_title("行业与市值中性 EP 的月度 IC", loc="left", fontsize=16, pad=16)
    ic_panel.set_title(f"{len(monthly_ic)} 个完整持有期", loc="right", color="#496477", pad=16)


    def metric_table(panel, values, headers, widths, bbox):
        # 表头使用浅色底纹，数值只在展示时格式化。
        table = panel.table(cellText=values, colLabels=headers, cellLoc="center",
                            colWidths=widths, bbox=bbox)
        table.auto_set_font_size(False)
        table.set_fontsize(10.5)
        for (row, col), cell in table.get_celld().items():
            cell.set_edgecolor("#DFE7ED")
            cell.set_linewidth(0.6)
            if row == 0:
                cell.set_facecolor("#EAF1F6")
                cell.set_text_props(weight="bold", color="#23405A")
        return table


    risk_display = risk_summary.copy()
    for col in ["年化收益率", "年化波动率", "最大回撤"]:
        risk_display[col] = risk_summary[col].map("{:.2%}".format, na_action="ignore")
    risk_display["夏普比率"] = risk_summary["夏普比率"].map("{:.3f}".format, na_action="ignore")
    risk_display["回撤谷底日"] = risk_summary["回撤谷底日"].dt.strftime("%Y-%m-%d")
    risk_table = metric_table(risk_panel, risk_display.fillna("—").reset_index().values,
                              ["组合", *risk_display.columns], [.13, .17, .17, .15, .16, .22], [0, .12, 1, .86])
    for i, group in enumerate(risk_summary.index):
        risk_table[i + 1, 0].set_text_props(color=colors[i] if group != bench_name else "#23405A", weight="bold")
    risk_panel.text(0, .045, f"年化按 {annual_days} 个交易日，无风险利率 {risk_free_rate:.2%}。最大回撤从初始净值 1 开始计算。",
                    color="#496477", fontsize=10)

    # 横轴为建仓月份，最后一次建仓缺少下一调仓日的开盘价，不纳入 IC。
    ax4 = ic_panel.inset_axes([.08, .47, .91, .45])
    ic_colors = ["#106E69", "#5974B2"]
    if monthly_ic.empty:
        ax4.axis("off")
        ax4.text(.5, .5, "至少需要两个调仓日才能计算月度 IC", ha="center")
    else:
        x_month = np.arange(len(monthly_ic))
        ax4.bar(x_month - .19, monthly_ic["IC"], width=.38, color=ic_colors[0], label="IC")
        ax4.bar(x_month + .19, monthly_ic["Rank IC"], width=.38, color=ic_colors[1], label="Rank IC")
        ax4.set_xticks(x_month, monthly_ic.index.strftime("%Y-%m"), rotation=40, ha="right", fontsize=9)
        ax4.axhline(0, color="#738C9E", linewidth=1)
        ax4.set_axisbelow(True)
        ax4.grid(axis="y", color="#DFE7ED")
        ax4.spines[:].set_visible(False)
        ax4.tick_params(length=0, colors="#496477")
        ax4.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False)

    ic_display = ic_summary.copy()
    for col in ["均值", "标准差", "ICIR"]:
        ic_display[col] = ic_summary[col].map("{:.4f}".format, na_action="ignore")
    ic_display["正值占比"] = ic_summary["正值占比"].map("{:.1%}".format, na_action="ignore")
    ic_table = metric_table(ic_panel, ic_display.fillna("—").reset_index().values,
                            ["指标", *ic_display.columns], [.18, .16, .16, .16, .18, .16], [0, .12, 1, .20])
    for i, color in enumerate(ic_colors):
        ic_table[i + 1, 0].set_text_props(color=color, weight="bold")
    ic_panel.text(0, .045, "按建仓月统计，期末停牌沿用前收盘价。ICIR 未年化。",
                  color="#496477", fontsize=10)

    charts = [
        (fig, f"G1-G{group_num}每日总资产"),
        (fig2, f"{bench_name}指数累计收益曲线"),
        (fig3, f"G1-G{group_num}相对{bench_name}累计超额收益曲线"),
        (fig4, "组合风险与月度IC"),
    ]
    for chart, title in charts:
        chart.savefig(output_path / (title + ".png"), dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    for chart, _ in charts:
        plt.close(chart)
