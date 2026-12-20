"""EP 月度选股回测主程序。默认因子缺失或过期时自动重新生成。"""

from pathlib import Path

import Factor
import Function as fn
from Factor import DataPath, InputPath, OutputPath


# %% 1. 设置参数
StartDate, EndDate = "2024-01-01", "2025-02-28"
BenchIndices, BenchName = "000906.SH", "中证800"
GroupNum = 10
InitialCash = 10_000_000_000       # 十组共用的初始资金总额，建仓前平分
BuyFee, SellFee = 0.001, 0.002
AnnualDays, RiskFreeRate = 252, 0.02
Local = True                       # 复用未过期的行情、市值和行业缓存
ShowPlot = False                   # 默认保存四张图，改成 True 同时弹窗
Factor_file = InputPath / "Factor.pkl"
Calender_file = InputPath / "调仓日期（月频）.xlsx"   # None 表示每次从行情推算
ListDate_file = InputPath / "ListDate.csv"
ST_file = InputPath / "ST.csv"


def main():
    # %% 2. 因子、股票行情、市值、行业和基准
    # 因子算法或源数据更新后刷新默认文件，避免继续使用曾向前填充的 EP。
    if Factor_file == Factor.FactorFile and (
        not Factor_file.exists() or Factor_file.stat().st_mtime_ns < max(
            Path(Factor.__file__).stat().st_mtime_ns, Factor.IndicatorFile.stat().st_mtime_ns
        )
    ):
        Factor.main()
    print("读取因子、股票行情与基准……")
    factor = fn.Load_Factor(Factor_file)
    history, market, industry = fn.Load_LocalData(DataPath, OutputPath, local=Local)
    index_return, base_day = fn.Load_Return(
        DataPath / "AIndexEODPrices.csv", BenchIndices, StartDate, EndDate
    )

    # %% 3. 保留停牌行情用于持仓估值，只在当期打分时筛掉不合格股票。
    listings, st = fn.Load_StockInfo(ListDate_file, ST_file)
    price = history.loc[history["TRADE_DT"].between(StartDate, EndDate)]
    calendar = fn.Load_Calender(price, Calender_file)
    pool, audit = fn.Cal_Sift(history, calendar, listings, st)

    # %% 4. 各期做一次市值和行业联合回归，按残差升序分组。
    groups, scores = fn.Cal_Signal(calendar, factor, market, industry, pool, GroupNum)
    audit["有效得分数"] = [len(scores[day]) for day in calendar["调仓日期"]]
    print(audit.to_string(index=False))

    # %% 5. 每组独立记账，调仓日开盘先卖后买，每日收盘估值
    account = fn.Back_Testing(price, groups, InitialCash, BuyFee, SellFee)

    # %% 6. 分组绩效、基准、手续费、月度 IC 和 Rank IC
    report = fn.Cal_Performance(
        account, scores, index_return, BenchName, InitialCash, AnnualDays, RiskFreeRate
    )
    formats = {key: "{:.2%}".format for key in report.performance if key.endswith("(%)")}
    formats["手续费总和（元）"] = "{:,.2f}".format
    print(report.performance.to_string(formatters=formats, float_format="{:.4f}".format, na_rep=""))
    print(report.ic_summary.to_string())

    # %% 7. 保存 Excel、逐股持仓和手写版四张图
    fn.Save_Result(OutputPath, calendar, scores, groups, account, report, BenchName, audit)
    fn.Plot_Result(OutputPath, account, report, BenchName, base_day, InitialCash,
                   AnnualDays, RiskFreeRate, show=ShowPlot)
    print(f"已完成 {len(account.daily_assets)} 个交易日的回测，结果保存至 {OutputPath}")
    return account, report


if __name__ == "__main__":
    main()
