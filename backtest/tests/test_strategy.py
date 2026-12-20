"""用小样本验证调仓日期、分组、交易和收益。无需加载完整行情。"""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

import Factor
import Function as fn


class TestStrategy(unittest.TestCase):
    def test_signal_uses_previous_calendar_day(self):
        # 4 月 1 日是周一。周五和周一的 EP 排名都与周日相反。
        days = pd.to_datetime(["2024-03-29", "2024-03-31", "2024-04-01"])
        calendar = fn.Load_Calender(pd.DataFrame({"TRADE_DT": days[2:]}))
        factor = pd.DataFrame({
            "TRADE_DT": days.repeat(2), "S_INFO_WINDCODE": ["A", "B"] * 3,
            "EP": [1, 2, 2, 1, 1, 2],
        })
        market = factor.drop(columns="EP").assign(S_VAL_MV=100)
        industry = pd.DataFrame({
            "S_INFO_WINDCODE": ["A", "B"], "industriesname": "行业一",
            "entry_dt": days[0], "remove_dt": pd.NaT,
        })
        pool = {days[2]: {"A", "B"}}
        groups, _ = fn.Cal_Signal(calendar, factor, market, industry, pool, 2)
        self.assertEqual(groups[days[2]], {"G1": ["B"], "G2": ["A"]})
        # A 在周五和周一有值，周日缺值或整行缺失时，这次只有 B 参与打分。
        missing = (factor.TRADE_DT == days[1]) & (factor.S_INFO_WINDCODE == "A")
        factor.loc[missing, "EP"] = np.nan
        for sample in (factor, factor.loc[~missing]):
            groups, scores = fn.Cal_Signal(calendar, sample, market, industry, pool, 1)
            self.assertEqual(groups[days[2]], {"G1": ["B"]})
            self.assertEqual(scores[days[2]].index.tolist(), ["B"])

    def test_missing_ep_is_not_filled(self):
        df = pd.DataFrame({
            "trade_dt": ["2024-01-03", "2024-01-01", "2024-01-02", "2024-01-01",
                         "2024-01-04", "2024-01-02", "2024-01-03"],
            "s_info_windcode": ["A", "A", "A", "B", "A", "B", "B"],
            "s_val_pe_ttm": [None, 10, 0, None, 20, -20, np.inf],
        })
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ep.csv"
            df.to_csv(path, index=False)
            result = Factor.Cal_Factor(path)
        a = result.loc[result.S_INFO_WINDCODE == "A", "FACTOR"]
        b = result.loc[result.S_INFO_WINDCODE == "B", "FACTOR"]
        np.testing.assert_allclose(a, [.1, np.nan, np.nan, .05], equal_nan=True)
        np.testing.assert_allclose(b, [np.nan, -.05, np.nan], equal_nan=True)

    def test_daily_pool_six_months_st_and_halts(self):
        # 8 月 31 日上市，闰年 2 月 29 日刚满六个月。未满、缺失都不打分。
        days = pd.to_datetime(["2024-02-28", "2024-02-29", "2024-03-01", "2024-03-04"])
        calendar = pd.DataFrame({"信号日期": days - pd.Timedelta(days=1), "调仓日期": days})
        codes = list("ABCDEF")
        price = pd.DataFrame({"TRADE_DT": days.repeat(len(codes)),
                              "S_INFO_WINDCODE": codes * len(days), "S_DQ_TRADESTATUS": "交易"})
        price.loc[(price.TRADE_DT == days[1]) & (price.S_INFO_WINDCODE == "C"), "S_DQ_TRADESTATUS"] = "停牌"
        listings = pd.Series(pd.to_datetime(["2023-08-31", "2020-01-01", "2020-01-01",
                                           "2020-01-01", "2020-01-01", None]), index=codes)
        st = pd.DataFrame({"S_INFO_WINDCODE": ["B", "B", "D"],
                           "ENTRY_DT": pd.to_datetime(["2023-01-01", "2024-02-29", "2023-06-01"]),
                           "REMOVE_DT": pd.to_datetime(["2023-01-02", "2024-03-01", None])})
        pool, _ = fn.Cal_Sift(price, calendar, listings, st)
        self.assertEqual(pool[days[0]], {"B", "C", "E"})
        self.assertEqual(pool[days[1]], {"E"})
        self.assertEqual(pool[days[2]], {"A", "E"})
        self.assertEqual(pool[days[3]], {"A", "B", "C", "E"})

    def test_joint_ols(self):
        stocks = pd.DataFrame({"EP": [1., 2., 3., 10., 4., 6., 100., 8.],
                               "S_VAL_MV": [10., 30., 40., 90., 8., 15., 50., 70.],
                               "industriesname": ["甲"] * 4 + ["乙"] * 4})
        result = fn.Get_Residual(fn.Mad_Standard(stocks))
        # 直接用带截距和一个行业虚拟变量的方程独立复核。
        def z(s):
            median = np.median(s)
            w = 5 * np.median(abs(s - median))
            v = np.clip(s, median - w, median + w)
            return (v - np.mean(v)) / np.std(v)
        y = z(stocks.EP.to_numpy())
        x = np.column_stack((np.ones(8), z(np.log(stocks.S_VAL_MV.to_numpy())), np.arange(8) >= 4))
        expected = y - x @ np.linalg.solve(x.T @ x, x.T @ y)
        np.testing.assert_allclose(result["最终EP"], expected, atol=1e-12)
        np.testing.assert_allclose(x.T @ result["最终EP"], 0, atol=1e-12)

    def test_group_ties(self):
        stocks = pd.DataFrame({"S_INFO_WINDCODE": ["C", "B", "A"], "最终EP": [2, 1, 1]})
        self.assertEqual(fn.Cal_Stratify(stocks, 2), {"G1": ["A", "B"], "G2": ["C"]})

    def test_sell_then_buy_with_costs(self):
        # 卖掉 10 股 A 后剩 99.80 元，买 B 需含手续费，最多买 9 股。
        positions = {"A": 10}
        cash = fn.Rebalance(["B"], positions, 0, {"A": 10, "B": 10}, .001, .002)
        self.assertEqual(positions, {"B": 9})
        self.assertAlmostEqual(cash, 9.71)

    def test_actual_fees_include_initial_buys_and_exclude_frozen_positions(self):
        days = pd.to_datetime(["2024-01-02", "2024-02-01"])
        prices = pd.DataFrame({
            "TRADE_DT": days.repeat(3), "S_INFO_WINDCODE": list("ABC") * 2,
            "S_DQ_ADJOPEN": 10., "S_DQ_ADJCLOSE": 10.,
            "S_DQ_TRADESTATUS": ["交易"] * 5 + ["停牌"],
        })
        groups = {days[0]: {"G1": ["A"], "G2": ["C"]}, days[1]: {"G1": ["B"], "G2": []}}
        account = fn.Back_Testing(prices, groups, 202, .001, .002)
        # 每组 101 元，首月各买 100 元。次月 G1 卖 100 元再买 100 元，G2 停牌。
        self.assertAlmostEqual(account.total_fees["G1"], .4)
        self.assertAlmostEqual(account.total_fees["G2"], .1)
        np.testing.assert_allclose(account.daily_assets.iloc[-1], [100.6, 100.9])
        scores = {days[0]: pd.Series({"A": 1., "C": 2.})}
        result = fn.Cal_Performance(account, scores, pd.Series([0., 0.], index=days), "指数", 202, 252, .02)
        self.assertEqual(result.performance.columns[-1], "手续费总和（元）")
        np.testing.assert_allclose(result.performance.iloc[:, -1], [.4, .1, np.nan], equal_nan=True)

    def test_hold_between_monthly_opens(self):
        days = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-02-01"])
        prices = pd.DataFrame({
            "TRADE_DT": days.repeat(2), "S_INFO_WINDCODE": ["A", "B"] * 3,
            "S_DQ_ADJOPEN": [10, 10, 11, 10, 14, 7],
            "S_DQ_ADJCLOSE": [11, 9, 12, 5, 15, 6],
            "S_DQ_TRADESTATUS": "交易",
        })
        groups = {days[0]: {"G1": ["A"]}, days[2]: {"G1": ["B"]}}
        account = fn.Back_Testing(prices, groups, 100, 0, 0)
        self.assertEqual(account.daily_assets["G1"].tolist(), [110, 120, 120])
        self.assertEqual(account.monthly_holdings["2024-01"]["G1"], {"A": 10})
        self.assertEqual(account.monthly_holdings["2024-02"]["G1"], {"B": 20})
        # 调仓前总资产按开盘价重估为 140 元，卖出 140 元再买入 140 元。
        self.assertEqual(account.monthly_turnover.G1.tolist(), [0., 2.])
        scores = {days[0]: pd.Series({"A": 1., "B": 2.})}
        ic, summary = fn.Cal_IC(scores, account.monthly_open)
        self.assertEqual(len(ic), 1)
        self.assertAlmostEqual(ic.iloc[0]["IC"], -1)
        self.assertEqual(summary.loc["IC", "有效期数"], 1)

    def test_suspension_freezes_shares_and_capital(self):
        days = pd.to_datetime(["2024-01-02", "2024-01-31", "2024-02-01", "2024-02-02", "2024-03-01"])
        # 停牌日即使带有异常报价，也不能改变估值、虚构成交或重复分配资金。
        prices = pd.DataFrame({
            "TRADE_DT": days.repeat(3), "S_INFO_WINDCODE": list("ABC") * 5,
            "S_DQ_ADJOPEN": [10, 10, 10, 91, 10, 10, 92, 10, 10, 14, 10, 10, 14, 10, 10],
            "S_DQ_ADJCLOSE": [12, 10, 10, 99, 10, 10, 98, 10, 10, 14, 10, 10, 14, 10, 10],
            "S_DQ_TRADESTATUS": ["交易"] * 3 + ["停牌", "交易", "交易"] * 2 + ["交易"] * 6,
        })
        groups = {days[0]: {"G1": ["A", "B"]}, days[2]: {"G1": ["C"]}, days[4]: {"G1": ["C"]}}
        account = fn.Back_Testing(prices, groups, 100, .0, .0)
        self.assertEqual(account.daily_assets.G1.tolist(), [110, 110, 110, 120, 120])
        self.assertEqual(account.monthly_holdings["2024-02"]["G1"], {"A": 5, "C": 5})
        self.assertEqual(account.monthly_holdings["2024-03"]["G1"], {"C": 12})
        self.assertEqual(account.monthly_open[days[2]]["A"], 12)
        self.assertEqual(account.frozen["估值单价"].tolist(), [12, 12])
        # 冻结的 A 在 2 月仍计入总资产，3 月卖出时才计入成交额。
        np.testing.assert_allclose(account.monthly_turnover.G1, [0, 100 / 110, 140 / 120])

    def test_turnover_with_fees_and_missing_quotes(self):
        # A 缺行情，B 卖出 100 元，C 扣费后只能买 90 元，调仓前另有 0.1 元现金。
        before, after = {"A": 5, "B": 10}, {"A": 5, "C": 9}
        self.assertAlmostEqual(fn.Cal_TurnOver(
            before, after, .1, {"B": 10, "C": 10}, {"A": 12}
        ), 190 / 160.1)

    def test_performance_relative_nav_and_win_rate(self):
        # 用 4 天模拟一年。第 2、4 日持平，第 1 日落后，第 3 日跑赢。
        days = pd.to_datetime(["2024-01-30", "2024-01-31", "2024-02-01", "2024-02-02"])
        prices = pd.DataFrame({
            "TRADE_DT": days, "S_INFO_WINDCODE": "A", "S_DQ_TRADESTATUS": "交易",
            "S_DQ_ADJOPEN": [8, 6, 6, 9], "S_DQ_ADJCLOSE": [6, 6, 9, 9],
        })
        groups = {days[0]: {"G1": ["A"]}, days[2]: {"G1": ["A"]}}
        account = fn.Back_Testing(prices, groups, 80, 0, 0)
        benchmark = pd.Series([-.125, 0, .25, 0], index=days)
        scores = {days[0]: pd.Series({"A": 1.})}
        perf = fn.Cal_Performance(account, scores, benchmark, "基准", 80, 4, 0).performance
        self.assertEqual(perf.shape, (2, 18))
        self.assertEqual(perf.index.tolist(), ["G1", "基准"])
        # 期末净值 9/8 和 35/32，组合首日回撤 25%，相对净值首日为 6/7。
        r, b, e = 1 / 8, 3 / 32, 1 / 35
        vol, bench_vol, rel_vol = [
            np.std(series, ddof=1) * 2
            for series in ([-.25, 0, .5, 0], [-.125, 0, .25, 0], [-1 / 7, 0, .2, 0])
        ]
        np.testing.assert_allclose(perf.loc["G1"], [
            r, b, e, vol, bench_vol, rel_vol, -.25, -.125, -1 / 7,
            .25 / vol, .125 / bench_vol, e / rel_vol, r / .25, b / .125, e * 7, .5, 0, 0,
        ])
        benchmark_row = perf.loc["基准"].dropna()
        self.assertEqual(benchmark_row.index.tolist(), [
            "年化收益(%)", "年化波动(%)", "最大回撤(%)", "夏普比率", "收益回撤比",
        ])
        np.testing.assert_allclose(benchmark_row, [b, bench_vol, -.125, .125 / bench_vol, b / .125])

    def test_undefined_ratios_and_annual_turnover(self):
        returns = pd.DataFrame({"G1": [0., 0.], "基准": [0., 0.]})
        risk = fn.PerfStatis(returns, returns + 1, 252, .02)
        relative = returns[["G1"]]
        turnover = pd.DataFrame({"G1": [0., 1.5]})
        perf = fn.Cal_GroupPerformance(risk, "基准", relative + 1, relative, turnover, 252)
        self.assertTrue(perf.loc["G1", "夏普比率":"胜率(%)"].isna().all())
        self.assertEqual(perf.at["G1", "换手率(年均)"], 9)
        self.assertEqual(perf.at["G1", "超额最大回撤(%)"], 0)


if __name__ == "__main__":
    unittest.main()
