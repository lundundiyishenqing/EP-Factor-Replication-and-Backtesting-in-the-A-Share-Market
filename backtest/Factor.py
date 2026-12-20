"""从本地衍生指标表生成 EP，供 Framework_test.py 读取。"""

from pathlib import Path

import numpy as np
import pandas as pd


# %% 目录相对于本文件。原始 CSV 保留在「笔试」目录，两个版本共用。
Root = Path(__file__).resolve().parent
DataPath = Root.parent
InputPath = Root / "Input"
OutputPath = Root / "Output"
IndicatorFile = DataPath / "AShareEODDerivativeIndicator" / "eodde.csv"
FactorFile = InputPath / "Factor.pkl"


# %% 生成日期、股票代码、因子值三列长表
def Cal_Factor(indicator_file=IndicatorFile):
    """保留原始表所有日期，包括周末、节假日和没有有效 PE 的记录。"""
    data = pd.read_csv(
        indicator_file, encoding="utf-8", parse_dates=["trade_dt"],
        usecols=["trade_dt", "s_info_windcode", "s_val_pe_ttm"],
        dtype={"s_info_windcode": "category"},
    )
    data.columns = data.columns.str.upper()
    pe = pd.to_numeric(data["S_VAL_PE_TTM"], errors="coerce")
    # 先算原始 EP。无效 PE 和无穷大的倒数均视为缺失，负 PE 仍可计算。
    ep = 1 / pe.where(np.isfinite(pe) & pe.ne(0))
    data["FACTOR"] = ep.where(np.isfinite(ep))
    # 缺失保留为 NaN，仅在该期打分时剔除，不能拿过去的 EP 代替。
    data.sort_values("TRADE_DT", kind="stable", inplace=True, ignore_index=True)
    return data[["TRADE_DT", "S_INFO_WINDCODE", "FACTOR"]]


def main():
    factor = Cal_Factor()
    InputPath.mkdir(parents=True, exist_ok=True)
    factor.to_pickle(FactorFile)
    print(f"已生成 {FactorFile}，共 {len(factor):,} 条记录。")


if __name__ == "__main__":
    main()
