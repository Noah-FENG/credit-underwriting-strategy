"""征信明细的逾期分档、滚动率和 vintage 曲线（阶段 3c）。

数据是申请人在外部征信 A 上的历史合同（大多是其他机构的贷款），不是本项目要预测的那笔贷款。
用它回答建模前就该定下来的两个问题：坏样本定义成逾期多少天，表现期取多长。
"""
import duckdb
import numpy as np
import pandas as pd

from config import (BUREAU_CONTRACTS_FILE, BUREAU_MONTHLY_FILES, BUREAU_TRANSITIONS_FILE, COHORT_MONTHS,
                    DPD_BUCKET_WIDTH, DPD_BUCKETS, RAW_DIR, START_GAP_MONTHS, TECHNICAL_DPD)
from src.data import read_sql, run_sql


def dpd_bucket(dpd) -> np.ndarray:
    """逾期天数 -> 档位编号：0 = M0，1 = M1（1–30 天），2 = M2，3 = M3，4 = M4+（90 天以上）。缺失为 NaN。

    建表时实际分档的是 sql/50_bureau_monthly.sql 里的同一个公式（档宽、档数由 create_monthly_view 传进去），
    这里是 Python 版，方便单独调用；测试会用 SQL 那份和它对照。
    """
    dpd = np.asarray(dpd, dtype=float)
    return np.minimum(np.ceil(np.clip(dpd, 0, None) / DPD_BUCKET_WIDTH), len(DPD_BUCKETS) - 1)


# --- 从原始表建合同表和转移次数表（DuckDB，一次处理一个 depth 2 文件）---

def create_monthly_view(con: duckdb.DuckDBPyConnection, monthly_file: str, **paths) -> None:
    """在 con 上建 bureau_monthly 视图：一个 depth 2 文件里 train 申请的逐月记录。

    paths 可以换掉数据目录（raw_dir、processed_dir），测试时用临时目录；不给就用 config 里的目录。
    """
    con.sql(read_sql("50_bureau_monthly.sql", monthly_file=monthly_file, bucket_width=DPD_BUCKET_WIDTH,
                     max_bucket=len(DPD_BUCKETS) - 1, **paths))


def primary_copy(contracts: pd.DataFrame) -> pd.Series:
    """同一份合同（指纹相同）出现在多笔申请里时，只把观察期最长的那条标为 True。"""
    # 同一个人多次申请，后一次申请的征信报告里这份合同的历史更长，留那一条。
    # 极少数情况下同一笔申请里有两条指纹、观察期都相同的合同，按 status、合同编号排定，保证每次重跑选中的是同一条。
    order = contracts.sort_values(["fingerprint", "last_ym", "case_id", "status", "contract"],
                                  ascending=[True, False, False, True, True])
    return ~order["fingerprint"].duplicated().reindex(contracts.index)


def build_bureau_contracts() -> pd.DataFrame:
    """每份征信合同一行，加上样本标记，写到 BUREAU_CONTRACTS_FILE。

    clean：分期贷款，申请前 COHORT_MONTHS 个月内开户，且第一条还款记录在开户当月或次月
           （历史从 MOB 1 开始、没被截断，也不会因为合同存续多久而被挑掉）。
    in_sample：clean 里去掉重复出现的合同。vintage 和滚动率都只用 in_sample。
    """
    con = duckdb.connect()
    parts = []
    for name in BUREAU_MONTHLY_FILES:
        create_monthly_view(con, name)
        parts.append(run_sql("51_bureau_contracts.sql", con))
    # DuckDB 多线程执行，返回的行序每次可能不同；排好序再写，重跑得到的文件才完全一样
    contracts = pd.concat(parts).sort_values(["case_id", "contract", "status"], ignore_index=True)
    # DuckDB 把带空值的整数列转成 pandas 的可空整数，统一换成浮点，空值为 NaN
    nullable = [c for c in contracts.columns if c.startswith("first_mob_")] + ["start_ym"]
    contracts[nullable] = contracts[nullable].astype("float64")
    contracts["n_mob"] = contracts["last_ym"] - contracts["first_ym"] + 1
    contracts["start_gap"] = contracts["first_ym"] - contracts["start_ym"]
    contracts["months_before_decision"] = contracts["decision_ym"] - contracts["first_ym"]
    contracts["clean"] = ((contracts["product"] == "instalment")
                          & contracts["start_gap"].between(*START_GAP_MONTHS)
                          & (contracts["months_before_decision"] <= COHORT_MONTHS)).astype(bool)
    contracts["in_sample"] = primary_copy(contracts[contracts["clean"]]).reindex(contracts.index, fill_value=False)
    contracts.to_parquet(BUREAU_CONTRACTS_FILE, index=False)
    return contracts


def build_transitions() -> pd.DataFrame:
    """in_sample 合同相邻两个月的分档转移次数（from_bucket、to_bucket、technical、n），写到 BUREAU_TRANSITIONS_FILE。"""
    con = duckdb.connect()
    parts = []
    for name in BUREAU_MONTHLY_FILES:
        create_monthly_view(con, name)
        parts.append(run_sql("52_bureau_transitions.sql", con, contracts_file=BUREAU_CONTRACTS_FILE.as_posix(),
                             technical_dpd=TECHNICAL_DPD))
    counts = (pd.concat(parts, ignore_index=True)
                .groupby(["from_bucket", "to_bucket", "technical"], as_index=False)["n"].sum())
    counts.to_csv(BUREAU_TRANSITIONS_FILE, index=False)
    return counts


def column_pairing() -> pd.DataFrame:
    """depth 2（0–7 号文件）里年、月、逾期天数各列同时非空的组合和行数，用来核实列怎么配对。"""
    files = "[" + ", ".join(f"'{(RAW_DIR / f).as_posix()}'" for f in BUREAU_MONTHLY_FILES) + "]"
    return run_sql("53_bureau_column_pairing.sql", files=files)


def load_bureau_contracts(columns: list[str] | None = None) -> pd.DataFrame:
    return pd.read_parquet(BUREAU_CONTRACTS_FILE, columns=columns)


def load_transitions() -> pd.DataFrame:
    return pd.read_csv(BUREAU_TRANSITIONS_FILE)


# --- 滚动率 ---

def roll_rate_matrix(counts: pd.DataFrame) -> pd.DataFrame:
    """转移次数（from_bucket、to_bucket、n）-> 滚动率矩阵：行是本月所在档，列是下月所在档，每行加起来是 1。"""
    k = range(len(DPD_BUCKETS))
    table = (counts.groupby(["from_bucket", "to_bucket"])["n"].sum().unstack(fill_value=0)
                   .reindex(index=k, columns=k, fill_value=0))
    matrix = table.div(table.sum(axis=1), axis=0)
    matrix.index = pd.Index(DPD_BUCKETS, name="this month")
    matrix.columns = pd.Index(DPD_BUCKETS, name="next month")
    return matrix


def roll_summary(matrix: pd.DataFrame) -> pd.DataFrame:
    """每一档下个月的去向：治愈（回 M0）、好转但没回 M0、不变、恶化。

    不可能发生的去向记 NaN：M0 谈不上治愈和好转，M1 一好转就是回到 M0，M4+ 不会再恶化。
    """
    v = matrix.to_numpy()
    last = len(v) - 1
    rows = [{"cure": v[i, 0] if i > 0 else np.nan,
             "improve": v[i, 1:i].sum() if i > 1 else np.nan,
             "stay": v[i, i],
             "worse": v[i, i + 1:].sum() if i < last else np.nan}
            for i in range(len(v))]
    return pd.DataFrame(rows, index=matrix.index)


def progression_table(contracts: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """首次进入 M1 / M2 / M3 的合同，之后 horizon 个月内滚到 M4+（90 天以上）的累计比例。

    和 vintage 曲线用同一个估计（cumulative_incidence），只是时钟从进入那个月起算：
    结清的合同是"好"的结局，还在还款、没观察满 horizon 个月的是删失。
    不能只挑"结局看得清"的合同：观察期短的合同里，滚到了的会被算进来、没滚到的会被扔掉，比例会偏高。
    n 是进入过这一档的合同数。从更好的档直接跳到 M4+ 的合同，也算进入了中间的档、当月就到了 M4+。
    """
    worst = len(DPD_BUCKETS) - 1
    rows = []
    for k in range(1, worst):
        g = contracts[contracts[f"first_mob_m{k}"].notna()]
        entry = g[f"first_mob_m{k}"]
        # 进入当月记为第 1 个月，所以"之后 horizon 个月内" = 到第 horizon + 1 个月为止
        cif = cumulative_incidence(g[f"first_mob_m{worst}"] - entry + 1, g["n_mob"] - entry + 1,
                                   g["status"] == "closed", max_mob=horizon + 1, min_at_risk=0)
        rows.append({"entered": DPD_BUCKETS[k], "n": len(g), "rate": cif["cum_bad_rate"].iloc[-1]})
    return pd.DataFrame(rows).set_index("entered")


# --- vintage ---

def cumulative_incidence(event_mob, last_mob, closed, max_mob: int, min_at_risk: int = 1) -> pd.DataFrame:
    """到每个账龄月为止"曾经变坏"的累计比例（Aalen-Johansen 估计），以及每月还在观察的合同数。

    event_mob：第一次变坏的账龄月，从没变坏为 NaN；last_mob：观察到的最后一个账龄月；closed：是否已结清。
    两种提前退出要分开处理，否则曲线会偏：
    - 已结清的合同以后不会再变坏，是"好"的结局（竞争事件），计入累计比例的分母；
    - 还在还款、只观察到申请日的合同是删失，看不到的月份不能当成好，从风险集里退出。
    每个月只在仍在观察、还没变坏的合同里算本月新变坏的比例，再乘上"走到这个月还没结局"的概率逐月累加。
    没有删失时，结果就等于"到 MOB m 为止变坏的合同数 / 合同总数"。
    """
    event = np.nan_to_num(np.asarray(event_mob, dtype=float), nan=np.inf)
    last = np.minimum(np.asarray(last_mob, dtype=int), max_mob + 1)
    closed = np.asarray(closed, dtype=bool)
    size = max_mob + 2

    bad = np.bincount(event[event <= max_mob].astype(int), minlength=size)[1:max_mob + 1]
    no_event = event > last
    closed_out = np.bincount(last[no_event & closed], minlength=size)[1:max_mob + 1]
    censored = np.bincount(last[no_event & ~closed], minlength=size)[1:max_mob + 1]

    exits = bad + closed_out + censored
    at_risk = len(event) - np.concatenate([[0], np.cumsum(exits)[:-1]])
    with np.errstate(divide="ignore", invalid="ignore"):
        hazard_bad = np.where(at_risk > 0, bad / at_risk, 0.0)
        hazard_close = np.where(at_risk > 0, closed_out / at_risk, 0.0)
    still_open = np.concatenate([[1.0], np.cumprod(1 - hazard_bad - hazard_close)[:-1]])
    cif = np.cumsum(still_open * hazard_bad)
    cif = np.where(at_risk >= min_at_risk, cif, np.nan)
    return pd.DataFrame({"cum_bad_rate": cif, "at_risk": at_risk}, index=pd.RangeIndex(1, max_mob + 1, name="mob"))


def vintage_curve(contracts: pd.DataFrame, bucket: int, max_mob: int, by: str | None = None,
                  min_at_risk: int = 1) -> pd.DataFrame:
    """累计"曾经进入 bucket 档及以上"的比例随账龄的变化：行是 MOB 1..max_mob，每个 by 分组一列。

    需要的列：first_mob_m{bucket}、n_mob（观察到的最后一个账龄月）、status。算法见 cumulative_incidence。
    某组某月还在观察的合同少于 min_at_risk 时记为 NaN。
    """
    groups = contracts.groupby(by) if by else [("all", contracts)]
    curves = {name: cumulative_incidence(g[f"first_mob_m{bucket}"], g["n_mob"], g["status"] == "closed",
                                         max_mob, min_at_risk)["cum_bad_rate"]
              for name, g in groups}
    return pd.DataFrame(curves)


def main() -> None:
    contracts = build_bureau_contracts()
    counts = build_transitions()
    print(f"{BUREAU_CONTRACTS_FILE.name}: {len(contracts):,} contracts, {contracts['in_sample'].sum():,} in sample; "
          f"{BUREAU_TRANSITIONS_FILE.name}: {counts['n'].sum():,} month-to-month transitions")


if __name__ == "__main__":
    main()
