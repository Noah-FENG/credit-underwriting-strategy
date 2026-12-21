"""vintage.py 的测试：用几份玩具合同和手算结果对照。"""
import duckdb
import numpy as np
import pandas as pd
import pytest

from src.vintage import (create_monthly_view, cumulative_incidence, dpd_bucket, primary_copy, progression_table,
                         roll_rate_matrix, roll_summary, vintage_curve)


def test_dpd_bucket_edges():
    dpd = [np.nan, -3, 0, 1, 5, 30, 31, 60, 61, 90, 91, 400]
    expected = [np.nan, 0, 0, 1, 1, 1, 2, 2, 3, 3, 4, 4]
    np.testing.assert_array_equal(dpd_bucket(dpd), expected)


def test_sql_buckets_match_dpd_bucket(tmp_path):
    # 建表时实际分档的是 sql/50 里的公式：在临时目录里造一笔申请、一份合同，用同一组边界值和 dpd_bucket 对照
    dpd = [-3.0, 0, 1, 5, 30, 31, 60, 61, 90, 91, 400]
    raw, processed = tmp_path / "raw", tmp_path / "processed"
    raw.mkdir()
    processed.mkdir()
    pd.DataFrame({"case_id": [1], "split": ["train"]}).to_parquet(processed / "model_table.parquet")
    pd.DataFrame({"case_id": [1], "date_decision": ["2020-12-15"]}).to_parquet(raw / "train_base.parquet")
    n = len(dpd)
    pd.DataFrame({"case_id": 1, "num_group1": range(n),                      # 活跃合同那组列有值
                  "pmts_year_1139T": 2020.0, "pmts_month_158T": 1.0, "pmts_dpd_1073P": dpd,
                  "pmts_year_507T": np.nan, "pmts_month_706T": np.nan, "pmts_dpd_303P": np.nan,
                  }).to_parquet(raw / "monthly.parquet")
    con = duckdb.connect()
    create_monthly_view(con, "monthly.parquet", raw_dir=raw.as_posix(), processed_dir=processed.as_posix())
    out = con.sql("select contract, bucket from bureau_monthly order by contract").df()
    assert out["bucket"].tolist() == dpd_bucket(dpd).astype(int).tolist()


def test_roll_rate_matrix_by_hand():
    # M0 出发 10 次：8 次留在 M0，2 次进 M1；M1 出发 4 次：1 次回 M0，1 次不变，2 次滚到 M2；
    # M2 出发 1 次滚到 M3。technical 列拆开的行要先加回去。
    counts = pd.DataFrame({
        "from_bucket": [0, 0, 1, 1, 1, 1, 2],
        "to_bucket":   [0, 1, 0, 1, 2, 2, 3],
        "technical":   [False, False, True, False, False, True, False],
        "n":           [8, 2, 1, 1, 1, 1, 1],
    })
    m = roll_rate_matrix(counts)
    assert m.loc["M0"].tolist() == pytest.approx([0.8, 0.2, 0, 0, 0])
    assert m.loc["M1"].tolist() == pytest.approx([0.25, 0.25, 0.5, 0, 0])
    assert m.loc["M2", "M3"] == 1
    assert m.loc["M4+"].isna().all()      # 没有从 M4+ 出发的记录

    summary = roll_summary(m)
    assert summary.loc["M1"].tolist() == pytest.approx([0.25, np.nan, 0.25, 0.5], nan_ok=True)
    assert summary.loc["M2"].tolist() == pytest.approx([0, 0, 0, 1])
    # 不可能发生的去向是 NaN：M0 谈不上治愈和好转，M1 好转就是治愈
    assert summary.loc["M0", ["cure", "improve"]].isna().all()
    assert np.isnan(summary.loc["M1", "improve"])


def test_cumulative_incidence_without_censoring_is_simple_share():
    # 5 份合同全部结清或一直观察到 MOB 4，没有删失：累计比例 = 到当月为止变坏的份数 / 5。
    event = [2, np.nan, 3, np.nan, np.nan]
    last = [4, 1, 4, 4, 2]
    closed = [False, True, False, False, True]
    out = cumulative_incidence(event, last, closed, max_mob=4)
    assert out["cum_bad_rate"].tolist() == pytest.approx([0, 1 / 5, 2 / 5, 2 / 5])
    assert out["at_risk"].tolist() == [5, 4, 2, 1]


def test_cumulative_incidence_with_censoring_by_hand():
    # A：MOB 2 变坏；B：MOB 1 结清（好）；C：还在还款，只观察到 MOB 2（删失）；D：MOB 3 变坏。
    # MOB 1：4 份在观察，B 结清，留下的概率 3/4；
    # MOB 2：A、C、D 在观察，A 变坏 → 累计 3/4 × 1/3 = 0.25，留下的概率 3/4 × 2/3 = 1/2；
    # MOB 3：C 已删失，只剩 D，D 变坏 → 累计 0.25 + 1/2 × 1 = 0.75。
    # 如果把 C 当成好，会得到 2/4 = 0.5，低估了。
    event = [2, np.nan, np.nan, 3]
    last = [5, 1, 2, 3]
    closed = [False, True, False, True]
    out = cumulative_incidence(event, last, closed, max_mob=3)
    assert out["cum_bad_rate"].tolist() == pytest.approx([0, 0.25, 0.75])
    assert out["at_risk"].tolist() == [4, 3, 1]

    masked = cumulative_incidence(event, last, closed, max_mob=3, min_at_risk=2)
    assert np.isnan(masked["cum_bad_rate"].iloc[2])


def test_vintage_curve_groups_and_buckets():
    contracts = pd.DataFrame({
        "vintage":      ["2018", "2018", "2019", "2019"],
        "first_mob_m2": [2, np.nan, np.nan, np.nan],
        "first_mob_m3": [3, np.nan, np.nan, np.nan],
        "n_mob":        [3, 3, 3, 3],
        "status":       ["active", "closed", "active", "active"],
    })
    curve = vintage_curve(contracts, bucket=2, max_mob=3, by="vintage")
    assert curve["2018"].tolist() == pytest.approx([0, 0.5, 0.5])
    assert curve["2019"].tolist() == pytest.approx([0, 0, 0])
    assert vintage_curve(contracts, bucket=3, max_mob=3)["all"].tolist() == pytest.approx([0, 0, 0.25])


def test_progression_table_uses_cumulative_incidence():
    # 都在 MOB 1 进入 M1（进入当月记为第 1 个月），horizon = 3，即看到第 4 个月为止。
    # A 在第 4 个月到 M4+；B 第 2 个月结清（好）；C 还在还、看到第 4 个月；D 还在还、只看到第 2 个月（删失）。
    # 第 2 个月 B 结清、D 删失，"还没结局"的概率变成 3/4；第 4 个月只剩 A、C 在观察，A 变坏：3/4 × 1/2。
    # 如果只挑"结局看得清"的合同（A、B、C），会得到 1/3：D 这种没观察满的合同，没滚到就被扔掉了。
    contracts = pd.DataFrame({
        "first_mob_m1": [1, 1, 1, 1],
        "first_mob_m2": [2, np.nan, np.nan, np.nan],
        "first_mob_m3": [3, np.nan, np.nan, np.nan],
        "first_mob_m4": [4, np.nan, np.nan, np.nan],
        "n_mob":        [6, 2, 4, 2],
        "status":       ["active", "closed", "active", "active"],
    })
    table = progression_table(contracts, horizon=3)
    assert table["n"].tolist() == [4, 1, 1]        # 进入过这一档的合同数
    assert table.loc["M1", "rate"] == pytest.approx(0.375)
    assert table.loc["M3", "rate"] == 1            # 只有 A 进过 M3，下个月就到了 M4+


def test_primary_copy_keeps_longest_observation():
    contracts = pd.DataFrame({
        "case_id":     [1, 2, 3, 4],
        "contract":    [0, 0, 0, 0],
        "status":      ["active", "closed", "active", "closed"],
        "fingerprint": [7, 7, 8, 7],
        "last_ym":     [100, 105, 100, 103],
    }, index=[10, 11, 12, 13])
    assert primary_copy(contracts).tolist() == [False, True, True, False]


def test_primary_copy_breaks_ties_the_same_way_every_time():
    # 同一笔申请里两条指纹、观察期都相同的合同：不管输入顺序如何，都留 status、合同编号排在前面的那条
    contracts = pd.DataFrame({
        "case_id":     [5, 5, 5],
        "contract":    [2, 0, 1],
        "status":      ["closed", "closed", "active"],
        "fingerprint": [9, 9, 9],
        "last_ym":     [100, 100, 100],
    })
    assert primary_copy(contracts).tolist() == [False, False, True]
    assert primary_copy(contracts.iloc[::-1]).tolist() == [True, False, False]
