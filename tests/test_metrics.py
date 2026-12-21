import numpy as np
import pandas as pd
import pytest
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

from src.metrics import (auc_score, gini, ks_stat, performance_by_split, psi, psi_from_shares, quantile_edges,
                         score_band_table)


@pytest.fixture
def scored():
    """像信贷数据一样不平衡的标签（约 5% 坏），分数取一位小数，故意制造并列分数。"""
    rng = np.random.default_rng(0)
    y = (rng.random(20_000) < 0.05).astype(int)
    score = np.round(rng.normal(loc=y * 0.8, scale=1.0), 1)
    return y, score


def test_auc_matches_sklearn(scored):
    y, score = scored
    assert auc_score(y, score) == pytest.approx(roc_auc_score(y, score), abs=1e-12)


def test_auc_extremes():
    y = np.array([0, 0, 1, 1])
    assert auc_score(y, [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert auc_score(y, [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert auc_score(y, [0.5, 0.5, 0.5, 0.5]) == 0.5


def test_gini_is_2auc_minus_1(scored):
    y, score = scored
    assert gini(y, score) == pytest.approx(2 * roc_auc_score(y, score) - 1, abs=1e-12)


def test_ks_matches_scipy(scored):
    y, score = scored
    expected = ks_2samp(score[y == 1], score[y == 0]).statistic
    assert ks_stat(y, score) == pytest.approx(expected, abs=1e-12)


def test_ks_hand_example():
    # 排序后依次是 好、坏、好、好、坏。cutoff 取 0.6 时，好样本累计 3/3、坏样本累计 1/2，KS = 0.5。
    y = np.array([0, 1, 0, 0, 1])
    score = np.array([0.1, 0.2, 0.4, 0.6, 0.9])
    assert ks_stat(y, score) == pytest.approx(0.5)


def test_psi_same_distribution_is_near_zero():
    rng = np.random.default_rng(1)
    assert psi(rng.normal(size=50_000), rng.normal(size=50_000)) < 0.01


def test_psi_hand_example():
    # 基准按四分位切箱，每箱 25%；actual 落在这四箱的比例是 40/40/10/10。
    expected = np.arange(1, 101, dtype=float)
    actual = np.repeat([10.0, 30.0, 60.0, 90.0], [40, 40, 10, 10])
    shares = np.array([0.4, 0.4, 0.1, 0.1])
    by_hand = np.sum((shares - 0.25) * np.log(shares / 0.25))
    assert psi(expected, actual, n_bins=4) == pytest.approx(by_hand, abs=1e-4)


def test_psi_grows_with_shift():
    rng = np.random.default_rng(2)
    base = rng.normal(size=50_000)
    assert psi(base, base + 0.1) < psi(base, base + 0.5) < psi(base, base + 1.0)


def test_psi_counts_new_missing_values_as_a_shift():
    rng = np.random.default_rng(3)
    base = rng.normal(size=10_000)
    with_missing = base.copy()
    with_missing[:3_000] = np.nan
    assert psi(base, base) == pytest.approx(0, abs=1e-9)
    assert psi(base, with_missing) > 0.25


def test_psi_baseline_all_missing_counts_new_values():
    # 数据源中途接入：基准期整列缺失，后来 30% 有值。有值的部分必须算进一箱。
    expected = np.full(100, np.nan)
    actual = np.r_[np.ones(30), np.full(70, np.nan)]
    e = np.array([1e-6, 1.0])  # 有值箱占比 0 被截到下限
    a = np.array([0.3, 0.7])
    by_hand = np.sum((a - e) * np.log(a / e))
    assert psi(expected, actual) == pytest.approx(by_hand, rel=1e-6)


def test_psi_baseline_single_value():
    # 基准只有一个取值时分位数切不出箱，仍应有一箱装下所有有值样本。
    expected = np.full(100, 5.0)
    actual = np.r_[np.full(50, 5.0), np.full(50, 7.0)]
    assert psi(expected, actual) == pytest.approx(0, abs=1e-9)


def test_quantile_edges():
    # 1..100 按四分位切：内部边界是三个分位数，首尾放开到无穷；缺失值不参与
    edges = quantile_edges(np.r_[np.arange(1, 101, dtype=float), np.nan], n_bins=4)
    assert edges.tolist() == pytest.approx([-np.inf, 25.75, 50.5, 75.25, np.inf])
    # 取值很少时重复的分位数只留一个；全缺失时只有一箱
    assert quantile_edges(np.r_[np.zeros(50), np.ones(50)], n_bins=4).tolist() == [-np.inf, 0.5, np.inf]
    assert quantile_edges(np.full(5, np.nan)).tolist() == [-np.inf, np.inf]


def test_psi_from_shares_one_row_per_week():
    # 基准分布只给一行，actual 每周一行：每周返回一个 PSI
    base = np.array([0.5, 0.5])
    weeks = np.array([[0.5, 0.5], [0.25, 0.75]])
    by_hand = (0.25 - 0.5) * np.log(0.25 / 0.5) + (0.75 - 0.5) * np.log(0.75 / 0.5)
    assert psi_from_shares(base, weeks).tolist() == pytest.approx([0, by_hand])
    assert psi_from_shares(base, weeks[1]) == pytest.approx(by_hand)


def test_performance_by_split_order_and_columns():
    rng = np.random.default_rng(4)
    scored = pd.DataFrame({"split": np.repeat(["oot", "train", "valid"], 200),
                           "target": rng.integers(0, 2, 600), "pd": rng.random(600)})
    table = performance_by_split(scored)
    assert table.index.tolist() == ["train", "valid", "oot"]
    assert table["n"].dtype == int and table["n"].tolist() == [200, 200, 200]
    oot = scored[scored["split"] == "oot"]
    assert table.loc["oot", "auc"] == pytest.approx(auc_score(oot["target"], oot["pd"]))
    assert table.loc["oot", "mean_pd"] == pytest.approx(oot["pd"].mean())
    assert table.loc["oot", "ks"] == pytest.approx(ks_stat(oot["target"], oot["pd"]))


# 分数从高到低：700、650、650、600、550；坏的是第 3 个和第 5 个。
SCORE = np.array([700.2, 650.5, 650.9, 600.1, 550.7])
TARGET = np.array([0, 0, 1, 0, 1])


def test_score_band_table_by_hand():
    ead = np.array([10, 20, 30, 40, 50])
    table = score_band_table(SCORE, TARGET, [-np.inf, 600, 650, np.inf], ead=ead)
    # 从高到低三档：[650, inf) 有 3 人 1 坏，[600, 650) 有 1 人 0 坏，[-inf, 600) 有 1 人 1 坏。
    assert table.index.tolist() == ["[650.0, inf)", "[600.0, 650.0)", "[-inf, 600.0)"]
    assert table["n"].tolist() == [3, 1, 1]
    assert table["n_bad"].tolist() == [1, 0, 1]
    assert table["ead"].tolist() == [60, 40, 50]
    assert table["share"].tolist() == pytest.approx([0.6, 0.2, 0.2])
    assert table["cum_approval_rate"].tolist() == pytest.approx([0.6, 0.8, 1.0])
    assert table["cum_bad_rate"].tolist() == pytest.approx([1 / 3, 1 / 4, 2 / 5])


def test_score_band_table_edge_belongs_to_upper_band():
    # 正好等于边界的分数归上面一档：cutoff 定在 600 分时，600 分的人是批准的
    table = score_band_table([600.0, 599.9], [0, 1], [-np.inf, 600, np.inf])
    assert table["n"].tolist() == [1, 1]
    assert table["bad_rate"].tolist() == [0, 1]
