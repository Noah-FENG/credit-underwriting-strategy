"""strategy.py 的测试：用 5 个申请人的玩具数据和手算结果对照。"""
import numpy as np
import pytest
from scipy.special import logit

from src.strategy import (at_cutoff, best_cutoff, cutoff_for_approval_rate,
                          earliest_recalibration_week, expected_loss, funding_cost, intercept_shift,
                          interest_income, loan_profit, loss_summary, matured_weeks, max_approval_cutoff,
                          profit_curve, sample_size_per_arm, shift_pd, swap_net_effect, swap_set, tradeoff_curve,
                          week_start, weekly_loss)

# 分数从高到低：700、650、650（同分）、600、550；坏的是第 3 个和第 5 个。
SCORE = np.array([700.2, 650.5, 650.9, 600.1, 550.7])
TARGET = np.array([0, 0, 1, 0, 1])


def test_tradeoff_curve_merges_ties():
    curve = tradeoff_curve(np.floor(SCORE), TARGET)
    # 两个 650 分的人只能一起批，所以没有"通过率 40%"这个点。
    assert curve["cutoff"].tolist() == [700, 650, 600, 550]
    assert curve["approval_rate"].tolist() == pytest.approx([0.2, 0.6, 0.8, 1.0])
    assert curve["bad_rate"].tolist() == pytest.approx([0, 1 / 3, 1 / 4, 2 / 5])


def test_cutoff_choice_is_integer_and_skips_non_monotone_points():
    assert cutoff_for_approval_rate(SCORE, 0.6) == 650
    # 坏账率上限 30%：650 分（33%）不行，再往下放到 600 分（25%）反而可以，通过率 80%。
    assert max_approval_cutoff(SCORE, TARGET, 0.30) == 600


def test_swap_set_by_hand():
    champion = np.array([1, 1, 0, 0, 1])
    challenger = np.array([1, 0, 1, 0, 1])
    target = np.array([0, 1, 0, 1, 0])
    table = swap_set(champion, challenger, target)
    assert table["n"].to_dict() == {"both approve": 2, "swap-in": 1, "swap-out": 1, "both reject": 1}
    assert table["n_bad"].to_dict() == {"both approve": 0, "swap-in": 0, "swap-out": 1, "both reject": 1}

    net = swap_net_effect(table)
    assert net["champion_approved"] == net["challenger_approved"] == 3
    assert net["champion_bad_rate"] == pytest.approx(1 / 3)
    assert net["challenger_bad_rate"] == 0
    assert net["bads_avoided"] == 1


def test_loan_economics_by_hand():
    assert expected_loss(0.1, 1000, 0.5) == pytest.approx(50)
    assert interest_income(100, 12, 1000) == pytest.approx(200)
    cost = funding_cost(1000, 12, 0.10, 0.55)
    assert cost == pytest.approx(1000 * 0.55 * 0.10)   # 12 期 = 1 年

    # 好客户：利息 200 − 资金成本；坏客户：损失 0.6 × 1000 − 资金成本；pd 0.1：两者按概率加权。
    profit = loan_profit(np.array([0, 1, 0.1]), 200, 1000, cost, 0.6)
    assert profit == pytest.approx([200 - cost, -600 - cost, 0.9 * 200 - 60 - cost])


def test_loss_summary_by_hand():
    # 两笔贷款，敞口 100 和 300，pd 0.1 和 0.2，第二笔真的违约了；LGD 0.5。
    summary = loss_summary([0.1, 0.2], [0, 1], [100, 300], 0.5)
    assert summary["expected_loss"] == pytest.approx(0.1 * 0.5 * 100 + 0.2 * 0.5 * 300)   # 35
    assert summary["actual_loss"] == pytest.approx(150)
    assert summary["expected_over_actual"] == pytest.approx(35 / 150)
    assert summary["actual_loss_rate"] == pytest.approx(150 / 400)


def test_weekly_loss_by_hand():
    table = weekly_loss([1, 1, 2], [0.1, 0.2, 0.5], [0, 1, 0], [100, 300, 200], 0.5)
    assert table["ead"].tolist() == [400, 200]
    assert table["expected_loss"].tolist() == pytest.approx([5 + 30, 50])
    assert table["actual_loss"].tolist() == pytest.approx([150, 0])


def test_profit_curve_picks_best_cutoff():
    profit = np.array([5, 4, 3, -1, -10])
    curve = profit_curve(SCORE, profit)
    best = best_cutoff(curve)
    # 前三个人累计 12，加上第 4 个人是 11：最优是批到第 3 个人，也就是 650.5 分。
    assert best["profit"] == 12
    assert best["cutoff"] == 650.5
    # cutoff 600 分：批前 4 个人（600.1 分及以上），累计 11。
    assert at_cutoff(curve, 600)["profit"] == 11


def test_intercept_shift_by_hand():
    # 所有人 pd 都是 4%、实际坏账率 2%：平移量就是两个 log-odds 之差。
    delta = intercept_shift(np.full(50, 0.04), np.r_[1, np.zeros(49)])
    assert delta == pytest.approx(logit(0.02) - logit(0.04))


def test_intercept_shift_matches_bad_rate_and_keeps_ranking():
    rng = np.random.default_rng(0)
    prob = rng.uniform(0.01, 0.2, 5000)
    target = (rng.random(5000) < prob * 0.6).astype(int)    # 真实风险只有预测的六成，模拟 pd 高估
    shifted = shift_pd(prob, intercept_shift(prob, target))
    assert shifted.mean() == pytest.approx(target.mean())
    assert (np.argsort(shifted) == np.argsort(prob)).all()
    # 已经校准好的 pd 不需要平移。
    assert intercept_shift(shifted, target) == pytest.approx(0, abs=1e-9)


def test_matured_weeks():
    # 站在第 84 周、标签滞后 13 周：第 71 周及以前的标签已成熟，取最近 8 周。
    assert matured_weeks(84, 13, 8) == (64, 71)


def test_earliest_recalibration_week():
    week = [63, 64, 64, 65, 66, 66]
    target = [1, 1, 0, 1, 1, 1]
    # 第 63 周在冲击之前，不算；从第 64 周起累计 1、2 个坏，第 65 周攒够 2 个，再等 13 周成熟。
    assert earliest_recalibration_week(week, target, 64, 13, 2) == 78
    assert earliest_recalibration_week(week, target, 64, 26, 4) == 66 + 26
    assert earliest_recalibration_week(week, target, 64, 13, 5) is None   # 冲击后一共只有 4 个坏


def test_week_start():
    assert str(week_start(0).date()) == "2019-01-01"
    assert str(week_start(64).date()) == "2020-03-24"   # COVID 冲击开始的那一周


def test_sample_size_per_arm():
    # 5% 对 10%，双侧 5%、功效 80%：(1.95996 + 0.84162)² × (0.0475 + 0.09) / 0.05² = 431.7
    assert sample_size_per_arm(0.05, 0.10) == 432
