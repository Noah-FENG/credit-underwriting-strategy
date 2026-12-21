import numpy as np
import pandas as pd
import pytest

from src.metrics import psi
from src.monitoring import (auc_std_error, band_cutoff_table, first_alert_week, pick_cutoff,
                            quantile_bins, replay_alerts, stability_score, weekly_approval,
                            weekly_psi, wilson_upper)


def test_stability_score_matches_hand_calculation():
    # x = 0..3，y = 0.50, 0.48, 0.47, 0.45：斜率 −0.016，截距 0.499，
    # 残差 0.001, −0.003, 0.003, −0.001，总体标准差 sqrt(5e-6)。
    result = stability_score(pd.Series([0.50, 0.48, 0.47, 0.45], index=[64, 65, 66, 67]))
    assert result["slope"] == pytest.approx(-0.016)
    assert result["resid_std"] == pytest.approx(np.sqrt(5e-6))
    assert result["score"] == pytest.approx(0.475 + 88 * -0.016 - 0.5 * np.sqrt(5e-6))


def test_stability_score_rising_gini_has_no_slope_penalty():
    result = stability_score(pd.Series([0.40, 0.42, 0.44, 0.46]))
    assert result["slope"] > 0
    assert result["score"] == pytest.approx(0.43)  # 完美直线，残差为 0，只剩平均 Gini


def test_wilson_upper_known_values():
    # 100 个里 10 个坏，z = 1.96：Wilson 区间是 (0.0552, 0.1744)
    assert wilson_upper(10, 100, z=1.96) == pytest.approx(0.1744, abs=1e-4)
    # 一个坏都没有时上界是 z² / (n + z²)，不会是 0
    assert wilson_upper(0, 100, z=1.96) == pytest.approx(1.96 ** 2 / (100 + 1.96 ** 2))
    # z = 0 退化成点估计
    assert wilson_upper(7, 50, z=0) == pytest.approx(0.14)


def test_first_alert_week_needs_consecutive_weeks():
    flags = pd.Series([False, True, False, True, True, True], index=range(60, 66))
    assert first_alert_week(flags, consecutive=1) == 61
    assert first_alert_week(flags, consecutive=2) == 64
    assert first_alert_week(flags, consecutive=4) is None
    # 第 63 周开始的连续触发，从第 65 周起回放时仍然算"已在告警"
    assert first_alert_week(flags, consecutive=2, start_week=65) == 65


def test_replay_alerts_adds_label_lag_only_for_outcome_rules():
    flags = pd.DataFrame({"psi": [False, True, True, True], "ae": [False, False, True, True]},
                         index=[63, 64, 65, 66])
    table = replay_alerts(flags, needs_label=["ae"], lag=13, start_week=64, consecutive=2)
    assert table.loc["psi", "first_week"] == 65
    assert table.loc["psi", "known_at_week"] == 65
    assert table.loc["ae", "first_week"] == 66
    assert table.loc["ae", "known_at_week"] == 79


def test_auc_std_error_matches_hand_calculation():
    # 坏样本 0.9、0.4 分别排在 100%、50% 的好样本前面；好样本 0.6、0.1 分别排在 50%、100% 的坏样本后面。
    # 两组的样本方差都是 0.125，Var(AUC) = 0.125 / 2 + 0.125 / 2。
    se = auc_std_error([1, 1, 0, 0], [0.9, 0.4, 0.6, 0.1])
    assert se == pytest.approx(np.sqrt(0.125))


def test_weekly_psi_matches_metrics_psi():
    rng = np.random.default_rng(0)
    base = pd.Series(np.where(rng.random(2000) < 0.1, np.nan, rng.normal(size=2000)))
    recent = pd.Series(np.where(rng.random(500) < 0.3, np.nan, rng.normal(0.5, 1, size=500)))
    values = pd.concat([base, recent], ignore_index=True)
    weeks = np.r_[np.zeros(2000, int), np.ones(500, int)]
    result = weekly_psi(quantile_bins(base, values), weeks, weeks == 0)
    assert result[0] == pytest.approx(0, abs=1e-9)
    assert result[1] == pytest.approx(psi(base, recent))


def test_band_cutoff_table_and_pick_cutoff():
    score = np.arange(100, dtype=float)
    target = (score < 20).astype(int)  # 最低的 20 分全是坏样本
    table = band_cutoff_table(score, target, score, n_bands=10, z=0)
    assert table["approval_rate"].iloc[-1] == pytest.approx(1.0)
    # 档的下沿是分位数（0..99 的 20% 分位数是 19.8）。批前 8 档坏账率为 0；再往下批一档变成 10 / 90
    assert pick_cutoff(table, max_bad_rate=0.05) == pytest.approx(19.8)
    assert pick_cutoff(table, max_bad_rate=0.12) == pytest.approx(9.9)
    # Wilson 上界在 0 个坏样本时也大于 0，要求足够严时一档都不批
    assert pick_cutoff(band_cutoff_table(score, target, score, n_bands=10, z=1.645), max_bad_rate=0.01) == np.inf


def test_band_cutoff_table_weights_by_applicants_not_by_labelled():
    # 有标签的人里低分段很少（上线后被拒的人没有标签），但申请人群里低分段占一半。
    labelled = np.r_[np.full(10, 1.0), np.full(90, 2.0)]
    target = np.r_[np.ones(5), np.zeros(5), np.zeros(90)]
    applicants = np.r_[np.full(50, 1.0), np.full(50, 2.0)]
    table = band_cutoff_table(labelled, target, applicants, n_bands=2, z=0)
    # 全批时的预计坏账率按申请人群加权：0.5 × 50% + 0.5 × 0% = 25%，而不是有标签的人里的 5%
    assert table["cum_bad_rate"].iloc[-1] == pytest.approx(0.25)
    assert pick_cutoff(table, max_bad_rate=0.10) == pytest.approx(1.5)  # 只批高分那一半（分位数切点 1.5）


def test_bands_without_labels_are_never_approved():
    labelled = np.full(100, 2.0)
    applicants = np.r_[np.full(50, 1.0), np.full(50, 2.0)]
    table = band_cutoff_table(labelled, np.zeros(100), applicants, n_bands=2, z=0)
    assert np.isnan(table["cum_bad_rate"].iloc[-1])
    assert pick_cutoff(table, max_bad_rate=0.5) == pytest.approx(1.5)


def test_labelled_scores_below_applicant_range_count_in_riskiest_band():
    labelled = np.array([0.5, 1.0, 2.0, 2.0])  # 0.5 分比所有申请人都低
    table = band_cutoff_table(labelled, np.array([1, 0, 0, 0]), np.array([1.0, 1.0, 2.0, 2.0]), n_bands=2, z=0)
    riskiest = table.iloc[-1]
    assert (riskiest["n_labelled"], riskiest["n_bad"]) == (2, 1)


def test_weekly_approval_shift_and_z():
    # 第 0 周 4 个申请批了 3 个（75%），第 1 周 2 个都没批；计划通过率 50%
    table = weekly_approval([1, 2, 3, 4, 1, 1], [0, 0, 0, 0, 1, 1], cutoff=2, planned_rate=0.5)
    assert table["approval_rate"].tolist() == [0.75, 0.0]
    assert table["shift"].tolist() == pytest.approx([0.25, -0.5])
    # z = 偏离 / sqrt(0.5 × 0.5 / n)：第 0 周 0.25 / 0.25 = 1，第 1 周 −0.5 / sqrt(0.125)
    assert table["z"].tolist() == pytest.approx([1.0, -0.5 / np.sqrt(0.125)])
