"""features.py 的测试：WOE / IV 对照手算，分箱规则在玩具数据上的表现。"""
import numpy as np
import pandas as pd
import pytest
import toad

from src.features import (MISSING_BIN, UNSEEN_BIN, assign_bins, bin_psi, chi_merge, clean_features,
                          fit_binning, merge_small_bins, merge_to_monotonic, woe_table)


def _bins(*pairs):
    """[(n, n_bad), ...] -> 合并函数用的箱列表，members 用序号。"""
    return [{"members": [i], "n": n, "n_bad": b} for i, (n, b) in enumerate(pairs)]


def test_woe_and_iv_match_hand_calculation():
    # 箱 0：4 个样本 1 坏 3 好；箱 1：6 个样本 2 坏 4 好。全部 3 坏 7 好。
    bins = np.array([0] * 4 + [1] * 6)
    y = np.array([1, 0, 0, 0, 1, 1, 0, 0, 0, 0])
    t = woe_table(bins, y)
    woe0, woe1 = np.log((1 / 3) / (3 / 7)), np.log((2 / 3) / (4 / 7))
    assert t.loc[0, "woe"] == pytest.approx(woe0)
    assert t.loc[1, "woe"] == pytest.approx(woe1)
    assert t["iv"].sum() == pytest.approx((1 / 3 - 3 / 7) * woe0 + (2 / 3 - 4 / 7) * woe1)
    assert t.loc[1, "bad_rate"] == pytest.approx(2 / 6)


def test_iv_matches_toad():
    rng = np.random.default_rng(0)
    group = rng.integers(0, 4, 5000)
    y = (rng.random(5000) < 0.05 + 0.03 * group).astype(int)
    mine = woe_table(group, y)["iv"].sum()
    frame = pd.DataFrame({"g": group.astype(str), "target": y})
    assert mine == pytest.approx(toad.quality(frame, target="target", indicators=["iv"]).loc["g", "iv"])


def test_merge_small_bins_joins_neighbour_with_closer_bad_rate():
    # 中间的小箱坏账率 0.10，右边 0.11 比左边 0.02 更接近，应该并到右边。
    merged = merge_small_bins(_bins((100, 2), (10, 1), (100, 11)), min_n=50)
    assert [b["members"] for b in merged] == [[0], [1, 2]]


def test_merge_to_monotonic():
    # 坏账率 0.01, 0.05, 0.03, 0.08：整体上升，第 1、2 箱倒挂，应合并成 (0.01, 0.04, 0.08)。
    merged = merge_to_monotonic(_bins((100, 1), (100, 5), (100, 3), (100, 8)))
    rates = [b["n_bad"] / b["n"] for b in merged]
    assert rates == pytest.approx([0.01, 0.04, 0.08])


def test_chi_merge_joins_most_similar_pair():
    # 第 1、2 箱坏账率相同（卡方 = 0），先合并它们。
    merged = chi_merge(_bins((100, 1), (100, 5), (100, 5), (100, 20)), max_bins=3)
    assert [b["members"] for b in merged] == [[0], [1, 2], [3]]


def test_fit_binning_numeric_is_monotonic_with_missing_bin():
    rng = np.random.default_rng(1)
    x = pd.Series(rng.normal(size=20_000))
    y = pd.Series((rng.random(20_000) < 1 / (1 + np.exp(3 - x))).astype(int))
    x[:2_000] = np.nan
    binning = fit_binning(x, y)
    rates = binning["table"].drop(MISSING_BIN)["bad_rate"]
    assert rates.is_monotonic_increasing
    assert binning["table"].loc[MISSING_BIN, "n"] == 2_000
    assert (binning["table"].drop(MISSING_BIN)["n"] >= 0.05 * len(x)).all()


def test_numeric_bins_are_right_closed():
    binning = {"kind": "numeric", "cuts": [1.0, 5.0]}
    ids = assign_bins(pd.Series([0.5, 1.0, 1.1, 5.0, 9.0, np.nan]), binning)
    assert list(ids) == [0, 0, 1, 1, 2, MISSING_BIN]


def test_categorical_rare_values_pooled_and_unseen_gets_zero_woe():
    rng = np.random.default_rng(2)
    x = pd.Series(rng.choice(["a", "b", "c"], 10_000), dtype="str")
    x[:20] = "rare1"
    x[20:40] = "rare2"
    y = pd.Series((rng.random(10_000) < np.where(x == "a", 0.02, 0.08)).astype(int))
    binning = fit_binning(x, y)
    groups = binning["groups"]
    assert groups["rare1"] == groups["rare2"]
    assert groups["a"] == 0  # 箱按坏账率从低到高排，a 最安全
    assert binning["table"].drop([MISSING_BIN, UNSEEN_BIN])["bad_rate"].is_monotonic_increasing
    ids = assign_bins(pd.Series(["a", "never_seen", None], dtype="str"), binning)
    assert list(ids[1:]) == [UNSEEN_BIN, MISSING_BIN]
    assert binning["table"].loc[UNSEEN_BIN, "woe"] == 0


def test_clean_features():
    x = pd.DataFrame({"dateofbirth_337d": [58.0, 30 * 365.25, 44_000.0],
                      "lastdelinqdate_224d": [-5.0, 10.0, np.nan]})
    out = clean_features(x, negative_dates_as_missing=False)
    assert out["dateofbirth_337d"].isna().tolist() == [True, False, True]
    assert out["lastdelinqdate_224d"].iloc[0] == -5
    out = clean_features(x, negative_dates_as_missing=True)
    assert np.isnan(out["lastdelinqdate_224d"].iloc[0])
    assert x["dateofbirth_337d"].iloc[0] == 58  # 不改原表


def test_bin_psi():
    a = np.array([0] * 50 + [1] * 50)
    assert bin_psi(a, a) == pytest.approx(0)
    b = np.array([0] * 25 + [1] * 75)
    assert bin_psi(a, b) == pytest.approx((0.25 - 0.5) * np.log(0.25 / 0.5) + (0.75 - 0.5) * np.log(0.75 / 0.5))
