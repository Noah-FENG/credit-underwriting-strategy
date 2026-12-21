"""scorecard.py 的测试：分箱得分之和与 pd_to_score 一致，接口在任意子集上可用。"""
import numpy as np
import pandas as pd
import pytest

from src.data import pd_to_score
from src.metrics import quantile_edges, score_band_table
from src.scorecard import fit_scorecard, points_table, predict_pd, score_by_points


@pytest.fixture(scope="module")
def toy():
    """模仿 model_table 的玩具数据：两个有信号的数值特征、一个类别特征、一个整列缺失的特征。"""
    rng = np.random.default_rng(42)
    n = 30_000
    dpd = rng.exponential(5, n)
    amount = rng.normal(50_000, 15_000, n)
    city = rng.choice(["x", "y", "z"], n)
    logit = -4 + 0.15 * dpd + 0.00002 * (amount - 50_000) + np.where(city == "z", 0.8, 0)
    df = pd.DataFrame({
        "case_id": np.arange(n),
        "week_num": rng.integers(0, 12, n),
        "target": (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int),
        "split": "train",
        "maxdpd_1p": dpd,
        "credamount_2a": amount,
        "city_3m": pd.Series(city, dtype="str"),
        "empty_4l": np.nan,
    })
    df.loc[:999, "maxdpd_1p"] = np.nan
    return df


@pytest.fixture(scope="module")
def model(toy):
    return fit_scorecard(toy, ["maxdpd_1p", "credamount_2a", "city_3m", "empty_4l"], manual_cuts={})


def test_points_sum_equals_pd_to_score(toy, model):
    by_points = score_by_points(model, toy)
    by_formula = pd_to_score(predict_pd(model, toy))
    np.testing.assert_allclose(by_points, by_formula, rtol=0, atol=1e-8)


def test_all_coefficients_positive_and_empty_feature_dropped(model):
    assert all(c > 0 for c in model["coef"].values())
    assert "empty_4l" in model["dropped"]
    assert "empty_4l" not in model["features"]


def test_points_table_layout(model):
    points = points_table(model)
    assert points.iloc[0]["feature"] == "(base)"
    # WOE = 0 的箱（比如没出现过的类别）得 0 分。
    assert (points.loc[points["woe"] == 0, "points"].abs() < 1e-12).all()


def test_predict_on_new_rows_with_unseen_category(toy, model):
    new = toy.head(3).copy()
    new["city_3m"] = pd.Series(["never_seen", None, "x"], dtype="str").to_numpy()
    p = predict_pd(model, new)
    assert np.all((p > 0) & (p < 1))
    np.testing.assert_allclose(score_by_points(model, new), pd_to_score(p), atol=1e-8)


def test_higher_score_bands_are_safer(toy, model):
    score = pd_to_score(predict_pd(model, toy))
    table = score_band_table(score, toy["target"], quantile_edges(score))
    assert len(table) == 10
    assert table["cum_approval_rate"].iloc[-1] == pytest.approx(1.0)
    assert table["cum_bad_rate"].iloc[-1] == pytest.approx(toy["target"].mean())
    # 分数越高越安全：最高一档的坏账率应低于最低一档。
    assert table["bad_rate"].iloc[0] < table["bad_rate"].iloc[-1]
