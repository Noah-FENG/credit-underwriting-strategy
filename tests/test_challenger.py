import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from src.challenger import (align_categories, band_table_by_split, calibration_table, fit_lgbm, predict_pd,
                            train_categories)
from src.metrics import auc_score

FEATURES = ["income", "grade", "channel"]
SMALL_DATA = {"min_child_samples": 20, "min_data_per_group": 20}  # 玩具数据太小，放宽叶子大小


def test_train_categories_sorted_without_missing():
    train = pd.DataFrame({"grade": pd.Series(["b", "a", None, "b"], dtype="str")})
    assert train_categories(train, ["grade"]) == {"grade": ["a", "b"]}


def test_align_categories_keeps_train_codes():
    categories = {"grade": ["a", "b", "c"]}
    oot = pd.DataFrame({"grade": pd.Series(["c", "z", None], dtype="str"), "amount": [1.0, 2.0, 3.0]})
    out = align_categories(oot, categories)
    assert list(out["grade"].cat.categories) == ["a", "b", "c"]
    # c 的编码和训练集一致；训练集没见过的 z 和原本的缺失一样变成 -1（缺失）。
    assert out["grade"].cat.codes.tolist() == [2, -1, -1]
    assert out["amount"].equals(oot["amount"])
    assert oot["grade"].dtype == "str"  # 不改动传进来的表


def test_align_categories_codes_do_not_depend_on_values_present():
    categories = {"grade": ["a", "b", "c"]}
    only_c = align_categories(pd.DataFrame({"grade": ["c"]}), categories)
    a_and_c = align_categories(pd.DataFrame({"grade": ["a", "c"]}), categories)
    assert only_c["grade"].cat.codes[0] == a_and_c["grade"].cat.codes[1] == 2


@pytest.fixture(scope="module")
def toy():
    """逻辑回归生成的玩具数据：收入越低、等级 c 越危险，坏账率约 8%。"""
    rng = np.random.default_rng(0)
    n = 6_000
    income = rng.normal(size=n)
    grade = rng.choice(["a", "b", "c"], size=n)
    logit = -3.0 - income + np.where(grade == "c", 1.5, 0.0)
    df = pd.DataFrame({
        "income": income,
        "grade": pd.Series(grade, dtype="str"),
        "channel": pd.Series([None] * n, dtype="str"),  # 整列缺失的文本列，冷启动的小样本里会遇到
        "target": (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int),
    })
    df.loc[::50, "income"] = np.nan
    return df.iloc[:4_000], df.iloc[4_000:5_000], df.iloc[5_000:]


@pytest.fixture(scope="module")
def toy_model(toy):
    train, valid, _ = toy
    return fit_lgbm(train, valid, FEATURES, params=SMALL_DATA)


def test_predict_pd_rows_and_range(toy, toy_model):
    test = toy[2]
    p = predict_pd(toy_model, test)
    assert p.shape == (len(test),)
    assert ((p > 0) & (p < 1)).all()
    assert auc_score(test["target"], p) > 0.7
    # 没有做类别加权，平均 pd 应该接近实际坏账率。
    assert p.mean() == pytest.approx(test["target"].mean(), abs=0.03)


def test_unseen_category_scored_as_missing(toy, toy_model):
    test = toy[2].iloc[:20].copy()
    test["grade"] = "new_grade"
    as_missing = test.assign(grade=pd.Series([None] * len(test), dtype="str", index=test.index))
    np.testing.assert_allclose(predict_pd(toy_model, test), predict_pd(toy_model, as_missing))


def test_saved_model_scores_the_same(toy, toy_model, tmp_path):
    # 3a、3b 会从 model.txt 加载模型；类别表也要跟着模型文件走。
    path = tmp_path / "model.txt"
    toy_model.save_model(str(path))
    loaded = lgb.Booster(model_file=str(path))
    test = toy[2]
    np.testing.assert_allclose(predict_pd(loaded, test), predict_pd(toy_model, test))


def test_calibration_table_on_calibrated_pd():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.01, 0.2, size=100_000)
    y = (rng.random(len(p)) < p).astype(int)
    table = calibration_table(y, p, n_bins=10)
    assert len(table) == 10
    assert table["n"].sum() == len(p)
    assert (table["z"].abs() < 4).all()


def test_band_table_by_split():
    # valid 的分数是 0..99，按十分位切 10 档；train 全落在最高一档，OOT 分数整体下移 50 分
    valid = pd.DataFrame({"split": "valid", "score": np.arange(100.0), "target": (np.arange(100) < 10).astype(int)})
    train = pd.DataFrame({"split": "train", "score": np.full(20, 200.0), "target": 0})
    oot = valid.assign(split="oot", score=valid["score"] - 50)
    table = band_table_by_split(pd.concat([oot, valid, train]))
    assert table.index.tolist() == list(range(1, 11))          # 第 1 档最危险
    assert table[("share", "valid")].tolist() == pytest.approx([0.1] * 10)
    assert table[("share", "train")].tolist() == pytest.approx([0] * 9 + [1])
    assert table[("share", "oot")].iloc[0] == pytest.approx(0.6)   # 分数下移，最低一档装了 60%
    assert table[("bad_rate", "valid")].iloc[0] == 1 and table[("bad_rate", "valid")].iloc[1:].eq(0).all()
    assert list(table["share"].columns) == ["train", "valid", "oot"]
