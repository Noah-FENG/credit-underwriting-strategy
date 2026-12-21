"""data.py 的测试：读 SQL 的占位符替换、分数刻度。"""
import numpy as np
import pandas as pd
import pytest

from config import PROCESSED_DIR, RAW_DIR, SCORE_BASE, SCORE_BASE_ODDS, SCORE_PDO
from src.data import pd_to_score, read_sql, run_sql


def test_read_sql_fills_default_and_given_paths():
    query = read_sql("40_weekly_monitoring.sql")
    assert f"'{PROCESSED_DIR.as_posix()}/scores_lgbm.parquet'" in query and "{" not in query
    # 任意路径参数都能替换，包括默认的数据目录（测试时换成临时目录）
    query = read_sql("50_bureau_monthly.sql", processed_dir="/tmp/p", raw_dir="/tmp/r", monthly_file="m.parquet",
                     bucket_width=30, max_bucket=4)
    assert "'/tmp/p/model_table.parquet'" in query and "'/tmp/r/m.parquet'" in query
    assert RAW_DIR.as_posix() not in query


def test_read_sql_missing_placeholder_fails_loudly():
    with pytest.raises(KeyError):
        read_sql("50_bureau_monthly.sql")   # monthly_file 等占位符没给


def test_run_sql_with_temporary_directory(tmp_path):
    # 临时目录里放两个小分数文件跑监控底表：train 行不算，每个模型每周一行
    rows = pd.DataFrame({"case_id": range(4), "week_num": [0, 0, 64, 64], "split": ["train", "valid", "oot", "oot"],
                         "target": [1, 0, 1, 0], "pd": [0.9, 0.1, 0.3, 0.1]})
    for model in ["scorecard", "lgbm"]:
        rows.to_parquet(tmp_path / f"scores_{model}.parquet")
    out = run_sql("40_weekly_monitoring.sql", processed_dir=tmp_path.as_posix())
    lgbm = out[out["model"] == "lgbm"].set_index("week_num")
    assert lgbm["n"].tolist() == [1, 2]
    assert lgbm.loc[64, "bad_rate"] == pytest.approx(0.5)
    assert lgbm.loc[64, "mean_pd"] == pytest.approx(0.2)


def test_score_scale():
    # 好坏比 50:1（pd = 1/51）时 600 分；好坏比翻倍（100:1）加 PDO = 20 分
    p = np.array([1 / (1 + SCORE_BASE_ODDS), 1 / (1 + 2 * SCORE_BASE_ODDS)])
    assert pd_to_score(p).tolist() == pytest.approx([SCORE_BASE, SCORE_BASE + SCORE_PDO])
