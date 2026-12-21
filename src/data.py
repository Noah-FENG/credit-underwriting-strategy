"""数据层：Kaggle 原始表 -> 清洗后的模型宽表，以及各阶段共用的分数文件格式。"""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from config import (
    DROPPED_COLUMNS, ID_COLS, MASKED_NULL, MAX_FUTURE_DATE_SHARE, MAX_MISSING_RATE,
    MODEL_TABLE, PROCESSED_DIR, RAW_DIR, SCORE_BASE, SCORE_BASE_ODDS, SCORE_PDO,
    SEED, SQL_DIR, TRAIN_WEEKS, VALID_SHARE,
)


def read_sql(filename: str, **params) -> str:
    """读 sql/ 下的查询，把里面的 {占位符} 换成 params 给的值。

    {raw_dir}、{processed_dir} 默认是两个数据目录，也可以在 params 里换成别的目录（测试时用临时目录）。
    format 会把 SQL 里所有的 {...} 当成占位符，所以 SQL 里不能写字面的大括号。
    """
    paths = {"raw_dir": RAW_DIR.as_posix(), "processed_dir": PROCESSED_DIR.as_posix()}
    return (SQL_DIR / filename).read_text(encoding="utf-8").format(**{**paths, **params})


def run_sql(filename: str, con: duckdb.DuckDBPyConnection | None = None, **params) -> pd.DataFrame:
    """用 DuckDB 执行 sql/ 下的查询（占位符见 read_sql），返回 DataFrame；con 不给时用 DuckDB 的默认连接。"""
    return (duckdb if con is None else con).sql(read_sql(filename, **params)).df()


def weekly_bad_rate() -> pd.DataFrame:
    """每周的申请量、坏样本数和坏账率。"""
    return run_sql("01_weekly_bad_rate.sql")


def table_overview() -> pd.DataFrame:
    """每张原始表的行数、列数和 case_id 去重数。"""
    return run_sql("03_table_overview.sql")


def suffix(col: str) -> str:
    """原始列名末尾的变换类别（P、M、A、D、T、L）；特殊列返回空字符串。"""
    return col[-1].upper() if col[-1].isalpha() and col[-2].isdigit() else ""


def unmask_nulls(df: pd.DataFrame) -> pd.DataFrame:
    """把文本列里的掩码占位值换回真正的缺失值。"""
    text_cols = df.select_dtypes(include=["object", "string"]).columns
    df[text_cols] = df[text_cols].replace(MASKED_NULL, np.nan)
    return df


def dates_to_days(df: pd.DataFrame, date_cols: list[str]) -> pd.DataFrame:
    """把每个日期列换成距 date_decision 的天数（正数 = 决策日之前）。"""
    # 原始日期本身对模型没有意义，还会随日历时间漂移；
    # 真正带风险信息的是"这件事发生在审批前多久"。
    decision = pd.to_datetime(df["date_decision"])
    for col in date_cols:
        df[col] = (decision - pd.to_datetime(df[col])).dt.days
    return df


def assign_split(week_num: pd.Series) -> pd.Series:
    """按周给每行打上 train / valid / oot 标签；valid 是从训练周里随机抽的一部分。"""
    rng = np.random.default_rng(SEED)
    in_train_weeks = week_num.between(*TRAIN_WEEKS).to_numpy()
    split = np.where(in_train_weeks, "train", "oot").astype(object)
    split[in_train_weeks & (rng.random(len(week_num)) < VALID_SHARE)] = "valid"
    return pd.Series(split, index=week_num.index, name="split")


def drop_reasons(train: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """没通过基础清洗规则的特征，附删除原因和 train 上的缺失率。"""
    rows = []
    for col in features:
        x = train[col]
        missing = x.isna().mean()
        if missing > MAX_MISSING_RATE:
            reason = f"missing rate > {MAX_MISSING_RATE:.0%}"
        elif x.nunique() + x.isna().any() < 2:
            reason = "single value"
        elif suffix(col) == "D" and (x < 0).sum() > MAX_FUTURE_DATE_SHARE * x.notna().sum():
            # 例如税务局的回执日期：时间戳在审批之后，审批时还拿不到这条信息。
            reason = "mostly after date_decision"
        else:
            continue
        rows.append({"column": col, "reason": reason, "train_missing_rate": round(missing, 4)})
    return pd.DataFrame(rows, columns=["column", "reason", "train_missing_rate"])


def build_model_table() -> tuple[pd.DataFrame, pd.DataFrame]:
    """拼接、清洗、切分原始表；返回 (model_table, dropped_columns)。"""
    df = run_sql("02_join_static.sql")
    df.columns = df.columns.str.lower()
    df = unmask_nulls(df)
    df = dates_to_days(df, [c for c in df.columns if suffix(c) == "D"])
    bool_cols = df.select_dtypes(include="bool").columns
    df[bool_cols] = df[bool_cols].astype("float64")
    df["split"] = assign_split(df["week_num"])

    features = [c for c in df.columns if c not in ID_COLS and c != "date_decision"]
    # 清洗规则只看 train，保证 valid 和 OOT 是没被"偷看"过的留出集。
    dropped = drop_reasons(df[df["split"] == "train"], features)
    keep = [c for c in features if c not in set(dropped["column"])]
    return df[ID_COLS + keep], dropped


def load_model_table(columns: list[str] | None = None) -> pd.DataFrame:
    """读取清洗后的模型宽表；传 columns 只读需要的列，省内存。"""
    return pd.read_parquet(MODEL_TABLE, columns=columns)


def feature_columns(df: pd.DataFrame) -> list[str]:
    """除 case_id、week_num、target、split 以外的所有列。"""
    return [c for c in df.columns if c not in ID_COLS]


def missing_rate_by_split(df: pd.DataFrame) -> pd.DataFrame:
    """每个特征（行）在每个 split（列）里的缺失率。"""
    return df[feature_columns(df)].isna().groupby(df["split"]).mean().T


def score_scale() -> tuple[float, float]:
    """共用分数刻度的 (factor, offset)：score = offset + factor × ln(好坏比)。

    好坏比每翻一倍加 SCORE_PDO 分，所以 factor = PDO / ln 2；好坏比为 SCORE_BASE_ODDS 时正好是 SCORE_BASE 分。
    """
    factor = SCORE_PDO / np.log(2)
    return factor, SCORE_BASE - factor * np.log(SCORE_BASE_ODDS)


def pd_to_score(prob_default: np.ndarray) -> np.ndarray:
    """把违约概率换算成共用刻度上的分数，分数越高越安全。"""
    factor, offset = score_scale()
    return offset + factor * np.log((1 - prob_default) / prob_default)


def save_scores(scored: pd.DataFrame, model_name: str) -> Path:
    """按统一列格式写出 data/processed/scores_<model_name>.parquet。"""
    out = scored[["case_id", "week_num", "split", "target", "pd"]].copy()
    out["score"] = pd_to_score(out["pd"].to_numpy())
    path = PROCESSED_DIR / f"scores_{model_name}.parquet"
    out.to_parquet(path, index=False)
    return path


def load_scores(model_name: str) -> pd.DataFrame:
    """读取 save_scores 写出的分数文件。"""
    return pd.read_parquet(PROCESSED_DIR / f"scores_{model_name}.parquet")


def main() -> None:
    model_table, dropped = build_model_table()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    model_table.to_parquet(MODEL_TABLE, index=False)
    dropped.to_csv(DROPPED_COLUMNS, index=False)
    print(f"{MODEL_TABLE.name}: {model_table.shape[0]:,} rows x {model_table.shape[1]} columns, "
          f"{len(dropped)} columns dropped")


if __name__ == "__main__":
    main()
