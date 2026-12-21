"""LightGBM 挑战者模型（阶段 2b）：特征准备、训练、打分、校准检查、评估和解释。

评分卡（2a）是可解释的冠军模型。这里要回答的是：同样的数据，黑盒模型能多带来多少排序能力，
代价是什么（可解释性、稳定性）。
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

from config import (ID_COLS, LGBM_EARLY_STOPPING_ROUNDS, LGBM_EXCLUDE, LGBM_MAX_ROUNDS,
                    LGBM_PARAMS, SEED, SPLIT_ORDER)
from src.data import feature_columns
from src.metrics import auc_score, psi, quantile_edges, score_band_table


# --- 特征准备 ---

def lgbm_features(df: pd.DataFrame) -> list[str]:
    """挑战者用的特征：宽表的全部特征，去掉 config.LGBM_EXCLUDE 里的列。"""
    return [c for c in feature_columns(df) if c not in LGBM_EXCLUDE]


def text_columns(df: pd.DataFrame, features: list[str]) -> list[str]:
    """features 里的非数值列，也就是要按类别处理的列。"""
    return [c for c in features if not pd.api.types.is_numeric_dtype(df[c])]


def train_categories(train_df: pd.DataFrame, cat_cols: list[str]) -> dict[str, list[str]]:
    """每个类别列在训练集里出现过的取值（排好序），作为所有数据集共用的类别表。"""
    return {c: sorted(train_df[c].dropna().unique()) for c in cat_cols}


def align_categories(X: pd.DataFrame, categories: dict[str, list[str]]) -> pd.DataFrame:
    """把类别列转成 category，类别集合固定为训练集的；训练集没见过的取值变成缺失。"""
    # LightGBM 按类别的整数编码分裂。如果 valid、oot 各自建类别表，同一个编码在不同数据集里
    # 会指向不同的取值，模型会悄悄用错。训练时没见过的取值没有可学的信息，按缺失处理。
    return X.assign(**{c: pd.Categorical(X[c].where(X[c].isin(cats)), categories=cats)
                       for c, cats in categories.items()})


def model_inputs(model: lgb.Booster, df: pd.DataFrame) -> pd.DataFrame:
    """按模型训练时的特征和类别表整理 df，得到可以直接传给 model.predict 的特征表。"""
    features = model.feature_name()
    # LightGBM 训练时把类别表按列顺序存进了模型（也写进 model.txt），加载模型后不用另存一份。
    cat_cols = text_columns(df, features)
    categories = dict(zip(cat_cols, model.pandas_categorical, strict=True))
    return align_categories(df[features], categories)


# --- 训练和打分 ---

def fit_lgbm(train_df: pd.DataFrame, valid_df: pd.DataFrame, features: list[str],
             params: dict | None = None) -> lgb.Booster:
    """在 train_df 上训练，用 valid_df 做 early stopping；params 可以覆盖 config 里的默认参数。

    两个数据集都要有 features 列和 target 列。返回的模型预测时自动只用最优轮数的树。
    """
    categories = train_categories(train_df, text_columns(train_df, features))
    dtrain = lgb.Dataset(align_categories(train_df[features], categories), label=train_df["target"])
    dvalid = lgb.Dataset(align_categories(valid_df[features], categories), label=valid_df["target"],
                         reference=dtrain)
    return lgb.train(
        {**LGBM_PARAMS, **(params or {})},
        dtrain,
        num_boost_round=LGBM_MAX_ROUNDS,
        valid_sets=[dvalid],
        callbacks=[lgb.early_stopping(LGBM_EARLY_STOPPING_ROUNDS, verbose=False)],
    )


def predict_pd(model: lgb.Booster, df: pd.DataFrame) -> np.ndarray:
    """对 df 的每一行给出违约概率；df 要包含模型训练时用的全部特征列。"""
    return model.predict(model_inputs(model, df))


def score_frame(model: lgb.Booster, df: pd.DataFrame) -> pd.DataFrame:
    """df 的 case_id、week_num、target、split 加上模型给出的 pd，可以直接传给 save_scores。"""
    return df[ID_COLS].assign(pd=predict_pd(model, df))


# --- 校准和评估 ---

def calibration_table(y_true, prob_default, n_bins: int = 10) -> pd.DataFrame:
    """按预测 pd 分成 n_bins 组，对比每组的平均预测 pd 和实际坏账率。"""
    table = (pd.DataFrame({"pd": np.asarray(prob_default), "bad": np.asarray(y_true)})
               .assign(group=lambda d: pd.qcut(d["pd"], n_bins, labels=False) + 1)
               .groupby("group")
               .agg(n=("bad", "size"), mean_pd=("pd", "mean"), bad_rate=("bad", "mean")))
    table["ratio"] = table["bad_rate"] / table["mean_pd"]
    # 组内样本有限，实际坏账率本身有抽样误差；偏差要和二项分布的标准误比，才知道是不是真偏了。
    std_err = np.sqrt(table["mean_pd"] * (1 - table["mean_pd"]) / table["n"])
    table["z"] = (table["bad_rate"] - table["mean_pd"]) / std_err
    return table


def calibration_benefit(y_true, prob_default) -> pd.DataFrame:
    """两折交叉：在一半样本上拟合 Platt / 保序回归校准，在另一半上看 log loss、Brier 和 AUC。"""
    # 校准器必须在没参与拟合的样本上评估，否则保序回归这种灵活的方法一定"看起来"更好。
    y, p = np.asarray(y_true), np.asarray(prob_default)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    first_half = np.random.default_rng(SEED).random(len(y)) < 0.5
    calibrated = {"platt": np.empty_like(p), "isotonic": np.empty_like(p)}
    for fit_on in (first_half, ~first_half):
        apply_to = ~fit_on
        platt = LogisticRegression(alpha=0.0).fit(logit[fit_on], y[fit_on])
        calibrated["platt"][apply_to] = platt.predict_proba(logit[apply_to])[:, 1]
        iso = IsotonicRegression(y_min=1e-4, y_max=1 - 1e-4, out_of_bounds="clip").fit(p[fit_on], y[fit_on])
        calibrated["isotonic"][apply_to] = iso.predict(p[apply_to])
    rows = {name: {"log_loss": log_loss(y, q), "brier": brier_score_loss(y, q), "auc": auc_score(y, q)}
            for name, q in {"raw": p, **calibrated}.items()}
    return pd.DataFrame(rows).T


def band_table_by_split(scored: pd.DataFrame, n_bands: int = 10) -> pd.DataFrame:
    """按 valid 分数的分位数切 n_bands 档（第 1 档最危险），并排看每档在各 split 的占比和坏账率。"""
    # 档位用 valid 定：valid 是模型没见过的同期样本，它的分数分布代表上线时预期的人群。
    # 首尾两档放开到无穷，OOT 里超出 valid 范围的分数也有地方落。
    edges = quantile_edges(scored.loc[scored["split"] == "valid", "score"], n_bands)
    splits = [s for s in SPLIT_ORDER if s in set(scored["split"])]
    # 每个 split 出一张分数段表（从高分往下排），倒过来让第 1 档最危险
    tables = {s: score_band_table(g["score"], g["target"], edges).iloc[::-1] for s, g in scored.groupby("split")}
    out = pd.concat({col: pd.DataFrame({s: tables[s][col].to_numpy() for s in splits})
                     for col in ["share", "bad_rate"]}, axis=1, names=[None, "split"])
    out.index = pd.RangeIndex(1, len(edges), name="band")
    out.insert(0, ("score_from", ""), edges[:-1].round(0))
    return out


# --- 解释 ---

def feature_importance(model: lgb.Booster) -> pd.DataFrame:
    """每个特征的 gain 重要性（它带来的损失下降总和）及占比，从大到小排。"""
    imp = pd.DataFrame({"feature": model.feature_name(),
                        "gain": model.feature_importance("gain"),
                        "splits": model.feature_importance("split")})
    imp["gain_share"] = imp["gain"] / imp["gain"].sum()
    return imp.sort_values("gain", ascending=False, ignore_index=True)


def shap_values(model: lgb.Booster, df: pd.DataFrame) -> pd.DataFrame:
    """每行每个特征对 log-odds 的贡献（TreeSHAP），用 LightGBM 自带的实现计算。"""
    contrib = model.predict(model_inputs(model, df), pred_contrib=True)
    # 最后一列是所有样本共同的基准值（平均 log-odds），不属于任何特征。
    return pd.DataFrame(contrib[:, :-1], columns=model.feature_name(), index=df.index)


def shap_summary(shap_df: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    """每个特征的平均 |SHAP|、方向和缺失时的平均 SHAP，按平均 |SHAP| 从大到小排。

    direction 是特征取值和 SHAP 值的秩相关（只看有值的行）：正数表示取值越大越危险。
    类别特征的编码没有大小含义，direction 留空。
    """
    rows = []
    for c in shap_df.columns:
        has_value = X[c].notna()
        x, s = X.loc[has_value, c], shap_df.loc[has_value, c]
        # 取值或 SHAP 只有一个值时（比如模型没用到的特征），相关系数没有定义。
        varies = pd.api.types.is_numeric_dtype(x) and x.nunique() > 1 and s.nunique() > 1
        rows.append({
            "feature": c,
            "mean_abs_shap": shap_df[c].abs().mean(),
            "direction": x.corr(s, method="spearman") if varies else np.nan,
            "missing_share": 1 - has_value.mean(),
            "shap_when_missing": shap_df.loc[~has_value, c].mean(),
        })
    return pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False, ignore_index=True)


# --- 训练周内部的稳定性（稳健版对比用）---

def feature_drift(base: pd.DataFrame, recent: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """每个特征从 base 到 recent 的缺失率变化和 PSI。"""
    # 类别列用 base 的类别表转成整数编码再算 PSI：编码本身没有大小含义，
    # 但取值占比的变化同样会反映在编码分箱的占比上，足够用来发现漂移。
    categories = train_categories(base, text_columns(base, features))
    base_x = category_codes(align_categories(base[features], categories))
    recent_x = category_codes(align_categories(recent[features], categories))
    # base 里整列缺失、recent 里才有值的特征（数据源中途接入），metrics.psi 会给有值的部分单留一箱，
    # 算出来的 PSI 非常大，正好把这类漂移抓出来。
    rows = [{"feature": c,
             "missing_base": base_x[c].isna().mean(),
             "missing_recent": recent_x[c].isna().mean(),
             "psi": psi(base_x[c], recent_x[c])} for c in features]
    drift = pd.DataFrame(rows)
    drift["missing_shift"] = drift["missing_recent"] - drift["missing_base"]
    return drift.sort_values("psi", ascending=False, ignore_index=True)


def category_codes(X: pd.DataFrame) -> pd.DataFrame:
    """把 category 列换成整数编码（缺失仍为 NaN），其余列不变；用于算 PSI 和给 SHAP 图上色。"""
    cat_cols = X.select_dtypes(include="category").columns
    return X.assign(**{c: X[c].cat.codes.where(X[c].notna()).astype(float) for c in cat_cols})
