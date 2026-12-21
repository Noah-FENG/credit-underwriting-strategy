"""WOE + 逻辑回归评分卡（阶段 2a）。

分数和 PD 一一对应（刻度见 config.py：好坏比 50:1 时 600 分，PDO = 20）：

    score = offset + factor × ln((1 − pd) / pd) = offset − factor × logit(pd)

逻辑回归给出 logit(pd) = b0 + Σ b_i × WOE_i，代入得

    score = (offset − factor × b0) + Σ (−factor × b_i × WOE_i)
          =        基础分           +   每个变量所在箱的得分

所以"基础分 + 各变量分箱得分"（不取整）和 pd_to_score(pd) 完全一致。WOE 越大越危险、
系数为正，所以危险的箱得分为负，安全的箱得分为正。

对外接口（3b 冷启动直接调用）：
    model = fit_scorecard(train_rows, features)   # train_rows 是 model_table 的任意子集
    pd_hat = predict_pd(model, any_rows)
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from config import MANUAL_CUTS
from src.data import score_scale
from src.features import assign_bins, clean_features, fit_binnings, woe_transform
from src.metrics import auc_score


def fit_logit(woe: pd.DataFrame, y: pd.Series) -> LogisticRegression:
    """不加正则的逻辑回归：评分卡要的是真实尺度的 PD 和能直接解释的系数。"""
    return LogisticRegression(alpha=0.0, solver="newton-cholesky").fit(woe, y)


def forward_select(woe: pd.DataFrame, y: pd.Series, candidates: list[str],
                   max_features: int, min_gain: float) -> pd.DataFrame:
    """前向逐步选择：每一步加入让 AUC 提升最多、且所有系数仍为正的变量。

    AUC 提升不到 min_gain、或者已选满 max_features 个时停止。
    返回每一步加入的变量和加入后的 AUC。
    """
    selected, steps, current_auc = [], [], 0.5
    while len(selected) < max_features:
        best_feature, best_auc = None, current_auc
        for f in candidates:
            if f in selected:
                continue
            cols = selected + [f]
            lr = fit_logit(woe[cols], y)
            if (lr.coef_ <= 0).any():  # 加进来会让某个系数反号，说明信息重叠，跳过
                continue
            auc = auc_score(y, lr.decision_function(woe[cols]))
            if auc > best_auc:
                best_feature, best_auc = f, auc
        if best_feature is None or best_auc - current_auc < min_gain:
            break
        selected.append(best_feature)
        steps.append({"feature": best_feature, "auc": best_auc, "auc_gain": best_auc - current_auc})
        current_auc = best_auc
    return pd.DataFrame(steps)


def auc_drop_if_removed(woe: pd.DataFrame, y: pd.Series, features: list[str]) -> pd.Series:
    """每个变量单独拿掉、其余变量重新拟合后，AUC 下降多少。下降很小说明它的信息已被别的变量覆盖。"""
    full = auc_score(y, fit_logit(woe[features], y).decision_function(woe[features]))
    drops = {}
    for f in features:
        rest = [c for c in features if c != f]
        drops[f] = full - auc_score(y, fit_logit(woe[rest], y).decision_function(woe[rest]))
    return pd.Series(drops, name="auc_drop").sort_values()


def fit_scorecard(train: pd.DataFrame, features: list[str],
                  manual_cuts: dict[str, list[float]] = MANUAL_CUTS) -> dict:
    """在任意训练子集上拟合评分卡：预处理 → 分箱和 WOE → 逻辑回归。

    train 是 model_table 的若干行（要有 target 列）。manual_cuts 默认用 config 里的人工切点，
    传 {} 则全部自动分箱。没有信息（WOE 全为 0）的变量直接剔除；
    系数不为正的变量逐个剔除后重新拟合，保证所有变量的方向都和 WOE 约定一致。
    返回 {"features", "binnings", "intercept", "coef", "dropped"}，dropped 记录剔除原因。
    """
    x = clean_features(train[features])
    y = train["target"]
    binnings = fit_binnings(x, y, manual_cuts)
    woe = woe_transform(x, binnings)
    # 小样本（比如冷启动只有 12 周）里，某个特征可能整列缺失，WOE 全为 0，没法估系数。
    dropped = {f: "no information (all WOE = 0)" for f in features if woe[f].abs().max() == 0}
    kept = [f for f in features if f not in dropped]
    while True:
        lr = fit_logit(woe[kept], y)
        coef = pd.Series(lr.coef_[0], index=kept)
        if (coef > 0).all():
            break
        worst = coef.idxmin()
        dropped[worst] = f"non-positive coefficient ({coef[worst]:.3f})"
        kept.remove(worst)
    return {"features": kept, "binnings": {f: binnings[f] for f in kept},
            "intercept": float(lr.intercept_[0]), "coef": coef.to_dict(), "dropped": dropped}


def predict_pd(model: dict, df: pd.DataFrame) -> np.ndarray:
    """用拟合好的评分卡给任意行算 PD。"""
    woe = woe_transform(clean_features(df[model["features"]]), model["binnings"])
    coef = np.array([model["coef"][f] for f in model["features"]])
    return 1 / (1 + np.exp(-(model["intercept"] + woe.to_numpy() @ coef)))


def points_table(model: dict) -> pd.DataFrame:
    """分数表：第一行是基础分，其余每行是一个变量的一箱及其得分（不取整）。"""
    factor, offset = score_scale()   # 和 src/data.py:pd_to_score 是同一个刻度
    base = pd.DataFrame([{"feature": "(base)", "bin": 0, "label": "base points",
                          "points": offset - factor * model["intercept"]}])
    parts = [base]
    for f in model["features"]:
        t = model["binnings"][f]["table"].reset_index()
        t.insert(0, "feature", f)
        t["share"] = t["n"] / t["n"].sum()
        t["coef"] = model["coef"][f]
        t["points"] = -factor * model["coef"][f] * t["woe"]
        parts.append(t)
    cols = ["feature", "bin", "label", "n", "share", "bad_rate", "woe", "coef", "points"]
    return pd.concat(parts, ignore_index=True).reindex(columns=cols).astype({"n": "Int64"})


def score_by_points(model: dict, df: pd.DataFrame) -> np.ndarray:
    """查分数表打分：基础分 + 每个变量所在箱的得分。应当等于 pd_to_score(predict_pd(...))。"""
    points = points_table(model)
    x = clean_features(df[model["features"]])
    total = np.full(len(df), points.loc[points["feature"] == "(base)", "points"].iloc[0])
    for f in model["features"]:
        lookup = points[points["feature"] == f].set_index("bin")["points"]
        # WOE 表里没有的箱，WOE 按 0 处理，得分也是 0。
        total += pd.Series(assign_bins(x[f], model["binnings"][f])).map(lookup).fillna(0.0).to_numpy()
    return total
