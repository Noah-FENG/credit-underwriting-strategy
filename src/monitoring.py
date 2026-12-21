"""每周稳定性监控和冷启动模拟（阶段 3b）。

监控指标分两类，区别在于要不要等标签：
- 输入类（分数 PSI、特征 PSI、缺失率、同一分数线下的通过率）：申请当周就能算，是最早的预警；
- 结果类（Gini、实际坏账率对平均 pd）：要等表现期结束、标签成熟才能算，
  上线后至少滞后 LABEL_LAG_WEEKS 周才看得到。

冷启动模拟一家从第 0 周开业的新公司：只能用标签已经成熟的周训练；上线后只有批了的贷款才有标签。
"""
from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from config import (ALERT_CONSECUTIVE_WEEKS, CI_Z, COLD_START_WEEKS, LABEL_LAG_WEEKS, MAX_BAD_RATE,
                    MIN_WEEKLY_BADS, N_CUTOFF_BANDS, OOT_WEEKS, REFIT_EVERY_WEEKS, SCORECARD_FEATURES,
                    STABILITY_SLOPE_WEIGHT, STABILITY_STD_WEIGHT, VALID_SHARE, WILSON_Z)
from src import challenger, scorecard
from src.data import pd_to_score, run_sql
from src.features import assign_bins, clean_features
from src.metrics import gini, psi_from_shares, quantile_edges, score_band_table


# --- 结果类指标：Gini、校准 ---

def auc_std_error(y_true, y_score) -> float:
    """AUC 的 DeLong 标准误（用秩计算）。"""
    # AUC 等于"每个坏样本排在多少比例的好样本前面"的平均数，也等于"每个好样本排在多少比例的坏样本后面"
    # 的平均数。这两组比例各自的方差，按样本数加权后相加，就是 AUC 的方差。
    y = np.asarray(y_true)
    s = np.asarray(y_score, dtype=float)
    bad, good = s[y == 1], s[y == 0]
    rank_all = rankdata(s)
    # 在全体里的秩减去在本组里的秩 = 排在它前面的另一组样本数（并列算半个）
    beats_good = (rank_all[y == 1] - rankdata(bad)) / len(good)
    below_bad = 1 - (rank_all[y == 0] - rankdata(good)) / len(bad)
    return float(np.sqrt(beats_good.var(ddof=1) / len(bad) + below_bad.var(ddof=1) / len(good)))


def weekly_gini(df: pd.DataFrame, pd_col: str = "pd", z: float = CI_Z) -> pd.DataFrame:
    """每周的 Gini 和置信区间；坏样本少于 MIN_WEEKLY_BADS 的周标为 few_bads。"""
    rows = []
    for week, g in df.groupby("week_num"):
        y, p = g["target"].to_numpy(), g[pd_col].to_numpy()
        rows.append({"week_num": week, "n": len(g), "n_bad": int(y.sum()),
                     "gini": gini(y, p), "gini_se": 2 * auc_std_error(y, p)})  # Gini = 2·AUC − 1
    table = pd.DataFrame(rows).set_index("week_num")
    table["ci_low"] = table["gini"] - z * table["gini_se"]
    table["ci_high"] = table["gini"] + z * table["gini_se"]
    table["few_bads"] = table["n_bad"] < MIN_WEEKLY_BADS
    return table


def weekly_calibration(df: pd.DataFrame, pd_col: str = "pd") -> pd.DataFrame:
    """每周的实际坏账率、平均预测 pd、两者之比（A/E）和偏差的 z 值。"""
    p = df[pd_col]
    table = (df.assign(_var=p * (1 - p))
               .groupby("week_num")
               .agg(n=("target", "size"), n_bad=("target", "sum"), bad_rate=("target", "mean"),
                    mean_pd=(pd_col, "mean"), _var=("_var", "sum")))
    table["ae_ratio"] = table["bad_rate"] / table["mean_pd"]
    # 偏差要和抽样误差比：如果 pd 是对的，坏样本数的方差是 Σ pd(1 − pd)。小周的坏账率本身就抖得厉害。
    table["z"] = (table["n_bad"] - table["n"] * table["mean_pd"]) / np.sqrt(table.pop("_var"))
    return table


def weekly_summary_sql() -> pd.DataFrame:
    """用 DuckDB 直接从两个分数文件出每周的监控底表（sql/40_weekly_monitoring.sql）。"""
    return run_sql("40_weekly_monitoring.sql")


# --- 输入类指标：PSI、缺失率 ---

def quantile_bins(base: pd.Series, values: pd.Series, n_bins: int = 10) -> np.ndarray:
    """按基准样本的分位数给 values 分箱（边界和 metrics.psi 一样，用 quantile_edges）；缺失值为 -1。"""
    inner = quantile_edges(base, n_bins)[1:-1]
    ids = np.searchsorted(inner, values.to_numpy(dtype=float), side="right")   # 区间 [a, b)，和 np.histogram 一致
    return np.where(values.isna(), -1, ids)


def raw_bins(base: pd.DataFrame, df: pd.DataFrame, n_bins: int = 10) -> pd.DataFrame:
    """每个特征的原始口径分箱：数值列按基准的分位数，文本列每个取值一箱，缺失单独一箱。"""
    out = {}
    for c in base.columns:
        if pd.api.types.is_numeric_dtype(df[c]):
            out[c] = quantile_bins(base[c], df[c], n_bins)
        else:
            out[c] = df[c].fillna("missing").to_numpy()
    return pd.DataFrame(out, index=df.index)


def scorecard_bins(model: dict, df: pd.DataFrame) -> pd.DataFrame:
    """评分卡每个入模变量的箱号，和打分用的是同一套分箱；用它算出来的 PSI 就是特征 CSI。"""
    x = clean_features(df[model["features"]])
    return pd.DataFrame({f: assign_bins(x[f], model["binnings"][f]) for f in model["features"]},
                        index=df.index)


def weekly_psi(bins, weeks, is_base) -> pd.Series:
    """每周相对基准样本的 PSI；bins 是已经分好的箱号（缺失也是一箱），is_base 标出基准行。"""
    bins, weeks = np.asarray(bins), np.asarray(weeks)
    # 基准分布只算一次；每周的分布用 crosstab 一次算完（每周一行），再一起和基准比
    base = pd.Series(bins[np.asarray(is_base)]).value_counts(normalize=True)
    share = pd.crosstab(weeks, bins, normalize="index")
    cols = share.columns.union(base.index)   # 只在一边出现的箱，另一边占比记 0
    psi = psi_from_shares(base.reindex(cols, fill_value=0).to_numpy(),
                          share.reindex(columns=cols, fill_value=0).to_numpy())
    return pd.Series(psi, index=share.index.rename("week_num"))


def weekly_feature_psi(bins: pd.DataFrame, weeks, is_base) -> pd.DataFrame:
    """每个特征（列）每周（行）的 PSI。"""
    return pd.DataFrame({c: weekly_psi(bins[c], weeks, is_base) for c in bins.columns})


def weekly_missing(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """每个特征（列）每周（行）的缺失率。"""
    return df[features].isna().groupby(df["week_num"]).mean()


def weekly_approval(score, weeks, cutoff: float, planned_rate: float) -> pd.DataFrame:
    """同一条分数线下的每周通过率，和定 cutoff 时的计划通过率比。

    分数线不动、通过率却变了，原因只有两种：申请人群真的变了，或者模型的输入坏了（比如数据断供）。
    shift 是相对计划通过率的偏离；z 是按二项分布算的偏离倍数，用来排除申请量很小的周的噪声。
    """
    approved = pd.Series(np.asarray(score) >= cutoff).groupby(np.asarray(weeks))
    out = pd.DataFrame({"n": approved.size(), "approval_rate": approved.mean()}).rename_axis("week_num")
    out["shift"] = out["approval_rate"] - planned_rate
    out["z"] = out["shift"] / np.sqrt(planned_rate * (1 - planned_rate) / out["n"])
    return out


# --- 告警回放和稳定性评分 ---

def first_alert_week(flags: pd.Series, consecutive: int = ALERT_CONSECUTIVE_WEEKS,
                     start_week: int = 0) -> int | None:
    """从 start_week 起，flags 第一次连续 consecutive 周为 True 的那一周；没有触发返回 None。"""
    flags = flags.sort_index().eq(True)
    run = flags.groupby((~flags).cumsum()).cumsum()  # 截至每一周已经连续触发了几周
    hit = run.index[(run >= consecutive) & (run.index >= start_week)]
    return int(hit[0]) if len(hit) else None


def replay_alerts(flags: pd.DataFrame, needs_label: list[str], lag: int = LABEL_LAG_WEEKS,
                  start_week: int = OOT_WEEKS[0],
                  consecutive: int = ALERT_CONSECUTIVE_WEEKS) -> pd.DataFrame:
    """回放每条规则（flags 的一列，行 = 周）：start_week 之后第一次触发在哪一周，上线后哪一周才看得到。

    needs_label 里的规则要等标签成熟，第 w 周的数据要到第 w + lag 周才算得出来。
    weeks_flagged_before 是 start_week 之前就满足条件的周数，用来看规则在开发期会不会乱报。
    """
    rows = []
    for rule in flags.columns:
        week = first_alert_week(flags[rule], consecutive, start_week)
        delay = lag if rule in needs_label else 0
        rows.append({"rule": rule, "needs_label": rule in needs_label, "first_week": week,
                     "known_at_week": None if week is None else week + delay,
                     "weeks_flagged_before": int(flags.loc[flags.index < start_week, rule].eq(True).sum())})
    return pd.DataFrame(rows).set_index("rule")


def stability_score(gini_by_week: pd.Series, slope_weight: float = STABILITY_SLOPE_WEIGHT,
                    std_weight: float = STABILITY_STD_WEIGHT) -> pd.Series:
    """竞赛稳定性评分及其组成部分：mean(gini) + 88 × min(0, 斜率) − 0.5 × std(残差)。

    x 用 0..n−1 的周序号：周是连续的时候，换成 WEEK_NUM 本身只改截距、不改斜率，评分不变。
    残差标准差用总体标准差（ddof = 0，np.std 的默认）。这两点 Kaggle 页面没写，是本项目的选择。
    """
    y = gini_by_week.sort_index().to_numpy(dtype=float)
    x = np.arange(len(y))
    slope, intercept = np.polyfit(x, y, 1)
    resid_std = np.std(y - (slope * x + intercept))
    score = y.mean() + slope_weight * min(0.0, slope) - std_weight * resid_std
    return pd.Series({"mean_gini": y.mean(), "slope": slope, "resid_std": resid_std, "score": score})


def period_metrics(target, prob, weeks) -> dict:
    """一段时间上的整体 Gini、A/E 和按周计算的竞赛稳定性评分。"""
    target, prob = np.asarray(target), np.asarray(prob)
    weekly = weekly_gini(pd.DataFrame({"week_num": np.asarray(weeks), "target": target, "pd": prob}))
    return {"n": len(target), "gini": gini(target, prob), "ae_ratio": target.mean() / prob.mean(),
            "stability": stability_score(weekly["gini"])["score"]}


# --- 冷启动 ---

def cold_start_holdout(rows: pd.DataFrame) -> np.ndarray:
    """冷启动用的留出行：第 0–63 周沿用 valid；OOT 周按 case_id 留出同样比例（VALID_SHARE）。"""
    # 新公司没有"OOT"这个概念。上线后新成熟的周也要留一部分出来，估分数段坏账率时才是模型没见过的样本。
    # 按 case_id 取模而不是随机抽，同一行不管出现在哪个子集里，留不留出都一样。
    by_id = (rows["case_id"] % round(1 / VALID_SHARE) == 0).to_numpy()
    return np.where((rows["split"] == "oot").to_numpy(), by_id, (rows["split"] == "valid").to_numpy())


def fit_predictor(rows: pd.DataFrame, kind: str) -> Callable[[pd.DataFrame], np.ndarray]:
    """在 rows 上训练一个评分卡或 LightGBM，返回"给任意行算 pd"的函数。

    留出行见 cold_start_holdout。评分卡只用非留出行拟合；LightGBM 用非留出行训练、
    留出行做 early stopping。留出行之后还要用来估分数段的坏账率。
    """
    holdout = cold_start_holdout(rows)
    fit_rows = rows[~holdout]
    if kind == "scorecard":
        model = scorecard.fit_scorecard(fit_rows, SCORECARD_FEATURES)
        return lambda df: scorecard.predict_pd(model, df)
    model = challenger.fit_lgbm(fit_rows, rows[holdout], challenger.lgbm_features(rows))
    return lambda df: challenger.predict_pd(model, df)


def learning_curve(df: pd.DataFrame, kind: str, windows: list[tuple[int, int]],
                   eval_rows: pd.DataFrame) -> pd.DataFrame:
    """在每个训练窗口（首周, 末周）上训练，在 eval_rows 的每个 period 上评估。

    gini_in_window 是窗口内留出行上的 Gini，和后面各段比，能看出模型离开训练期后掉了多少。
    """
    rows = []
    for first, last in windows:
        window = df[df["week_num"].between(first, last)]
        predict = fit_predictor(window, kind)
        holdout = cold_start_holdout(window)
        inside = window[holdout]
        info = {"model": kind, "window": f"{first}-{last}", "n_weeks": last - first + 1,
                "n_bad_fit": int(window.loc[~holdout, "target"].sum()),
                "gini_in_window": gini(inside["target"], predict(inside))}
        for period, g in eval_rows.groupby("period"):
            rows.append({**info, "period": period,
                         **period_metrics(g["target"], predict(g), g["week_num"])})
    return pd.DataFrame(rows)


def wilson_upper(n_bad, n, z: float = WILSON_Z):
    """坏账率的 Wilson 置信区间上界；z = 0 时就是点估计 n_bad / n，n = 0（没有信息）时为 NaN。"""
    # 样本少、坏账率又低的时候，正态近似的区间会偏窄甚至跑到 0 以下，Wilson 区间没有这个问题。
    n_bad, n = np.asarray(n_bad, dtype=float), np.asarray(n, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = n_bad / n
        center = p + z ** 2 / (2 * n)
        margin = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2))
        return (center + margin) / (1 + z ** 2 / n)


def band_cutoff_table(labelled_score, target, population_score, n_bands: int = N_CUTOFF_BANDS,
                      z: float = WILSON_Z) -> pd.DataFrame:
    """冷启动定 cutoff 用的分数段表，从最安全的一档往下排。

    和 3a 用的分数段表（metrics.score_band_table）不同的地方有两点：
    - 档位按申请人群（population_score，不管有没有标签）的分数分位数切，每档的坏账率用有标签的样本估，
      再取 Wilson 上界（z = 0 即点估计）；
    - cum_bad_rate 是"cutoff 定在这一档下沿时，批准人群的预计坏账率"，按申请人群里各档的占比加权，
      不按有标签的人数加权。没有标签的档坏账率为 NaN，累计值也是 NaN，不会被批。
    """
    # 占比必须来自申请人群，不能来自有标签的人：上线后被拒的人没有标签，
    # 如果按有标签的人加权，最危险的那部分人会从分母里消失，组合看起来比实际安全，cutoff 会越放越松。
    lower = np.unique(np.quantile(population_score, np.linspace(0, 1, n_bands + 1)[:-1]))
    # 两头放开：低于申请人群最低分的有标签样本也归入最危险的一档，不能丢掉
    edges = np.r_[-np.inf, lower[1:], np.inf]
    # 每档的人数和坏样本数用共用的分数段表（区间 [a, b)，从高分往下排），和 3a 的分档口径完全一样
    labelled = score_band_table(labelled_score, target, edges)
    population = score_band_table(population_score, np.zeros(len(population_score)), edges)
    table = pd.DataFrame({"score_from": lower[::-1],
                          "share": population["share"].to_numpy(),
                          "n_labelled": labelled["n"].to_numpy(), "n_bad": labelled["n_bad"].to_numpy()})
    table["bad_rate"] = wilson_upper(table["n_bad"], table["n_labelled"], z=0)
    table["bad_rate_upper"] = wilson_upper(table["n_bad"], table["n_labelled"], z)
    table["approval_rate"] = table["share"].cumsum()
    table["cum_bad_rate"] = (table["share"] * table["bad_rate_upper"]).cumsum() / table["approval_rate"]
    return table


def pick_cutoff(table: pd.DataFrame, max_bad_rate: float = MAX_BAD_RATE) -> float:
    """让批准人群预计坏账率不超过 max_bad_rate 的最低 cutoff；一档都不满足时返回 +inf（全拒）。"""
    # 只能从最安全的一档往下连续地批，累计坏账率一旦超标（或没有标签），后面的档就不再考虑。
    n_ok = int((table["cum_bad_rate"] <= max_bad_rate).cumprod().sum())
    return float(table["score_from"].iloc[n_ok - 1]) if n_ok else np.inf


def simulate_ramp_up(df: pd.DataFrame, kind: str, lag: int = LABEL_LAG_WEEKS, z: float = WILSON_Z,
                     max_bad_rate: float = MAX_BAD_RATE,
                     first_weeks: tuple[int, int] = COLD_START_WEEKS,
                     refit_every: int = REFIT_EVERY_WEEKS, max_stages: int | None = None) -> pd.DataFrame:
    """模拟新公司的放量过程，每个阶段一行。

    - 第 first_weeks[1] + lag 周上线：这时 first_weeks 内的标签刚好成熟。
    - 上线前公司按初始政策放款，数据里的申请都算批了；上线后只有分数过了 cutoff 的申请才有标签，
      之后的重训只能用这些人（只有批了的贷款才看得到好坏）。
    - 每 refit_every 周用所有已成熟的标签重训一次，重定 cutoff：每档坏账率在留出行上估、取 Wilson 上界，
      各档占比取最近 refit_every 周的全部申请（见 band_cutoff_table）。z = 0 就是按点估计定 cutoff。
      max_stages 限制模拟几个阶段（只看上线首个阶段时用 1）。
    阶段内的通过率、坏账率是事后用真实标签算的，当时的公司还看不到。
    """
    weeks = df["week_num"].to_numpy()
    last_week = int(weeks.max())
    go_live = first_weeks[1] + lag
    booked = weeks < go_live
    rows = []
    for start in list(range(go_live, last_week + 1, refit_every))[:max_stages]:
        end = min(start + refit_every - 1, last_week)
        labelled = df[booked & (weeks >= first_weeks[0]) & (weeks <= start - lag)]
        predict = fit_predictor(labelled, kind)
        holdout = labelled[cold_start_holdout(labelled)]
        applicants = df[(weeks >= start - refit_every) & (weeks < start)]  # 最近一个季度的全部申请
        table = band_cutoff_table(pd_to_score(predict(holdout)), holdout["target"],
                                  pd_to_score(predict(applicants)), z=z)
        cutoff = pick_cutoff(table, max_bad_rate)

        in_stage = (weeks >= start) & (weeks <= end)
        stage = df[in_stage]
        prob = predict(stage)
        approve = pd_to_score(prob) >= cutoff
        booked[in_stage] = approve
        y = stage["target"].to_numpy()
        planned = table.loc[table["score_from"] >= cutoff, "share"].sum()
        rows.append({
            "model": kind, "lag": lag, "z": z, "stage_weeks": f"{start}-{end}",
            "fit_weeks": f"{first_weeks[0]}-{start - lag}", "n_labelled": len(labelled),
            "cutoff": cutoff, "planned_approval": planned,
            "n_apps": len(stage), "approval_rate": approve.mean(),
            "approved_bad_rate": y[approve].mean() if approve.any() else np.nan,
            "approved_mean_pd": prob[approve].mean() if approve.any() else np.nan,
            "all_bad_rate": y.mean(), "gini": gini(y, prob),
            "n_approved": int(approve.sum()), "n_bad_approved": int(y[approve].sum()),
        })
    return pd.DataFrame(rows)


def ramp_up_summary(stages: pd.DataFrame) -> pd.Series:
    """把 simulate_ramp_up 的各阶段汇总成整段时间的通过率和批准人群坏账率。"""
    return pd.Series({
        "go_live_week": int(stages["stage_weeks"].iloc[0].split("-")[0]),
        "approval_rate": stages["n_approved"].sum() / stages["n_apps"].sum(),
        "approved_bad_rate": stages["n_bad_approved"].sum() / stages["n_approved"].sum(),
        "mean_gini": np.average(stages["gini"], weights=stages["n_apps"]),
    })
