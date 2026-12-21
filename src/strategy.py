"""cutoff 曲线、换入换出和预期损失（阶段 3a）。

约定：score 越高越安全，批准规则是 score >= cutoff；target 里 1 = 坏。
数据里只有历史上被批准的贷款，所以这里的"通过率"都是"在历史批准人群里我们还会继续批准的比例"。
"""
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from scipy.stats import norm

from config import WEEK_ZERO_DATE
from src.data import load_model_table, load_scores

SWAP_GROUPS = ["both approve", "swap-in", "swap-out", "both reject"]
# 经济账（金额、月供、期数）和换入换出画像要用的宽表列。
EXTRA_COLUMNS = ["credamount_770a", "annuity_780a", "pmtnum_254l", "eir_270l", "dateofbirth_337d",
                 "avgdpdtolclosure24_3658938p", "lastrejectdate_50d", "mobilephncnt_593l",
                 "previouscontdistrict_112m"]


def load_strategy_frame() -> pd.DataFrame:
    """两个模型的 pd 和分数并排（后缀 _sc、_lgbm），再加上 EXTRA_COLUMNS。每行一笔申请。"""
    scorecard = load_scores("scorecard").rename(columns={"pd": "pd_sc", "score": "score_sc"})
    lgbm = load_scores("lgbm")[["case_id", "pd", "score"]].rename(columns={"pd": "pd_lgbm", "score": "score_lgbm"})
    extra = load_model_table(columns=["case_id", *EXTRA_COLUMNS])
    return scorecard.merge(lgbm, on="case_id").merge(extra, on="case_id")


# --- cutoff 取舍 ---

def cumulate_by_cutoff(score, **values) -> pd.DataFrame:
    """从最高分往下累加：每个不同的分数一行，表示 cutoff 定在这个分数时批准人群的累计量。

    values 里每一列都按"批准的人"求和，比如 n_bad=target、profit=单笔利润。
    """
    score = np.asarray(score, dtype=float)
    order = np.argsort(-score, kind="stable")
    s = score[order]
    table = pd.DataFrame({"cutoff": s, "n_approved": np.arange(1, len(s) + 1)})
    for name, v in values.items():
        table[name] = np.cumsum(np.asarray(v, dtype=float)[order])
    # 同分的人 cutoff 切不开，只能一起批或一起拒，所以每组同分只保留最后一行。
    last_of_tie = np.append(s[1:] != s[:-1], True)
    table = table[last_of_tie].reset_index(drop=True)
    table.insert(1, "approval_rate", table["n_approved"] / len(s))
    return table


def tradeoff_curve(score, target) -> pd.DataFrame:
    """每个可能的 cutoff 下的通过率和批准人群的坏账率。"""
    curve = cumulate_by_cutoff(score, n_bad=target)
    curve["bad_rate"] = curve["n_bad"] / curve["n_approved"]
    return curve


# 上线的 cutoff 是一个好记、好沟通的整数，不会是 591.37 分。分数取整（向下）以后，
# "score >= c" 和 "floor(score) >= c" 对整数 c 完全等价，所以在取整后的分数上做曲线，每一行就是一个整数 cutoff。

def cutoff_for_approval_rate(score, rate: float) -> float:
    """通过率最接近 rate 的整数 cutoff。"""
    curve = cumulate_by_cutoff(np.floor(score))
    return float(curve.loc[(curve["approval_rate"] - rate).abs().idxmin(), "cutoff"])


def max_approval_cutoff(score, target, max_bad_rate: float) -> float:
    """批准人群坏账率不超过 max_bad_rate 时，通过率最高的整数 cutoff。"""
    curve = tradeoff_curve(np.floor(score), target)
    ok = curve[curve["bad_rate"] <= max_bad_rate]
    return float(ok.loc[ok["approval_rate"].idxmax(), "cutoff"])


def approval_summary(score, target, cutoff: float) -> dict:
    """某个 cutoff 下的通过率、批准人数和批准人群坏账率。"""
    approve = np.asarray(score) >= cutoff
    return {"cutoff": cutoff, "approval_rate": approve.mean(), "n_approved": int(approve.sum()),
            "bad_rate": np.asarray(target)[approve].mean()}


# --- 换入换出 ---

def swap_groups(approve_champion, approve_challenger) -> pd.Categorical:
    """每个申请人在换入换出里属于哪一组。"""
    a = np.asarray(approve_champion, dtype=bool)
    b = np.asarray(approve_challenger, dtype=bool)
    group = np.select([a & b, ~a & b, a & ~b], SWAP_GROUPS[:3], SWAP_GROUPS[3])
    return pd.Categorical(group, categories=SWAP_GROUPS)


def swap_set(approve_champion, approve_challenger, target) -> pd.DataFrame:
    """四组（都批、只有挑战者批 = 换入、只有冠军批 = 换出、都拒）的人数、占比和坏账率。"""
    groups = swap_groups(approve_champion, approve_challenger)
    table = (pd.Series(np.asarray(target), name="target")
               .groupby(groups, observed=False).agg(n="size", n_bad="sum"))
    table["share"] = table["n"] / table["n"].sum()
    table["bad_rate"] = table["n_bad"] / table["n"]
    table.index.name = "group"
    return table


def swap_net_effect(table: pd.DataFrame) -> pd.Series:
    """从冠军换成挑战者的净效果：批准人数、坏样本数、批准人群坏账率怎么变。"""
    champion = table.loc[["both approve", "swap-out"]].sum()
    challenger = table.loc[["both approve", "swap-in"]].sum()
    return pd.Series({
        "champion_approved": champion["n"],
        "challenger_approved": challenger["n"],
        "champion_bad_rate": champion["n_bad"] / champion["n"],
        "challenger_bad_rate": challenger["n_bad"] / challenger["n"],
        # 都批、都拒两组不受影响，净效果全部来自换出的坏样本减去换入的坏样本。
        "bads_avoided": champion["n_bad"] - challenger["n_bad"],
    })


def applicant_profile(df: pd.DataFrame) -> pd.DataFrame:
    """画像用的几个直观特征。df 是 model_table 的行。"""
    return pd.DataFrame({
        "age": df["dateofbirth_337d"] / 365.25,
        # 历史还款行为那一整块特征（约 27 列）一起缺失，基本就是在本公司没有过往贷款的新客户。
        "new_customer": df["avgdpdtolclosure24_3658938p"].isna().astype(float),
        "never_rejected": df["lastrejectdate_50d"].isna().astype(float),
        "term_months": df["pmtnum_254l"],
        "amount": df["credamount_770a"],
        "annuity": df["annuity_780a"],
        "interest_rate": df["eir_270l"],
        "phone_shared": df["mobilephncnt_593l"],
    }, index=df.index)


def group_profile(profile: pd.DataFrame, groups) -> pd.DataFrame:
    """每组的人数和各特征的均值（0/1 特征的均值就是占比）；每列一组。"""
    groups = pd.Series(groups, index=profile.index, name="group")
    table = profile.groupby(groups, observed=False).mean().T
    table.loc["n"] = groups.value_counts()
    return table


# --- 预期损失和单位经济账 ---

def expected_loss(prob_default, ead, lgd: float) -> np.ndarray:
    """预期损失 EL = PD × LGD × EAD。"""
    return np.asarray(prob_default) * lgd * np.asarray(ead)


def loss_summary(prob_default, target, ead, lgd: float) -> dict:
    """一批贷款的总敞口、预期损失（用 pd 算）、实际损失（用标签算）和两者之比。"""
    ead_total = np.sum(ead)
    predicted = expected_loss(prob_default, ead, lgd).sum()
    # 把 pd 换成 0/1 标签，同一个公式算出来的就是实际损失：坏的贷款损失 LGD × EAD，好的为 0。
    actual = expected_loss(target, ead, lgd).sum()
    return {"ead": ead_total, "expected_loss": predicted, "actual_loss": actual,
            "expected_loss_rate": predicted / ead_total, "actual_loss_rate": actual / ead_total,
            "expected_over_actual": predicted / actual}


def weekly_loss(week, prob_default, target, ead, lgd: float) -> pd.DataFrame:
    """每周的敞口、预期损失和实际损失。"""
    data = pd.DataFrame({"week_num": np.asarray(week), "ead": np.asarray(ead, dtype=float),
                         "expected_loss": expected_loss(prob_default, ead, lgd),
                         "actual_loss": expected_loss(target, ead, lgd)})
    return data.groupby("week_num").sum()


def interest_income(annuity, term, amount) -> np.ndarray:
    """客户按期还完时付的利息和费用总额：月供 × 期数 − 本金。"""
    return np.asarray(annuity) * np.asarray(term) - np.asarray(amount)


def funding_cost(amount, term, annual_rate: float, avg_balance_share: float) -> np.ndarray:
    """整个期限的资金成本。等额本息的贷款平均只占用一部分本金（avg_balance_share）。"""
    return np.asarray(amount) * avg_balance_share * annual_rate * np.asarray(term) / 12


def loan_profit(prob_bad, income, ead, cost, lgd: float) -> np.ndarray:
    """单笔贷款的利润：好客户付清利息，坏客户损失 LGD × EAD，资金成本两种情况都要付。

    prob_bad 传模型 pd 得到预期利润，传真实 target（0/1）得到实际利润。
    坏客户违约前付过的利息没算进来，是偏保守的简化。
    """
    prob_bad = np.asarray(prob_bad)
    return (1 - prob_bad) * np.asarray(income) - expected_loss(prob_bad, ead, lgd) - np.asarray(cost)


def profit_curve(score, profit) -> pd.DataFrame:
    """每个 cutoff 下批准人群的总利润。"""
    return cumulate_by_cutoff(score, profit=profit)


def best_cutoff(curve: pd.DataFrame) -> pd.Series:
    """利润曲线上利润最大的那一行。"""
    return curve.loc[curve["profit"].idxmax()]


def at_cutoff(curve: pd.DataFrame, cutoff: float) -> pd.Series:
    """curve 里对应"批准 score >= cutoff"的那一行。"""
    # curve 按 cutoff 从高到低排，满足 >= cutoff 的最后一行就是批准人群正好为 score >= cutoff 的那一行。
    return curve[curve["cutoff"] >= cutoff].iloc[-1]


# --- 上线后修正 pd 的整体水平 ---

def matured_weeks(today: int, lag: int, window: int) -> tuple[int, int]:
    """站在第 today 周，标签已经成熟的最近 window 周（含两端）。"""
    # 第 w 周放出的贷款要观察 lag 周才知道好坏，所以只有 w <= today − lag 的标签能用。
    last = today - lag
    return last - window + 1, last


def earliest_recalibration_week(week, target, start_week: int, lag: int, min_bads: int) -> int | None:
    """从 start_week（比如冲击开始的那一周）起攒够 min_bads 个坏样本、而且这些标签都已成熟的最早一周。

    week、target 是批准人群的。返回的周号可能超出数据范围；到最后一周也攒不够时返回 None。
    """
    bads = pd.Series(np.asarray(target)).groupby(np.asarray(week)).sum().sort_index()
    cumulative = bads[bads.index >= start_week].cumsum()
    enough = cumulative[cumulative >= min_bads]
    # 第 w 周的标签要到第 w + lag 周才成熟，那时才能拿来校准。
    return None if enough.empty else int(enough.index[0]) + lag


def intercept_shift(prob_default, target) -> float:
    """只调截距：log-odds 整体平移多少，平均 pd 才等于实际坏账率。

    这正是"其余系数固定、只估截距"的逻辑回归的最大似然解（截距的得分方程就是 Σ(y − p) = 0）。
    所有人平移同样的量，排序不变，只修正整体水平。
    """
    z = logit(np.asarray(prob_default, dtype=float))
    bad_rate = np.mean(target)
    return brentq(lambda d: expit(z + d).mean() - bad_rate, -10, 10)


def shift_pd(prob_default, delta: float) -> np.ndarray:
    """把 pd 在 log-odds 上平移 delta。"""
    return expit(logit(np.asarray(prob_default, dtype=float)) + delta)


def week_start(week: int) -> pd.Timestamp:
    """第 week 周的第一天。"""
    return pd.Timestamp(WEEK_ZERO_DATE) + pd.Timedelta(weeks=week)


# --- 冠军挑战者测试 ---

def sample_size_per_arm(p1: float, p2: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """两组坏账率 p1、p2 的差异要在双侧检验下显著，每组至少需要多少笔批准的贷款（正态近似）。"""
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    return int(np.ceil(z ** 2 * (p1 * (1 - p1) + p2 * (1 - p2)) / (p1 - p2) ** 2))
