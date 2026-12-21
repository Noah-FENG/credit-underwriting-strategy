"""手写的模型评估指标（AUC、Gini、KS、PSI），以及各阶段共用的两张表：按 split 的评估表、分数段表。

约定：y_true 里 1 = 坏（违约），0 = 好；y_score 越大表示越危险（比如预测的 PD）。
如果是"分数越高越安全"的评分，传进来时写成 -score。
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from config import SPLIT_ORDER


def auc_score(y_true, y_score) -> float:
    """随机抽一个坏样本和一个好样本，坏样本分数更高的概率（秩和公式）。"""
    y_true = np.asarray(y_true)
    ranks = rankdata(y_score)  # 分数相同的样本取平均秩，相当于这一对只算半个"排对"
    n_bad = y_true.sum()
    n_good = len(y_true) - n_bad
    # 坏样本秩和减去它可能取到的最小值，就是"坏排在好前面"的对数，再除以总对数。
    return (ranks[y_true == 1].sum() - n_bad * (n_bad + 1) / 2) / (n_bad * n_good)


def gini(y_true, y_score) -> float:
    """Gini 系数（又叫 accuracy ratio）= 2 × AUC − 1。"""
    return 2 * auc_score(y_true, y_score) - 1


def ks_stat(y_true, y_score) -> float:
    """坏样本和好样本的累计分数分布之间的最大差距。"""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    order = np.argsort(y_score)
    y, s = y_true[order], y_score[order]
    cum_bad = np.cumsum(y) / y.sum()
    cum_good = np.cumsum(1 - y) / (1 - y).sum()
    # cutoff 不可能把同分的人切开，所以只在每组同分的最后一行比较，否则并列分数会让 KS 虚高。
    last_of_tie = np.append(s[1:] != s[:-1], True)
    return float(np.max(np.abs(cum_bad - cum_good)[last_of_tie]))


# --- 分箱和 PSI ---

def quantile_edges(base, n_bins: int = 10) -> np.ndarray:
    """按基准样本（不含缺失）的分位数切 n_bins 箱的边界，首尾是正负无穷。PSI 和分数段表都用它。

    首尾换成无穷，超出基准范围的新值也能落进首尾两箱。分位数重复时（取值很少的变量）只留一个，箱会少于 n_bins。
    基准全缺失或只有一个取值时也至少留一箱，否则 actual 里新出现的有值样本会被漏算、PSI 被低估。
    代价：基准只有一个取值时只有这一箱，actual 里冒出的新取值也落在这里，只有缺失率的变化会算进 PSI。
    """
    base = np.asarray(base, dtype=float)
    observed = base[~np.isnan(base)]
    inner = np.unique(np.quantile(observed, np.linspace(0, 1, n_bins + 1)))[1:-1] if observed.size else []
    return np.concatenate([[-np.inf], inner, [np.inf]])


def psi_from_shares(expected_share, actual_share):
    """箱已经分好时的 PSI = Σ (a − e) × ln(a / e)，a、e 是同一套箱上的占比，最后一维是箱。

    expected_share 是一行（基准分布）、actual_share 是多行（比如每周一行）时，每行返回一个 PSI：
    基准分布只算一次，所有周一起比。
    """
    # 空箱会让 log(a / e) 变成无穷大，给一个极小的下限让 PSI 保持有限。
    e = np.clip(np.asarray(expected_share, dtype=float), 1e-6, None)
    a = np.clip(np.asarray(actual_share, dtype=float), 1e-6, None)
    return np.sum((a - e) * np.log(a / e), axis=-1)


def psi(expected, actual, n_bins: int = 10) -> float:
    """以 expected 为基准，计算 actual 的群体稳定性指数（PSI）。

    按基准样本的分位数切箱（quantile_edges），使每箱约占基准的 1/n_bins；缺失值单独一箱，
    因为缺失率变了本身就是一种漂移。
    经验阈值：< 0.1 稳定，0.1–0.25 需要关注，> 0.25 明显漂移（config.PSI_WARN、PSI_ALERT）。
    """
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    edges = quantile_edges(expected, n_bins)
    return float(psi_from_shares(_bin_shares(expected, edges), _bin_shares(actual, edges)))


def _bin_shares(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """每箱的占比，最后一个是缺失箱。"""
    counts = np.histogram(x[~np.isnan(x)], bins=edges)[0]
    counts = np.append(counts, np.isnan(x).sum())
    return counts / len(x)


# --- 各阶段共用的两张表 ---

def performance_by_split(scored: pd.DataFrame) -> pd.DataFrame:
    """每个 split 的样本量、坏账率、平均预测 pd、AUC、Gini 和 KS；scored 要有 split、target、pd 三列。"""
    rows = {}
    for split, g in scored.groupby("split"):
        y, p = g["target"].to_numpy(), g["pd"].to_numpy()
        rows[split] = {"n": len(g), "bad_rate": y.mean(), "mean_pd": p.mean(),
                       "auc": auc_score(y, p), "gini": gini(y, p), "ks": ks_stat(y, p)}
    table = pd.DataFrame(rows).T
    return table.reindex([s for s in SPLIT_ORDER if s in table.index]).astype({"n": int})


def score_band_table(score, target, edges, **values) -> pd.DataFrame:
    """分数段表：按 edges 把分数切档，从最高分（最安全）一档往下排。

    区间是 [a, b)，和批准规则 score >= cutoff 一致：cutoff 定在某档下沿，就是本档及以上全批。
    每档有人数 n、坏样本数 n_bad、占比 share、坏账率 bad_rate；values 里的列按档求和，
    比如 ead=金额、profit=利润、pd=预测 pd（除以 n 就是平均 pd）。
    cum_approval_rate、cum_bad_rate：cutoff 定在本档下沿时的通过率和批准人群坏账率。
    """
    band = pd.cut(np.asarray(score, dtype=float), edges, right=False)
    data = pd.DataFrame({"target": np.asarray(target), **{k: np.asarray(v) for k, v in values.items()}})
    table = (data.groupby(band, observed=False)
                 .agg(n=("target", "size"), n_bad=("target", "sum"), **{k: (k, "sum") for k in values})
                 .sort_index(ascending=False))
    table["share"] = table["n"] / table["n"].sum()
    table["bad_rate"] = table["n_bad"] / table["n"]
    table["cum_approval_rate"] = table["n"].cumsum() / table["n"].sum()
    table["cum_bad_rate"] = table["n_bad"].cumsum() / table["n"].cumsum()
    table.index = table.index.astype(str)
    table.index.name = "score_band"
    return table[["n", "share", "n_bad", "bad_rate", *values, "cum_approval_rate", "cum_bad_rate"]]
