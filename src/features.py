"""评分卡用的分箱、WOE 和 IV（阶段 2a）。

WOE 的符号约定（全项目统一，和 toad 相同）：

    WOE = ln(该箱坏样本数 / 全部坏样本数) − ln(该箱好样本数 / 全部好样本数)

WOE > 0 表示这一箱比总体更危险，WOE < 0 表示更安全。所以逻辑回归里每个 WOE 变量的
系数都应该是正的；出现负系数，说明这个变量和别的变量信息重叠、在"打架"，要剔除。

分箱流程（只在训练数据上拟合）：
1. 初始分箱：数值变量按分位数切 N_INIT_BINS 箱；类别变量每个取值一箱，稀有取值并成一组，
   再按坏账率排序，这样类别变量的箱也有了顺序，可以和数值变量走同一套合并规则。
2. 合并太小的箱：每箱至少占 MIN_BIN_SHARE 的样本。
3. 合并成单调：坏账率随箱的顺序只升不降（或只降不升），评分卡才讲得通。
4. 卡方合并：反复合并最相似的相邻两箱，直到不超过 MAX_BINS 箱。
缺失值始终单独一箱。

合并过程中，一个箱用一个小字典表示：
{"members": 合进来的初始箱（数值变量是初始箱的上边界，类别变量是类别取值）, "n": 样本数, "n_bad": 坏样本数}
"""
import numpy as np
import pandas as pd

from config import (CORR_MAX, DOB_VALID_AGE, EXCLUDED_FEATURES, IV_MIN, MANUAL_CUTS, MAX_BINS,
                    MAX_MISSING_RISE, MIN_BIN_SHARE, N_INIT_BINS, NEGATIVE_DATES_AS_MISSING,
                    NON_MONOTONIC, PSI_ALERT, RARE_SHARE)
from src.data import suffix
from src.metrics import psi_from_shares

MISSING_BIN = -1  # 缺失值所在的箱号
UNSEEN_BIN = -2   # 类别变量里训练时没出现过的取值


def clean_features(x: pd.DataFrame,
                   negative_dates_as_missing: bool = NEGATIVE_DATES_AS_MISSING) -> pd.DataFrame:
    """评分卡的预处理：年龄异常值置为缺失，可选把晚于决策日的日期（负天数）置为缺失。"""
    x = x.copy()
    if "dateofbirth_337d" in x:
        # 正常申请人在 21–76 岁之间，0.2 岁、120 岁这类值只能是录入错误。
        age = x["dateofbirth_337d"] / 365.25
        x["dateofbirth_337d"] = x["dateofbirth_337d"].where(age.between(*DOB_VALID_AGE))
    if negative_dates_as_missing:
        date_cols = [c for c in x.columns if suffix(c) == "D"]
        x[date_cols] = x[date_cols].mask(x[date_cols] < 0)
    return x


def _bad_rate(b: dict) -> float:
    return b["n_bad"] / b["n"]


def _merge_pair(bins: list[dict], i: int) -> None:
    """把第 i 箱和第 i + 1 箱并成一箱（原地修改）。"""
    a, b = bins[i], bins[i + 1]
    bins[i:i + 2] = [{"members": a["members"] + b["members"],
                      "n": a["n"] + b["n"], "n_bad": a["n_bad"] + b["n_bad"]}]


def initial_numeric_bins(x: pd.Series, y: pd.Series, n_bins: int = N_INIT_BINS) -> list[dict]:
    """按分位数切初始箱（只看非缺失值）；第 k 箱 = (第 k-1 个切点, 第 k 个切点]。"""
    has_value = x.notna().to_numpy()
    if not has_value.any():
        return []
    values = x.to_numpy(dtype=float)[has_value]
    target = y.to_numpy()[has_value]
    # 分位点有重复时（比如大量取 0 的计数类变量）去重，箱数会少于 n_bins。
    cuts = np.unique(np.quantile(values, np.linspace(0, 1, n_bins + 1)[1:-1]))
    ids = np.searchsorted(cuts, values, side="left")
    n = np.bincount(ids, minlength=len(cuts) + 1)
    n_bad = np.bincount(ids, weights=target, minlength=len(cuts) + 1)
    uppers = [*cuts, np.inf]
    return [{"members": [u], "n": int(k), "n_bad": int(b)}
            for u, k, b in zip(uppers, n, n_bad) if k > 0]


def initial_categorical_bins(x: pd.Series, y: pd.Series, rare_share: float = RARE_SHARE) -> list[dict]:
    """每个类别一箱，稀有类别并成一组，按坏账率从低到高排序。"""
    stats = y.groupby(x).agg(["size", "sum"])  # 缺失值不参与分组
    rare = stats["size"] < rare_share * len(x)
    bins = [{"members": [cat], "n": int(row["size"]), "n_bad": int(row["sum"])}
            for cat, row in stats[~rare].iterrows()]
    if rare.any():
        # 高基数列（如 220 个地区）大部分取值都很稀有，先并成一组，避免按几十个样本估坏账率。
        bins.append({"members": list(stats.index[rare]), "n": int(stats.loc[rare, "size"].sum()),
                     "n_bad": int(stats.loc[rare, "sum"].sum())})
    return sorted(bins, key=_bad_rate)


def merge_small_bins(bins: list[dict], min_n: float) -> list[dict]:
    """从最小的箱开始，把样本数不足 min_n 的箱并到坏账率更接近的相邻箱。"""
    bins = list(bins)
    while len(bins) > 1:
        i = min(range(len(bins)), key=lambda k: bins[k]["n"])
        if bins[i]["n"] >= min_n:
            break
        if i == 0:
            merge_left = False
        elif i == len(bins) - 1:
            merge_left = True
        else:
            rate = _bad_rate(bins[i])
            merge_left = abs(_bad_rate(bins[i - 1]) - rate) <= abs(_bad_rate(bins[i + 1]) - rate)
        _merge_pair(bins, i - 1 if merge_left else i)
    return bins


def merge_to_monotonic(bins: list[dict]) -> list[dict]:
    """合并相邻箱，直到坏账率随箱的顺序单调；方向由坏账率和箱序号的相关系数决定。"""
    bins = list(bins)
    if len(bins) < 3:
        return bins
    direction = np.sign(np.corrcoef(np.arange(len(bins)), [_bad_rate(b) for b in bins])[0, 1])
    i = 0
    while i < len(bins) - 1:
        if (_bad_rate(bins[i + 1]) - _bad_rate(bins[i])) * direction < 0:
            _merge_pair(bins, i)
            i = max(i - 1, 0)  # 合并后的新箱可能又和左边的箱不单调，退一步再查
        else:
            i += 1
    return bins


def _chi2(a: dict, b: dict) -> float:
    """相邻两箱的 2×2 列联表（箱 × 好坏）的卡方统计量；越小说明两箱的坏账率越像。"""
    observed = np.array([[a["n_bad"], a["n"] - a["n_bad"]], [b["n_bad"], b["n"] - b["n_bad"]]])
    expected = observed.sum(axis=1, keepdims=True) * observed.sum(axis=0, keepdims=True) / observed.sum()
    return float(np.sum((observed - expected) ** 2 / np.where(expected > 0, expected, 1)))


def chi_merge(bins: list[dict], max_bins: int = MAX_BINS) -> list[dict]:
    """反复合并卡方值最小的相邻两箱，直到箱数不超过 max_bins。"""
    bins = list(bins)
    while len(bins) > max_bins:
        chi2 = [_chi2(bins[i], bins[i + 1]) for i in range(len(bins) - 1)]
        _merge_pair(bins, int(np.argmin(chi2)))
    return bins


def assign_bins(x: pd.Series, binning: dict) -> np.ndarray:
    """把原始取值换成箱号；缺失为 MISSING_BIN，类别变量里没见过的取值为 UNSEEN_BIN。"""
    is_missing = x.isna().to_numpy()
    if binning["kind"] == "numeric":
        ids = np.searchsorted(binning["cuts"], x.to_numpy(dtype=float), side="left")
        return np.where(is_missing, MISSING_BIN, ids)
    ids = x.map(binning["groups"]).to_numpy(dtype=float)
    return np.where(is_missing, MISSING_BIN, np.where(np.isnan(ids), UNSEEN_BIN, ids)).astype(int)


def woe_table(bins: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    """每箱的样本数、坏样本数、坏账率、WOE 和 IV 贡献（行 = 箱号）。"""
    t = pd.DataFrame({"bin": bins, "y": y}).groupby("bin")["y"].agg(n="size", n_bad="sum")
    t["bad_rate"] = t["n_bad"] / t["n"]
    # 某箱坏（或好）样本数为 0 时 WOE 是无穷大；和 toad 一样按 1 个样本算，避免 log(0)。
    bad = t["n_bad"].clip(lower=1)
    good = (t["n"] - t["n_bad"]).clip(lower=1)
    bad_share = bad / t["n_bad"].sum()
    good_share = good / (t["n"] - t["n_bad"]).sum()
    t["woe"] = np.log(bad_share / good_share)
    t["iv"] = (bad_share - good_share) * t["woe"]
    return t


def bin_labels(binning: dict, bins) -> list[str]:
    """箱号对应的可读标签，例如 "(30, 45]"、"missing"。"""
    if binning["kind"] == "numeric":
        edges = [-np.inf, *binning["cuts"], np.inf]
        labels = {b: f"({edges[b]:g}, {edges[b + 1]:g}" + (")" if b == len(edges) - 2 else "]")
                  for b in range(len(edges) - 1)}
    else:
        labels = {}
        for cat, b in sorted(binning["groups"].items()):
            labels[b] = f"{labels[b]}, {cat}" if b in labels else cat
    labels.update({MISSING_BIN: "missing", UNSEEN_BIN: "unseen value"})
    return [labels[b] for b in bins]


def fit_binning(x: pd.Series, y: pd.Series, monotonic: bool = True,
                cuts: list[float] | None = None) -> dict:
    """在一个特征上拟合分箱，返回分箱规则和 WOE 表。

    数值变量：{"kind": "numeric", "cuts": [...], "table": ...}
    类别变量：{"kind": "categorical", "groups": {取值: 箱号}, "table": ...}
    给了 cuts 就直接用这些切点（人工调整分箱时用），跳过自动分箱。
    """
    if pd.api.types.is_numeric_dtype(x):
        if cuts is None:
            bins = merge_small_bins(initial_numeric_bins(x, y), MIN_BIN_SHARE * len(x))
            if monotonic:
                bins = merge_to_monotonic(bins)
            cuts = [b["members"][-1] for b in chi_merge(bins)[:-1]]
        binning = {"kind": "numeric", "cuts": [float(c) for c in cuts]}
    else:
        bins = chi_merge(merge_small_bins(initial_categorical_bins(x, y), MIN_BIN_SHARE * len(x)))
        binning = {"kind": "categorical",
                   "groups": {cat: i for i, b in enumerate(bins) for cat in b["members"]}}

    table = woe_table(assign_bins(x, binning), y.to_numpy())
    # 缺失箱总是列出来：上线后数据源断了、突然出现大量缺失时，分数表里要有明确的去处。
    # 缺失样本太少时 WOE 估不准，按总体平均风险处理（WOE = 0）。
    if MISSING_BIN not in table.index:
        table.loc[MISSING_BIN] = [0, 0, np.nan, 0.0, 0.0]
    if table.at[MISSING_BIN, "n"] < RARE_SHARE * len(x):
        table.loc[MISSING_BIN, ["woe", "iv"]] = 0.0
    if binning["kind"] == "categorical":
        table.loc[UNSEEN_BIN] = [0, 0, np.nan, 0.0, 0.0]
    table = table.sort_index().astype({"n": int, "n_bad": int})
    table.insert(0, "label", bin_labels(binning, table.index))
    binning["table"] = table
    return binning


def fit_binnings(x: pd.DataFrame, y: pd.Series,
                 manual_cuts: dict[str, list[float]] = MANUAL_CUTS) -> dict[str, dict]:
    """对每一列拟合分箱；manual_cuts 里有的特征用人工切点，NON_MONOTONIC 里的不强制单调。"""
    return {f: fit_binning(x[f], y, monotonic=f not in NON_MONOTONIC, cuts=manual_cuts.get(f))
            for f in x.columns}


def woe_transform(x: pd.DataFrame, binnings: dict[str, dict]) -> pd.DataFrame:
    """把每个特征换成所在箱的 WOE；WOE 表里没有的箱记为 0（按总体平均风险处理）。"""
    return pd.DataFrame(
        {f: pd.Series(assign_bins(x[f], b)).map(b["table"]["woe"]).fillna(0.0).to_numpy()
         for f, b in binnings.items()},
        index=x.index,
    )


def information_values(binnings: dict[str, dict]) -> pd.Series:
    """每个特征的 IV，从高到低排序。"""
    iv = pd.Series({f: b["table"]["iv"].sum() for f, b in binnings.items()}, name="iv")
    return iv.sort_values(ascending=False)


def bin_psi(expected: np.ndarray, actual: np.ndarray) -> float:
    """两组样本在同一套分箱上的 PSI：传进来的是箱号（已经分好箱），公式见 src/metrics.py:psi_from_shares。"""
    e = pd.Series(expected).value_counts(normalize=True)
    a = pd.Series(actual).value_counts(normalize=True)
    e, a = e.align(a, fill_value=0)   # 只在一边出现的箱，另一边占比记 0
    return float(psi_from_shares(e.to_numpy(), a.to_numpy()))


def stability_table(x: pd.DataFrame, binnings: dict[str, dict], early: np.ndarray) -> pd.DataFrame:
    """前后两段（early 为 True 的行 vs 其余行）的分箱分布 PSI 和缺失率。"""
    psi = {f: bin_psi(assign_bins(x[f][early], b), assign_bins(x[f][~early], b))
           for f, b in binnings.items()}
    return pd.DataFrame({"psi": pd.Series(psi), "missing_early": x[early].isna().mean(),
                         "missing_late": x[~early].isna().mean()})


def _rule_reason(row: pd.Series) -> str:
    if row.name in EXCLUDED_FEATURES:
        return f"excluded: {EXCLUDED_FEATURES[row.name]}"
    if row["iv"] < IV_MIN:
        return f"IV < {IV_MIN}"
    if row["psi"] > PSI_ALERT:
        return f"PSI > {PSI_ALERT}"
    if row["missing_late"] - row["missing_early"] > MAX_MISSING_RISE:
        return "missing rate rising"
    return ""


def screen_features(report: pd.DataFrame, woe: pd.DataFrame) -> pd.Series:
    """按顺序套用筛选规则，返回每个特征的剔除原因（通过的为空字符串）。

    report 要有 iv、psi、missing_early、missing_late 四列（行 = 特征）。
    规则依次是：业务排除 → IV 太低 → 分布漂移 → 数据源萎缩 → 和 IV 更高的变量高度相关。
    """
    reason = report.apply(_rule_reason, axis=1)
    passed = reason.index[reason == ""]
    for f, partner in drop_correlated(woe[passed], report.loc[passed, "iv"], CORR_MAX).items():
        reason[f] = f"corr > {CORR_MAX} with {partner}"
    return reason


def drop_correlated(woe: pd.DataFrame, iv: pd.Series, max_corr: float) -> dict[str, str]:
    """按 IV 从高到低逐个保留特征，和已保留特征的 |相关系数| 超过 max_corr 的剔除。

    返回 {被剔除的特征: 和它高度相关、IV 更高而被保留的特征}。
    """
    order = list(iv.sort_values(ascending=False).index)
    corr = pd.DataFrame(np.abs(np.corrcoef(woe[order].to_numpy(), rowvar=False)),
                        index=order, columns=order)
    kept, dropped = [], {}
    for f in order:
        partner = corr.loc[f, kept].idxmax() if kept else None
        if partner is not None and corr.at[f, partner] > max_corr:
            dropped[f] = partner
        else:
            kept.append(f)
    return dropped
