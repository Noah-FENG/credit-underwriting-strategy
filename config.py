"""全项目共用的常量：路径、时间切分、清洗阈值、分数刻度。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
SQL_DIR = ROOT / "sql"
FIGURES_DIR = ROOT / "reports" / "figures"
STYLE_FILE = ROOT / "reports" / "style.mplstyle"
MODEL_TABLE = PROCESSED_DIR / "model_table.parquet"
DROPPED_COLUMNS = PROCESSED_DIR / "dropped_columns.csv"

SEED = 42

# --- 时间切分（WEEK_NUM 0 = 从 2019-01-01（周二）开始的那一周，最后一周是 91）---
# 按周切分而不是随机切分，是为了模拟模型上线后的真实情况：用过去的数据建模，
# 在没见过的申请上检验。第 64 周（2020-03-24）COVID 冲击开始、申请量断崖下跌，
# 所以 OOT 期同时也是一次模型稳定性的压力测试。
TRAIN_WEEKS = (0, 63)        # 含两端
OOT_WEEKS = (64, 91)         # 含两端
VALID_SHARE = 0.2            # 从训练周里随机留出的同期验证集比例
SPLIT_ORDER = ["train", "valid", "oot"]   # 按 split 出表时的行顺序

# 新开业的放贷机构手里只有最初几周的申请（notebook 07 用）。
COLD_START_WEEKS = (0, 11)   # 含两端，前 12 周 = 一个季度
# 这是假设，不是数据给的：Kaggle 没有公布 target 的表现期长度。
# 原来取 13 周，3c 的 vintage 分析（notebook 08）发现偏乐观：13 周约是 3–4 个账龄月，这时"逾期 60 天以上"
# 只出现了最终水平的 1.5%–17%，主办方也说标签滞后"可能半年甚至更久"。基准改为 26 周（约半年），
# 13 周作为乐观情景，39、52 周作为压力情景。
LABEL_LAG_WEEKS = 26

# --- 基础清洗（规则只看 train，保证 valid 和 OOT 是干净的留出集）---
MASKED_NULL = "a55475b1"     # 每个 M 列里出现最多的值，表现和空值一样
MAX_MISSING_RATE = 0.95
MAX_FUTURE_DATE_SHARE = 0.5  # 大部分日期晚于决策日的列是流程时间戳，审批时还拿不到

ID_COLS = ["case_id", "week_num", "target", "split"]

# --- PSI（群体稳定性指数）：2a 筛选变量、2b 稳健版、3b 监控共用同一组阈值 ---
PSI_WARN = 0.10              # 行业惯例：< 0.1 稳定，0.1–0.25 关注，> 0.25 明显漂移
PSI_ALERT = 0.25
PSI_SPLIT_WEEK = 32          # 只用训练周检查稳定性时，比较第 0–31 周和第 32–63 周

# --- 所有模型共用的分数刻度：好坏比 50:1 时为 600 分，PDO = 20 ---
SCORE_BASE = 600
SCORE_BASE_ODDS = 50
SCORE_PDO = 20

# --- 阶段 2a：评分卡（features.py、scorecard.py）---
N_INIT_BINS = 20             # 数值变量先按分位数切 20 箱，再往下合并
MIN_BIN_SHARE = 0.05         # 每箱至少占 5% 的样本，箱太小 WOE 估不稳
MAX_BINS = 6                 # 不含缺失箱。箱太多评分卡难解释，也容易过拟合
# 占比不到 0.5% 的组单独估坏账率不可靠：稀有类别先并成一组再参与合并；
# 缺失箱比这还小时 WOE 记为 0，按总体平均风险处理。
RARE_SHARE = 0.005
DOB_VALID_AGE = (18, 100)    # dateofbirth_337d 换算成岁后超出这个范围的，视为录入错误
# 晚于决策日的日期（负天数）保留，不置为缺失。负值行的坏账率和"0–13 天前"的行一样，
# 表现得就是"刚刚发生"；分箱后它们也都落在最近的一箱。对比实验见 notebook 02。
NEGATIVE_DATES_AS_MISSING = False
NON_MONOTONIC = []           # 允许 WOE 不单调的数值变量
# 人工指定切点的变量：{特征: [切点, ...]}。只在入模变量定下来之后用，筛选阶段一律自动分箱。
# 两个都是可读性调整：自动切点（30.8 岁、59,574.8）换成整数，WOE 走势不变，IV 几乎不变。
MANUAL_CUTS = {
    "dateofbirth_337d": [10958, 14610, 18262, 21915],  # 30 / 40 / 50 / 60 岁（× 365.25 天）
    "disbursedcredamount_1113a": [60_000, 80_000],
}

# 变量筛选：只看 train，OOT 不参与。稳定性在训练周内部比较前后两段（PSI_SPLIT_WEEK），
# PSI > PSI_ALERT 的变量删掉；0.1–0.25 的保留，但列入监控清单。
IV_MIN = 0.02                # IV < 0.02 基本没有区分能力
MAX_MISSING_RISE = 0.10      # 后半段缺失率比前半段高出 10 个百分点以上：数据源在萎缩，上线后会越来越拿不到
CORR_MAX = 0.7               # WOE 相关系数超过 0.7 的两个变量只留 IV 高的
MAX_FEATURES = 20            # 前向选择最多选 20 个变量（实际在 13 个时就因提升太小停了）
MIN_AUC_GAIN = 0.001         # 前向选择时，新变量让 train AUC 提升不到 0.001 就停
# 业务上不该进准入模型的变量（不管 IV 多高）
EXCLUDED_FEATURES = {
    # 利率是公司按旧的风险判断定的价。放进模型等于把旧模型的结论当输入，
    # 上线后定价又要跟着新分数走，形成循环。
    "eir_270l": "interest rate is an output of pricing, not an applicant attribute",
    "interestrate_311l": "interest rate is an output of pricing, not an applicant attribute",
}
# notebook 02 筛出来的入模变量（按前向选择加入的顺序）和图上用的英文短名。
# notebook 03 和 3b 冷启动直接用 SCORECARD_FEATURES。中文含义见 notebook 02 第 6 节。
SCORECARD_LABELS = {
    "lastrejectdate_50d": "Days since last rejected application",
    "dateofbirth_337d": "Age (days since birth)",
    "avgdpdtolclosure24_3658938p": "Avg days past due, last 24m",
    "pmtnum_254l": "Loan term (number of payments)",
    "firstclxcampaign_1125d": "Days since first marketing campaign",
    "mobilephncnt_593l": "Persons sharing the mobile number",
    "days120_123l": "Credit bureau queries, last 120 days",
    "education_1103m": "Education (masked category)",
    "maxdbddpdtollast12m_3658940p": "Max days past due, last 12m",
    "numinstpaidearly3d_3546850l": "Instalments paid 3+ days early",
    "numinstlswithdpd10_728l": "Instalments 10+ days overdue",
    "disbursedcredamount_1113a": "Disbursed amount",
}
SCORECARD_FEATURES = list(SCORECARD_LABELS)
SCORECARD_POINTS_FILE = PROCESSED_DIR / "scorecard_points.csv"
SCORECARD_SCREENING_FILE = PROCESSED_DIR / "scorecard_screening.csv"

# --- 阶段 2b：LightGBM 挑战者（challenger.py）---
LGBM_MODEL_FILE = PROCESSED_DIR / "lgbm_model.txt"
# 参数偏稳健：宁可少一点 valid 上的 AUC，也不要学到只在训练期成立的细碎规律。
# 不设 is_unbalance / scale_pos_weight：它们会把 pd 整体推高，偏离真实坏账率，
# 而 3a 要直接用 pd 算预期损失。
LGBM_PARAMS = {
    "objective": "binary",
    "metric": "auc",            # early stopping 看排序能力，挑战者比的就是这个
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 1000,  # 每片叶子至少 1000 笔申请（按 3% 坏账率约 30 个坏），叶子的坏账率才可信
    "feature_fraction": 0.7,    # 每棵树随机用 70% 的特征，不让模型押在少数几个特征上（有些特征会断供）
    "bagging_fraction": 0.8,    # 每棵树随机用 80% 的样本
    "bagging_freq": 1,
    "lambda_l2": 10.0,
    # 类别特征的正则化比默认值强得多：类别分裂是 LightGBM 最容易过拟合的地方。
    # 在 valid 上，这组设置比默认值 AUC 略高，train 和 valid 的差距更小。
    "max_cat_threshold": 16,    # 一次分裂最多把 16 个取值分到一边
    "cat_l2": 50.0,
    "cat_smooth": 200.0,        # 给每个取值的统计量加平滑，样本少的取值不会被当成极端值
    "min_data_per_group": 2000, # 取值至少 2000 笔才单独参与分裂
    "seed": SEED,
    "deterministic": True,      # 重跑结果一致，3b 冷启动和 notebook 才能对得上
    "force_col_wise": True,
    "verbose": -1,
}
# 上一份合同所在地区，222 个取值的掩码代码。按类别直接分裂时它的 gain 排第一，
# 但 valid 上去掉它 AUC 反而更高：模型是在记训练期各地区的坏账率，不是学到可推广的规律。
LGBM_EXCLUDE = ["previouscontdistrict_112m"]
LGBM_MAX_ROUNDS = 5000          # 上限而已，实际轮数由 early stopping 决定
LGBM_EARLY_STOPPING_ROUNDS = 100
SHAP_SAMPLE_SIZE = 20_000       # 从 valid 里抽样算 SHAP，全量太慢且图上看不出区别
# 稳健版：只看训练周，第 0–31 周对第 32–63 周（PSI_SPLIT_WEEK）的 PSI 超过 PSI_ALERT 的特征视为不稳定

# --- 阶段 3a：策略层（strategy.py）---
# 以下经济账参数都是假设，数据里没有。notebook 05 对 LGD 和收入兑现比例做了敏感性分析。
LGD = 0.6                    # 违约损失率。无抵押消费贷的常见量级是 0.5–0.8
LGD_GRID = [0.4, 0.6, 0.8]
FUNDING_RATE = 0.10          # 年化资金成本（新兴市场的批发融资利率量级）
AVG_BALANCE_SHARE = 0.55     # 等额本息贷款整个期限内的平均余额约为本金的一半多一点
# 收入按合同口径算（月供 × 期数 − 本金），是上限：提前还款、代收的保险费、
# 标签观察期之后才违约的贷款都会让实际收入更低。1.0 是基准，0.5 和 0.25 是压力情景。
REVENUE_SHARE_GRID = [1.0, 0.5, 0.25]
# 策略目标：批准人群坏账率不超过 2.5%，即回到 2019 年上半年的低位（上半年平均 2.8%，notebook 05 第 1 节）。
# 之后坏账率一路上升，2020 年一季度平均 4.4%（单周最高约 5%），目标是把组合拉回到风险上升之前。
MAX_BAD_RATE = 0.025
SCORE_BAND_EDGES = list(range(520, 681, 10))   # 分数段表用的 10 分一档，首尾两档放开
# 上线后修正 pd 的演示：站在第 84 周，用标签已成熟的最近 8 周只调截距。
# 滞后 13 周时是第 64–71 周（冲击后），26 周时是第 51–58 周（全在冲击前）。
RECALIBRATION_WEEK = 84
RECALIBRATION_WINDOW = 8
# 标签滞后的情景：基准是 LABEL_LAG_WEEKS（26 周），13 周乐观，39、52 周压力。
LAG_SCENARIOS = {13: "optimistic", LABEL_LAG_WEEKS: "base", 39: "stress", 52: "stress"}
# 冲击之后至少攒够这么多个标签已成熟的坏样本，才算"能校准"：
# 截距平移量的标准误约为 1 / √坏样本数，300 个约 0.06，即 pd 水平的误差在 ±12% 左右（2 倍标准误）。
MIN_RECALIBRATION_BADS = 300
WEEK_ZERO_DATE = "2019-01-01"  # 第 0 周的第一天（阶段 1 核实：WEEK_NUM = (date_decision − 2019-01-01) // 7）
CHALLENGER_TRAFFIC = 0.15    # 冠军挑战者测试中分给挑战者的随机流量
STRATEGY_SUMMARY_FILE = PROCESSED_DIR / "strategy_key_numbers.csv"

# --- 阶段 3b：稳定性监控和冷启动（monitoring.py）---
# 监控：第 0–63 周的结果类指标（Gini、实际坏账率）只用 valid 行，train 行的 pd 是样本内预测，会偏乐观。
MIN_WEEKLY_BADS = 100        # 一周坏样本少于这个数，单周 Gini 的置信区间太宽，只展示、不下结论
CI_Z = 1.96                  # 周度 Gini 的 95% 置信区间
MISSING_SHIFT_ALERT = 0.10   # 某个特征的周缺失率比 train 高或低 10 个百分点以上：数据源断了或新接入
AE_RATIO_BAND = (0.8, 1.25)  # 实际坏账率 / 平均预测 pd 超出这个区间，说明 pd 的水平偏了
AE_MIN_Z = 2.0               # 并且偏差至少是二项分布标准误的 2 倍，排除小样本周的噪声
APPROVAL_SHIFT_ALERT = 0.02  # 同一分数线下的周通过率偏离计划 2 个百分点以上（和 3a 转正条件里的 ±2pp 一致），同样要求 |z| ≥ 2
ALERT_CONSECUTIVE_WEEKS = 2  # 连续 2 周触发才算告警，单周的偶然波动不惊动人
LGBM_MONITOR_TOP_N = 25      # LightGBM 按 gain 取前 25 个特征做特征层监控（覆盖 2b 点名的断供特征）
# 竞赛稳定性评分：mean(gini) + 88 × min(0, 斜率) − 0.5 × std(残差)
STABILITY_SLOPE_WEIGHT = 88.0
STABILITY_STD_WEIGHT = 0.5

# 冷启动：新公司从第 0 周开业。第 w 周放出的贷款要到第 w + LABEL_LAG_WEEKS 周才知道好坏。
LEARNING_CURVE_WEEKS = [4, 8, 12, 24, 48]
REFIT_EVERY_WEEKS = 13             # 上线后每个季度用新成熟的标签重训一次、重定一次 cutoff
N_CUTOFF_BANDS = 20                # 定 cutoff 时按申请人群的分数切 20 档（每档 5%），10 档太粗，cutoff 只能整 10% 地动
WILSON_Z = 1.645                   # 单侧 95% 上界：只关心"坏账率最坏可能有多高"
# 风险偏好直接用 3a 的策略目标 MAX_BAD_RATE（批准人群坏账率不超过 2.5%）；标签滞后的情景用 LAG_SCENARIOS。
# 敏感性：cutoff 按 MAX_BAD_RATE − 0.5 个百分点定（留余量），看能不能挡住标签滞后期间的风险上升
COLD_START_BAD_RATE_BUFFER = 0.005
MONITORING_WEEKLY_FILE = PROCESSED_DIR / "monitoring_weekly.csv"
MONITORING_ALERTS_FILE = PROCESSED_DIR / "monitoring_alerts.csv"
COLD_START_RESULTS_FILE = PROCESSED_DIR / "cold_start_ramp_up.csv"

# --- 阶段 3c：征信明细的 vintage 和滚动率（vintage.py）---
# 外部征信 A：depth 1 每份合同一行（开户日、金额、放款机构），depth 2 每份合同每月一行（逾期天数）。
# depth 2 的 11 个文件按 WEEK_NUM 拆分：0–7 号覆盖第 0–71 周，8–10 号全是 OOT 周。
# 只读 0–7 号，SQL 里再按 split = 'train' 过滤，OOT 的申请一行都不碰。
BUREAU_MONTHLY_FILES = [f"train_credit_bureau_a_2_{i}.parquet" for i in range(8)]
BUREAU_CONTRACTS_FILE = PROCESSED_DIR / "bureau_contracts.parquet"
BUREAU_TRANSITIONS_FILE = PROCESSED_DIR / "bureau_transitions.csv"
# 逾期分档：M0 = 未逾期，M1 = 1–30 天，M2 = 31–60，M3 = 61–90，M4+ = 90 天以上。
DPD_BUCKET_WIDTH = 30
DPD_BUCKETS = ["M0", "M1", "M2", "M3", "M4+"]
# 1–5 天的逾期多半是到账延迟之类的技术原因，主办方也说过 target 对天数有容忍。单独看它们的走向。
TECHNICAL_DPD = 5
# 第一条还款记录比开户月晚 0 或 1 个月（第一期在当月或次月），才算从 MOB 1 开始的完整历史。
# 晚得更多的，基本是窗口开始前就开户的老合同，前面的历史被截掉了。
START_GAP_MONTHS = (0, 1)
# 每份合同的逾期天数最多保留 24 个月：活跃合同是申请前约 22 个月，已结清的是结清前 24 个月。
# 只用申请前 20 个月内开户的合同：这些合同不管后来结没结清，从开户起的整段历史都看得到。
# 不加这条限制，老合同里只剩"24 个月内就结清"的短合同，违约后长期不结清的坏合同进不来，坏账率会被低估。
COHORT_MONTHS = 20
MAX_MOB = 21                 # 申请前 20 个月开户的合同，到决策月最多观察到 MOB 21
VINTAGE_MIN_AT_RISK = 1000   # 某个账龄月还在观察的合同少于这个数，曲线就不画了，尾部噪声太大
PROGRESSION_HORIZON = 12     # 首次进入某一档后，看 12 个月内会不会滚到 M4+
