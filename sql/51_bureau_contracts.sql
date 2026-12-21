-- 每份征信合同一行：逐月记录汇总（第一次进入各档的账龄月）+ depth 1 的合同属性 + 申请的决策月。
-- 先执行 50_bureau_monthly.sql 建好 bureau_monthly 视图。{raw_dir} 由 src/data.py:read_sql 替换。
--
-- 账龄（MOB）从第一条还款记录算起：第一条记录的月份是 MOB 1。是否真是开户后的第一期，
-- 由 Python 端用 start_ym（depth 1 的开户月）核对。
-- depth 1 两组字段同样按共现关系配对：活跃合同用 dateofcredstart_739D、totalamount_996A 等，
-- 已结清用 dateofcredstart_181D、totalamount_6A 等（字段说明把 739D 写成了"已结清合同的开户日"）。
with contracts as (
    select
        case_id, contract, status,
        min(ym)  as first_ym,
        max(ym)  as last_ym,
        count(*) as n_months,
        max(dpd) as max_dpd,
        min(ym) filter (where bucket >= 1) - min(ym) + 1 as first_mob_m1,
        min(ym) filter (where bucket >= 2) - min(ym) + 1 as first_mob_m2,
        min(ym) filter (where bucket >= 3) - min(ym) + 1 as first_mob_m3,
        min(ym) filter (where bucket >= 4) - min(ym) + 1 as first_mob_m4
    from bureau_monthly
    group by case_id, contract, status
),
attrs as (
    select case_id, num_group1 as contract, 'active' as status,
           cast(dateofcredstart_739D as date) as start_date,
           totalamount_996A as total_amount, credlmt_935A as credit_limit,
           monthlyinstlamount_332A as instalment,
           financialinstitution_591M as lender, purposeofcred_426M as purpose
    from read_parquet('{raw_dir}/train_credit_bureau_a_1_*.parquet')
    where dateofcredstart_739D is not null
    union all
    select case_id, num_group1, 'closed',
           cast(dateofcredstart_181D as date),
           totalamount_6A, credlmt_230A, monthlyinstlamount_674A,
           financialinstitution_382M, purposeofcred_874M
    from read_parquet('{raw_dir}/train_credit_bureau_a_1_*.parquet')
    where dateofcredstart_181D is not null
)
select
    c.*,
    -- 有授信额度的是信用卡一类的循环额度；有合同总额、没有额度的是分期贷款
    case when a.credit_limit is not null then 'revolving'
         when a.total_amount is not null then 'instalment'
         else 'other' end as product,
    -- 放款机构大多是掩码，但 Home Credit 自己的名字没有脱敏：这些是申请人以前在 Home Credit 借过的贷款
    coalesce(a.lender = 'Home Credit', false) as home_credit,
    -- 开户日、决策日是平移过的日期，还款记录的年、月是没平移的整数；实测两边的月份基本对齐
    year(a.start_date) * 12 + month(a.start_date) - 1 as start_ym,
    year(b.decision_date) * 12 + month(b.decision_date) - 1 as decision_ym,
    -- 同一个人多次申请时，同一份合同会出现在多笔申请里。用"第一条还款记录的月份 + 机构 + 用途 + 金额 + 月供"认出来。
    -- 用还款记录的月份、不用 start_ym：开户日是平移过的日期，还款记录的年月没有平移
    hash(c.first_ym, a.lender, a.purpose, round(a.total_amount, 2), round(a.instalment, 2)) as fingerprint
from contracts c
left join attrs a using (case_id, contract, status)
join (select case_id, cast(date_decision as date) as decision_date
      from read_parquet('{raw_dir}/train_base.parquet')) b using (case_id)
