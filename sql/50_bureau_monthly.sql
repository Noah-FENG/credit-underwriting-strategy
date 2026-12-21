-- 征信 A 的逐月还款记录：一个 depth 2 文件 -> 每份合同每月一行（只留 train 申请、逾期天数非空的月份）。
-- 建成临时视图，供 51、52 两个查询使用。一次只处理一个文件：全表 1.9 亿行，一次性做会爆内存。
-- 占位符由 src/data.py:read_sql 替换：{raw_dir}、{processed_dir} 默认是两个数据目录，
-- {monthly_file}、{bucket_width}、{max_bucket} 由 src/vintage.py:create_monthly_view 给。
--
-- 字段说明里活跃 / 已结清两组的"月份"列标反了，这里按实际共现关系配对（核实过程见 notebook 08）：
--   活跃合同：pmts_year_1139T + pmts_month_158T + pmts_dpd_1073P
--   已结清：  pmts_year_507T  + pmts_month_706T + pmts_dpd_303P
-- 年、月是整数列，主办方做日期平移时漏掉了它们，所以 ym 是真实的日历月。
-- 每份合同的记录是 12/24/36 个月的日历网格，申请日之后、开户之前的格子逾期天数为空，这里直接丢掉。
-- 决策月之后还常有一个月的记录，但它像是月中快照（M1 占比从 6% 掉到 4%），也不是审批时能看到的信息，一并去掉。
create or replace temp view bureau_monthly as
with train_cases as (
    select m.case_id,
           year(cast(b.date_decision as date)) * 12 + month(cast(b.date_decision as date)) - 1 as decision_ym
    from read_parquet('{processed_dir}/model_table.parquet') m
    join read_parquet('{raw_dir}/train_base.parquet') b using (case_id)
    where m.split = 'train'
),
monthly as (
    select case_id, num_group1 as contract, 'active' as status,
           cast(pmts_year_1139T as integer) * 12 + cast(pmts_month_158T as integer) - 1 as ym,
           pmts_dpd_1073P as dpd
    from read_parquet('{raw_dir}/{monthly_file}')
    where pmts_dpd_1073P is not null
    union all
    select case_id, num_group1, 'closed',
           cast(pmts_year_507T as integer) * 12 + cast(pmts_month_706T as integer) - 1,
           pmts_dpd_303P
    from read_parquet('{raw_dir}/{monthly_file}')
    where pmts_dpd_303P is not null
)
select
    m.case_id, m.contract, m.status, m.ym, m.dpd,
    -- 0 = M0，1 = M1（1–30 天），…，4 = M4+（90 天以上）；和 src/vintage.py:dpd_bucket 同一个公式
    cast(least(ceil(greatest(m.dpd, 0) / {bucket_width}), {max_bucket}) as integer) as bucket
from monthly m
join train_cases t using (case_id)
where m.ym <= t.decision_ym
