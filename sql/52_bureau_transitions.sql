-- 滚动率底表：样本合同相邻两个月的逾期分档转移次数。
-- 先执行 50_bureau_monthly.sql 建好 bureau_monthly 视图。{contracts_file}、{technical_dpd} 由 src/vintage.py 替换。
-- 只数真正相邻的两个月（ym 和 ym + 1 都有记录），中间断报的月份不算转移。
with sample as (
    select case_id, contract, status
    from read_parquet('{contracts_file}')
    where in_sample
),
pairs as (
    select
        m.bucket,
        m.dpd,
        m.ym,
        lead(m.bucket) over w as next_bucket,
        lead(m.ym)     over w as next_ym
    from bureau_monthly m
    join sample s using (case_id, contract, status)
    window w as (partition by m.case_id, m.contract, m.status order by m.ym)
)
select
    bucket      as from_bucket,
    next_bucket as to_bucket,
    -- M1 里 1–{technical_dpd} 天的"技术性逾期"单独标出来
    bucket = 1 and dpd <= {technical_dpd} as technical,
    count(*)    as n
from pairs
where next_ym = ym + 1
group by all
order by all
