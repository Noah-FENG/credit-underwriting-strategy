-- 基础表里每周的申请量和坏账率。
-- {raw_dir} 由 src/data.py:read_sql 替换成 data/raw 的路径。
select
    WEEK_NUM                         as week_num,
    min(cast(date_decision as date)) as week_start,
    count(*)                         as n_apps,
    -- DuckDB 的 sum() 返回 128 位整数，到 pandas 会变成小数，所以转回 bigint
    cast(sum(target) as bigint)      as n_bad,
    avg(target)                      as bad_rate
from read_parquet('{raw_dir}/train_base.parquet')
group by WEEK_NUM
order by week_num;
