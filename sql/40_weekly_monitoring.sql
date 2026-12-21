-- 每个模型每周的申请量、坏样本数、坏账率和平均预测 pd：监控周报的底表。
-- 第 0–63 周只用 valid 行（模型没见过的同期样本），train 行的 pd 是样本内预测，会偏乐观；OOT 周用全部行。
-- {processed_dir} 由 src/data.py:read_sql 替换成 data/processed 的路径。
with scores as (
    select 'scorecard' as model, week_num, split, target, pd
    from read_parquet('{processed_dir}/scores_scorecard.parquet')
    union all
    select 'lgbm' as model, week_num, split, target, pd
    from read_parquet('{processed_dir}/scores_lgbm.parquet')
)
select
    model,
    week_num,
    count(*)                    as n,
    cast(sum(target) as bigint) as n_bad,
    avg(target)                 as bad_rate,
    avg(pd)                     as mean_pd
from scores
where split <> 'train'
group by model, week_num
order by model, week_num
