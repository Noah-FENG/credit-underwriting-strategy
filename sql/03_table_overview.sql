-- 本项目用到的三张原始表：行数、列数、case_id 去重数。
with tables as (
    select 'train_base' as table_name, '基础表：target 和日期' as content,
           count(*) as n_rows, count(distinct case_id) as n_case_id
    from read_parquet('{raw_dir}/train_base.parquet')
    union all
    select 'train_static_0_*', 'depth 0，内部数据',
           count(*), count(distinct case_id)
    from read_parquet('{raw_dir}/train_static_0_*.parquet', union_by_name = true)
    union all
    select 'train_static_cb_0', 'depth 0，外部征信',
           count(*), count(distinct case_id)
    from read_parquet('{raw_dir}/train_static_cb_0.parquet')
),
widths as (
    select 'train_base' as table_name, count(*) as n_cols
    from (describe select * from read_parquet('{raw_dir}/train_base.parquet'))
    union all
    select 'train_static_0_*', count(*)
    from (describe select * from read_parquet('{raw_dir}/train_static_0_*.parquet', union_by_name = true))
    union all
    select 'train_static_cb_0', count(*)
    from (describe select * from read_parquet('{raw_dir}/train_static_cb_0.parquet'))
)
select t.table_name, t.content, t.n_rows, w.n_cols, t.n_case_id
from tables t
join widths w using (table_name)
order by t.n_rows desc, t.table_name;
