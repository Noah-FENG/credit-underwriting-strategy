-- 一笔申请一行：基础表 + depth 0 内部数据（static_0）+ depth 0 外部征信（static_cb_0）。
-- static_0 按 WEEK_NUM 拆成了两个文件，所以用通配符一起读。
-- 用左连接：约 1.7% 的申请在 static_cb_0 里没有记录（没有征信），不能因此丢掉这些人。
select
    b.case_id,
    b.date_decision,
    b.WEEK_NUM,
    b.target,
    s.* exclude (case_id),
    c.* exclude (case_id)
from read_parquet('{raw_dir}/train_base.parquet') as b
left join read_parquet('{raw_dir}/train_static_0_*.parquet', union_by_name = true) as s
    using (case_id)
left join read_parquet('{raw_dir}/train_static_cb_0.parquet') as c
    using (case_id)
order by b.case_id;
