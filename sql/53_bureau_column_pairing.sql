-- 核实 depth 2 里年、月、逾期天数三组列怎么配对：按"哪些列非空"的组合数行数。
-- 字段说明说 pmts_month_158T 是已结清合同的月份，但它和活跃合同的年份 pmts_year_1139T 总是同时出现。
-- {files} 由 src/vintage.py 替换成 0–7 号文件的路径列表（不读 OOT 周的文件）。
select
    pmts_year_1139T is not null as year_1139,
    pmts_month_158T is not null as month_158,
    pmts_dpd_1073P  is not null as dpd_1073,
    pmts_year_507T  is not null as year_507,
    pmts_month_706T is not null as month_706,
    pmts_dpd_303P   is not null as dpd_303,
    count(*)                    as n_rows
from read_parquet({files})
group by all
order by n_rows desc
