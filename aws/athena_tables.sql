-- Glue / Athena declarations for the lake written by spares.store (bucket name to adapt).
-- Silver orders are partitioned by month: run MSCK REPAIR TABLE after each load.

CREATE EXTERNAL TABLE IF NOT EXISTS spares.silver_orders (
  order_id string, part string, customer string, `date` timestamp, qty int, aog boolean)
PARTITIONED BY (year string, month string)
STORED AS PARQUET
LOCATION 's3://spares-lake/silver/orders/';

CREATE EXTERNAL TABLE IF NOT EXISTS spares.gold_part_month (
  part string, segment string, family string, on_hand_end int, backorder_end int, arriving_next int,
  on_order int, d_last double, avg3 double, avg6 double, avg12 double, cv12 double, zero_share12 double,
  trend3_12 double, plan_ratio double, expected_next double, coverage double, lead_time int,
  aog_share12 double, months_since_stockout int, available_next int, stockout_next int, demand_next double)
PARTITIONED BY (year string, month string)
STORED AS PARQUET
LOCATION 's3://spares-lake/gold/part_month/';

CREATE EXTERNAL TABLE IF NOT EXISTS spares.gold_risk_next_month (
  part string, segment string, family string, risk double, rule_alert boolean, available_next int,
  avg3 double, expected_next double, lead_time int, drivers string)
STORED AS PARQUET
LOCATION 's3://spares-lake/gold/risk_next_month/';

-- Example: stockouts per family and month, the same query runs on the local lake with DuckDB
-- SELECT family, year, month, SUM(stockout_next) AS stockouts FROM spares.gold_part_month GROUP BY 1, 2, 3 ORDER BY 2, 3, 1;
