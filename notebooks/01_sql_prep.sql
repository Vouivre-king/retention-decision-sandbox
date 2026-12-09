-- SQL data preparation for Retention Decision Sandbox
-- Input: data/raw/synthetic_transactions.csv (synthetic) or UCI Online Retail II
-- Output: data/processed/*.parquet
-- All features use only information available before the observation window.

CREATE OR REPLACE TABLE raw_transactions AS
SELECT *
FROM read_csv_auto('data/raw/synthetic_transactions.csv', header = true);

CREATE OR REPLACE TABLE clean_transactions AS
SELECT
  CAST(InvoiceNo AS VARCHAR) AS invoice_no,
  CAST(CAST(CustomerID AS BIGINT) AS VARCHAR) AS customer_id,
  CAST(InvoiceDate AS TIMESTAMP) AS invoice_ts,
  StockCode AS stock_code,
  Description AS description,
  CAST(Quantity AS INTEGER) AS quantity,
  CAST(UnitPrice AS DOUBLE) AS unit_price,
  CAST(Quantity AS DOUBLE) * CAST(UnitPrice AS DOUBLE) AS revenue,
  Country AS country,
  CASE WHEN CAST(InvoiceNo AS VARCHAR) LIKE 'C%' THEN TRUE ELSE FALSE END AS is_cancel
FROM raw_transactions
WHERE CustomerID IS NOT NULL
  AND CAST(Quantity AS INTEGER) > 0
  AND CAST(UnitPrice AS DOUBLE) > 0
  AND CAST(InvoiceDate AS TIMESTAMP) >= TIMESTAMP '2010-12-01 00:00:00'
  AND CAST(InvoiceDate AS TIMESTAMP) < TIMESTAMP '2011-12-01 00:00:00';

CREATE OR REPLACE TABLE customer_base AS
SELECT
  customer_id,
  MIN(invoice_ts) AS first_ts,
  MAX(invoice_ts) AS last_ts,
  COUNT(DISTINCT invoice_no) AS order_count,
  SUM(revenue) AS total_revenue,
  AVG(revenue) AS avg_line_revenue,
  MAX(country) AS country
FROM clean_transactions
GROUP BY customer_id;

CREATE OR REPLACE TABLE customer_features AS
SELECT
  customer_id,
  first_ts,
  last_ts,
  order_count,
  total_revenue,
  avg_line_revenue,
  country,
  DATE_DIFF('day', first_ts, last_ts) AS tenure_days,
  DATE_TRUNC('month', first_ts) AS cohort_month,
  CASE
    WHEN DATE_DIFF('day', last_ts, TIMESTAMP '2011-12-01 00:00:00') > 90
    THEN 1 ELSE 0
  END AS churn_90d
FROM customer_base;

COPY (SELECT * FROM clean_transactions)
  TO 'data/processed/clean_transactions.parquet' (FORMAT PARQUET);

COPY (SELECT * FROM customer_features)
  TO 'data/processed/customer_features.parquet' (FORMAT PARQUET);

SELECT
  COUNT(*) AS clean_rows,
  COUNT(DISTINCT customer_id) AS customers,
  AVG(churn_90d) AS churn_rate_90d
FROM customer_features;
