"""Run the SQL data preparation step from the project root."""
import os
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)

sql_path = ROOT / "notebooks" / "01_sql_prep.sql"
connection = duckdb.connect()
connection.execute(sql_path.read_text(encoding="utf-8"))

row = connection.execute(
    "SELECT COUNT(*) AS customers, AVG(churn_90d) AS churn_rate FROM customer_features"
).fetchone()
print(f"Customers: {row[0]:,}")
print(f"90-day churn rate: {row[1]:.2%}")
print(f"Outputs written to {ROOT / 'data' / 'processed'}")
