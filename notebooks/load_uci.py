"""Load UCI Online Retail II (ID 502) and write a canonical parquet.

Source: CC BY 4.0 redistribution of the same 1,067,371-row table, used because
the UCI direct file server is throttled. Canonical source:
https://archive.ics.uci.edu/dataset/502/online+retail+ii
"""
import os
from pathlib import Path

import pandas as pd
import pyreadr

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)

RDA = ROOT / "data" / "raw" / "onlineretail2.rda"
OUT = ROOT / "data" / "raw" / "online_retail_ii.parquet"

EXPECTED_ROWS = 1_067_371
EXPECTED_COLUMNS = [
    "Invoice",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "Price",
    "CustomerID",
    "Country",
]

raw = list(pyreadr.read_r(RDA).values())[0].copy()
assert raw.shape[0] == EXPECTED_ROWS, f"row count drift: {raw.shape[0]}"
assert list(raw.columns) == EXPECTED_COLUMNS, "schema drift"

raw["Invoice"] = raw["Invoice"].astype(str).str.strip()
raw["InvoiceDate"] = pd.to_datetime(raw["InvoiceDate"])
raw["CustomerID"] = raw["CustomerID"].astype("Float64")

raw = raw.rename(
    columns={
        "Invoice": "invoice_no",
        "StockCode": "stock_code",
        "Description": "description",
        "Quantity": "quantity",
        "InvoiceDate": "invoice_ts",
        "Price": "unit_price",
        "CustomerID": "customer_id",
        "Country": "country",
    }
)
raw.to_parquet(OUT, index=False)

invoice = raw["invoice_no"]
customer = raw["customer_id"]
health = {
    "total_rows": len(raw),
    "unique_invoice_no": invoice.nunique(),
    "unique_customer_id": int(customer.nunique(dropna=True)),
    "date_min": raw["invoice_ts"].min(),
    "date_max": raw["invoice_ts"].max(),
    "customer_id_missing_rows": int(customer.isna().sum()),
    "customer_id_missing_rate": customer.isna().mean(),
    "uk_rows": int((raw["country"] == "United Kingdom").sum()),
    "uk_share": (raw["country"] == "United Kingdom").mean(),
    "cancelled_rows": int(invoice.str.startswith("C").sum()),
    "quantity_le_zero": int((raw["quantity"] <= 0).sum()),
    "unit_price_le_zero": int((raw["unit_price"] <= 0).sum()),
    "exact_duplicate_rows": int(raw.duplicated().sum()),
    "stock_code_missing": int(raw["stock_code"].isna().sum()),
    "description_missing": int(raw["description"].isna().sum()),
}

print("UCI Online Retail II health check")
for key, value in health.items():
    if isinstance(value, float) and 0 <= value <= 1:
        print(f"  {key}: {value:.4%}")
    else:
        print(f"  {key}: {value}")
print(f"Parquet written to {OUT}")
