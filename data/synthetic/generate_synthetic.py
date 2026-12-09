"""Generate synthetic retail transactions for pipeline smoke-testing.

Fixed seed. Pure synthetic data. No real customer or internal data.
Retained as pipeline regression test data after the UCI Online Retail II switch.

Each customer is generated as a sequence of purchase events:
a staggered first-purchase day, exponentially spaced repeats, and a
stopping rule (early for churners, late for retained customers).
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20261209
N_CUSTOMERS = 2000
START = pd.Timestamp("2010-12-01")
END = pd.Timestamp("2011-12-01")

PRODUCTS = [
    ("A100", "Ceramic mug", 4.50),
    ("A101", "Tote bag", 8.00),
    ("B200", "Notebook set", 6.20),
    ("B201", "Desk lamp", 24.00),
    ("C300", "Scented candle", 12.50),
    ("C301", "Glass vase", 18.00),
    ("D400", "Wall clock", 32.00),
    ("D401", "Storage box", 9.90),
    ("E500", "Gift wrap", 3.50),
    ("E501", "Greeting card", 2.20),
]


def customer_purchase_days(rng, n_days, churner):
    first_day = int(n_days * rng.beta(1.4, 2.2))
    base_gap = int(rng.choice([25, 45, 70], p=[0.35, 0.40, 0.25]))
    max_purchases = int(rng.integers(2, 6)) if churner else int(rng.integers(8, 30))
    days = []
    day = first_day
    while day < n_days and len(days) < max_purchases:
        days.append(day)
        day += max(7, int(rng.exponential(base_gap)))
    return days


def main() -> None:
    rng = np.random.default_rng(SEED)
    root = Path(__file__).resolve().parents[2]
    out = root / "data" / "synthetic" / "synthetic_transactions.csv"
    out.parent.mkdir(parents=True, exist_ok=True)

    n_days = (END - START).days
    rows = []
    for customer_id in range(10000, 10000 + N_CUSTOMERS):
        churner = rng.random() < 0.32
        purchase_days = customer_purchase_days(rng, n_days, churner)
        for day in purchase_days:
            invoice_date = START + pd.Timedelta(days=int(day)) + pd.Timedelta(
                seconds=int(rng.integers(0, 86400))
            )
            invoice_no = "INV" + f"{int(rng.integers(1, 900000)):06d}"
            n_lines = int(rng.choice([1, 2, 3], p=[0.6, 0.3, 0.1]))
            for _ in range(n_lines):
                idx = int(rng.integers(0, len(PRODUCTS)))
                stock, desc, price = PRODUCTS[idx]
                quantity = int(
                    rng.choice([1, 2, 3, 4, 6], p=[0.45, 0.25, 0.15, 0.10, 0.05])
                )
                unit_price = round(
                    price * float(rng.choice([1.0, 0.8, 1.2], p=[0.7, 0.15, 0.15])), 2
                )
                is_cancel = rng.random() < 0.02
                invoice_no_row = ("C" + invoice_no) if is_cancel else invoice_no
                qty_row = -quantity if is_cancel else quantity
                customer_value = "" if rng.random() < 0.04 else str(customer_id)
                country = str(
                    rng.choice(
                        ["United Kingdom", "France", "Germany", "Spain", "Netherlands"],
                        p=[0.82, 0.07, 0.05, 0.04, 0.02],
                    )
                )
                rows.append(
                    {
                        "InvoiceNo": invoice_no_row,
                        "StockCode": stock,
                        "Description": desc,
                        "Quantity": qty_row,
                        "InvoiceDate": invoice_date,
                        "UnitPrice": unit_price,
                        "CustomerID": customer_value,
                        "Country": country,
                    }
                )

    frame = pd.DataFrame(rows).sort_values("InvoiceDate")
    frame.to_csv(out, index=False, encoding="utf-8")
    print(f"Wrote {len(frame):,} synthetic rows to {out}")


if __name__ == "__main__":
    main()
