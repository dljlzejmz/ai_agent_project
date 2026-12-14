"""
setup_data.py
--------------
Creates the demo data the agent uses:
  - data/sample_sales.csv   (for the CSV analysis tools)
  - data/knowledge.db       (a tiny SQLite "product catalog" for the SQL tool)

Run once before using the agent:
    python data/setup_data.py
"""

import os
import sqlite3

import numpy as np
import pandas as pd

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def make_sales_csv(path, n=500, seed=42):
    rng = np.random.default_rng(seed)
    regions = ["North", "South", "East", "West"]
    products = ["Widget A", "Widget B", "Widget C"]

    df = pd.DataFrame({
        "order_id": range(1, n + 1),
        "region": rng.choice(regions, size=n),
        "product": rng.choice(products, size=n),
        "units_sold": rng.integers(1, 50, size=n),
        "unit_price": np.round(rng.uniform(5, 50, size=n), 2),
    })
    df["sales"] = np.round(df["units_sold"] * df["unit_price"], 2)
    df.to_csv(path, index=False)
    print(f"Wrote {len(df)} rows to {path}")


def make_knowledge_db(path):
    if os.path.exists(path):
        os.remove(path)
    conn = sqlite3.connect(path)
    conn.execute("""
        CREATE TABLE products (
            id INTEGER PRIMARY KEY,
            name TEXT,
            category TEXT,
            price REAL,
            in_stock INTEGER
        )
    """)
    rows = [
        (1, "Widget A", "Hardware", 12.99, 120),
        (2, "Widget B", "Hardware", 24.50, 45),
        (3, "Widget C", "Hardware", 9.75, 0),
        (4, "Support Plan - Basic", "Service", 19.99, 9999),
        (5, "Support Plan - Pro", "Service", 49.99, 9999),
    ]
    conn.executemany("INSERT INTO products VALUES (?, ?, ?, ?, ?)", rows)
    conn.commit()
    conn.close()
    print(f"Created {path} with {len(rows)} product rows")


if __name__ == "__main__":
    make_sales_csv(os.path.join(OUT_DIR, "sample_sales.csv"))
    make_knowledge_db(os.path.join(OUT_DIR, "knowledge.db"))
