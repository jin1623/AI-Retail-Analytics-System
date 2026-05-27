import pandas as pd
from sqlalchemy import create_engine

# Read CSV
df = pd.read_csv("data/cleaned/cleaned_superstore.csv")

print(df.head())

# PostgreSQL connection
engine = create_engine(
    "postgresql://hemant@localhost:5432/sales_dashboard"
)

# Upload to PostgreSQL
df.to_sql(
    "superstore_sales",
    engine,
    if_exists="replace",
    index=False
)

print("Data imported successfully!")