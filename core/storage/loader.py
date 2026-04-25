"""Load data into SQLite storage."""

import sqlite3
import pandas as pd


class DataLoader:
    """Load crisp datasets into the storage layer."""

    def load(self, source_path: str, table_name: str, db_path: str) -> None:
        df = pd.read_csv(source_path)
        with sqlite3.connect(db_path) as conn:
            df.to_sql(table_name, conn, if_exists="replace", index=False)
