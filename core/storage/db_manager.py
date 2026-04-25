"""SQLite connection and query utilities."""

import sqlite3
import pandas as pd


class DBManager:
    """Manage SQLite database connection and retrieval."""

    def __init__(self, db_path: str):
        self.db_path = db_path

    def connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def fetch_table(self, table_name: str) -> list[dict]:
        with self.connect() as conn:
            df = pd.read_sql_query(f"SELECT * FROM '{table_name}'", conn)
        return df.to_dict(orient="records")

    def execute(self, sql: str) -> None:
        with self.connect() as conn:
            conn.execute(sql)
            conn.commit()
