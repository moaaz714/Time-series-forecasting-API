"""
Production-ready utilities for ClickHouse.

Provides a class Clickhouse4prophet that wraps:
	- insert_csv_http: Stream a CSV file into a ClickHouse table via HTTP (auto-creates table from header if missing).
	- send_dataframe_to_clickhouse: Create a new table from a pandas DataFrame schema and insert the data.
	- get_dataframe: Fetch a table from ClickHouse into a pandas DataFrame.

No test/demo code is executed on import.
"""

from __future__ import annotations

from typing import Optional, List, Dict
import os
import re

import requests
import pandas as pd
import clickhouse_connect


class Clickhouse4prophet:
	"""Production-grade wrapper around clickhouse-connect for CSV and DataFrame I/O."""

	def __init__(
		self,
		*,
		host: str = 'localhost',
		port: int = 8123,
		username: str = 'default',
		password: str = '',
		database: str = 'default',
		client=None,
	):
		self.client = client or clickhouse_connect.get_client(
			host=host, port=port, username=username, password=password, database=database
		)

	# ---------- Client helpers ----------

	@staticmethod
	def get_clickhouse_client(
		*,
		host: str = 'localhost',
		port: int = 8123,
		username: str = 'default',
		password: str = '',
		database: str = 'default',
	):
		"""Return a configured clickhouse-connect client."""
		return clickhouse_connect.get_client(
			host=host, port=port, username=username, password=password, database=database
		)

	def ensure_database(self, database: Optional[str] = None) -> None:
		"""Create the database if it does not exist."""
		db = database or getattr(self.client, 'database', '') or getattr(self.client, 'default_database', 'default')
		self.client.command(f"CREATE DATABASE IF NOT EXISTS `{db}`")

	# ---------- CSV ingestion ----------

	@staticmethod
	def _sanitize_table_name(csv_path: str) -> str:
		"""Derive a safe ClickHouse table name from a CSV filename."""
		base = os.path.splitext(os.path.basename(csv_path))[0]
		name = re.sub(r"[^a-zA-Z0-9_]", "_", base)
		if re.match(r"^[0-9]", name or ""):
			name = f"t_{name}"
		return (name or "table").lower()

	def ensure_table_from_csv_header(
		self,
		database: str,
		table: str,
		csv_path: str,
		order_by: Optional[str] = None,
	) -> None:
		"""Create a MergeTree table with columns inferred from the first CSV header row (as String)."""
		import csv as _csv

		self.ensure_database(database)
		with open(csv_path, 'r', encoding='utf-8-sig', newline='') as f:
			headers = next(_csv.reader(f))
		seen: Dict[str, int] = {}
		cols: List[str] = []
		for h in headers:
			name = (h or 'col').strip() or 'col'
			k = name.lower()
			i = seen.get(k, 0)
			seen[k] = i + 1
			if i:
				name = f"{name}_{i}"
			cols.append(f"`{name}` String")
		order_clause = f"ORDER BY `{order_by}`" if order_by else "ORDER BY tuple()"
		ddl = (
			f"CREATE TABLE IF NOT EXISTS `{database}`.`{table}` (" + ", ".join(cols) + ") "
			f"ENGINE = MergeTree {order_clause}"
		)
		self.client.command(ddl)

	def insert_csv_http(
		self,
		csv_path: str,
		*,
		table: Optional[str] = None,
		has_header: bool = True,
		delimiter: str = ',',
		extra_settings: Optional[Dict[str, str]] = None,
	) -> None:
		"""Stream a CSV file into a ClickHouse table using the HTTP interface.

		Auto-creates the table from the CSV header if it doesn't exist.
		"""
		# Extract connection parameters from client (best-effort across versions)
		host = getattr(self.client, 'host', None) or getattr(self.client, 'server_host', 'localhost')
		port = int(getattr(self.client, 'port', 8123))
		username = getattr(self.client, 'username', '') or getattr(self.client, 'user', '')
		password = getattr(self.client, 'password', '') or ''
		database = getattr(self.client, 'database', '') or getattr(self.client, 'default_database', 'default')
		secure = bool(getattr(self.client, 'secure', False))

		# Determine target table name if not provided
		table = table or self._sanitize_table_name(csv_path)

		# Ensure database & table exist (create from CSV header when absent)
		self.ensure_database(database)
		existing = {r[0] for r in self.client.query(f"SHOW TABLES FROM `{database}`").result_rows}
		if table not in existing:
			self.ensure_table_from_csv_header(database, table, csv_path, order_by=None)

		fmt = 'CSVWithNames' if has_header else 'CSV'
		query = f"INSERT INTO `{database}`.`{table}` FORMAT {fmt}"
		scheme = 'https' if secure else 'http'
		base = f"{scheme}://{host}:{port}/"
		params: Dict[str, str] = {
			'query': query,
			'format_csv_delimiter': delimiter,
			'date_time_input_format': 'best_effort',
			'database': database,
		}
		if extra_settings:
			params.update(extra_settings)

		with open(csv_path, 'rb') as f:
			resp = requests.post(
				base,
				params=params,
				data=f,
				auth=(username, password) if username else None,
				headers={'Content-Type': 'text/csv'},
				timeout=300,
			)
		resp.raise_for_status()

	# ---------- DataFrame ingestion ----------

	@staticmethod
	def _map_series_to_ch_type(s: pd.Series) -> str:
		"""Map a pandas Series dtype to a ClickHouse type string, using Nullable when needed."""
		import pandas as _pd

		has_nulls = s.isna().any()
		if _pd.api.types.is_bool_dtype(s):
			base = 'UInt8'  # store booleans as 0/1
		elif _pd.api.types.is_integer_dtype(s):
			base = 'Int64'
		elif _pd.api.types.is_float_dtype(s):
			base = 'Float64'
		elif _pd.api.types.is_datetime64_any_dtype(s):
			base = 'DateTime64(3)'
		else:
			base = 'String'

		return f'Nullable({base})' if has_nulls else base

	@staticmethod
	def _build_create_table_sql(
		table: str,
		df: pd.DataFrame,
		database: str,
		order_by: Optional[List[str]] = None,
	) -> str:
		cols: List[str] = []
		for col in df.columns:
			ch_type = Clickhouse4prophet._map_series_to_ch_type(df[col])
			cols.append(f"`{col}` {ch_type}")
		order_clause = (
			f"ORDER BY ({', '.join(f'`{c}`' for c in order_by)})" if order_by else "ORDER BY tuple()"
		)
		return (
			f"CREATE TABLE `{database}`.`{table}` (\n  {', '.join(cols)}\n) "
			f"ENGINE = MergeTree\n{order_clause}"
		)

	def send_dataframe_to_clickhouse(
		self,
		df: pd.DataFrame,
		table: str,
		*,
		database: Optional[str] = None,
		if_exists: str = 'fail',  # 'fail' | 'replace'
		order_by: Optional[List[str]] = None,
		insert_settings: Optional[Dict[str, str]] = None,
	) -> None:
		"""Create a new table from DataFrame schema and insert all rows."""
		db = database or getattr(self.client, 'database', '') or getattr(self.client, 'default_database', 'default')
		self.ensure_database(db)

		if if_exists == 'replace':
			self.client.command(f"DROP TABLE IF EXISTS `{db}`.`{table}`")
		elif if_exists == 'fail':
			existing = {r[0] for r in self.client.query(f"SHOW TABLES FROM `{db}`").result_rows}
			if table in existing:
				raise RuntimeError(f"Table `{db}`.`{table}` already exists (if_exists='fail').")

		ddl = self._build_create_table_sql(table, df, db, order_by=order_by)
		self.client.command(ddl)

		settings = {'date_time_input_format': 'best_effort'}
		if insert_settings:
			settings.update(insert_settings)
		self.client.insert_df(f"{db}.{table}", df, settings=settings)

	# ---------- Data retrieval ----------

	def get_dataframe(
		self,
		table: str,
		*,
		limit: Optional[int] = None,
	) -> pd.DataFrame:
		"""Return a pandas DataFrame containing rows from the given ClickHouse table."""
		sql = f"SELECT * FROM `{table}`" + (f" LIMIT {int(limit)}" if limit else "")
		return self.client.query_df(sql)

# End of production utilities


# Example usage
#ch = Clickhouse4prophet(
#	host='localhost',
#	port=8123,
#	username='default',
#	password='',
#	database='default'
#)

# df = ch.get_dataframe('new_table')
# ch.send_dataframe_to_clickhouse(df, 'finaltest')

# ch.insert_csv_http('Moaaz2.csv')
