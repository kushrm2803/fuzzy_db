"""Query executor orchestrates fuzzy query flow."""

from __future__ import annotations

import os
from typing import Any

import yaml
from core.indexing.similarity_index import SimilarityIndex
from core.query.join import Join
from core.query.projection import Projection
from core.query.selection import Selection
from core.similarity.similarity import SimilarityEngine


class QueryExecutor:
    """Execute full fuzzy queries using core operators."""

    def __init__(
        self,
        schema_path: str,
        similarity_path: str,
        queries_path: str,
        enable_indexing: bool = False,
        index_threshold: float = 0.5,
    ) -> None:
        self.schema_path = schema_path
        self.similarity_path = similarity_path
        self.queries_path = queries_path
        self.enable_indexing = enable_indexing
        self.index_threshold = index_threshold

        self.schema = self._load_yaml(schema_path)
        self.queries = self._load_yaml(queries_path).get("queries", [])
        self.similarity_engine = SimilarityEngine(similarity_path)
        self.similarity_index = (
            SimilarityIndex(self.similarity_engine, threshold=index_threshold)
            if enable_indexing
            else None
        )
        self.selection = Selection(self.similarity_engine, self.similarity_index)
        self.join = Join(self.similarity_engine)
        self.projection = Projection()
        self.domain_map = self._build_domain_map()

    def execute_query(self, query_name: str, relation_data: dict[str, list[dict]]) -> list[dict]:
        query = self._find_query(query_name)
        if query is None:
            raise KeyError(f"Query '{query_name}' not found in queries configuration.")

        result_rows: list[dict] = []

        if self.enable_indexing and self.similarity_index is not None:
            self.similarity_index.build(relation_data, self.domain_map)

        if "selection" in query:
            selection_spec = query["selection"]
            relation_name = selection_spec.get("relation") or query.get("relation")
            if relation_name is None:
                raise ValueError("Selection queries must specify a relation name.")

            rows = relation_data.get(relation_name, [])
            selected = self.selection.select(
                rows,
                selection_spec.get("criteria", {}),
                alpha=selection_spec.get("alpha", 0.0),
                domain_map=self.domain_map.get(relation_name, {}),
                relation_name=relation_name,
            )
            result_rows = []
            for item in selected:
                row = item["tuple"].copy()
                row["degree"] = item["degree"]
                result_rows.append(row)

        if "join" in query:
            join_spec = query["join"]
            left_relation = join_spec["left_relation"]
            right_relation = join_spec["right_relation"]

            left_rows = relation_data.get(left_relation, [])
            right_rows = relation_data.get(right_relation, [])

            if result_rows and query.get("selection", {}).get("relation") == left_relation:
                left_rows = result_rows

            join_alpha = join_spec.get("alpha", 0.0)
            join_results = self.join.join(
                left_rows,
                right_rows,
                join_spec,
                alpha=join_alpha,
                left_domain_map=self.domain_map.get(left_relation, {}),
                right_domain_map=self.domain_map.get(right_relation, {}),
            )
            result_rows = [item["tuple"] for item in join_results]

        if not result_rows and "relation" in query and "selection" not in query and "join" not in query:
            relation_name = query["relation"]
            result_rows = relation_data.get(relation_name, [])

        if "projection" in query:
            result_rows = self.projection.project(
                result_rows, query["projection"].get("attributes", [])
            )

        return result_rows

    def _build_domain_map(self) -> dict[str, dict[str, str]]:
        result: dict[str, dict[str, str]] = {}
        for relation_name, relation_def in self.schema.get("relations", {}).items():
            attributes = relation_def.get("attributes", {})
            result[relation_name] = {
                attr_name: attr_meta.get("domain")
                for attr_name, attr_meta in attributes.items()
                if attr_meta.get("domain") is not None
            }
        return result

    def _find_query(self, query_name: str) -> dict | None:
        for query in self.queries:
            if query.get("name") == query_name:
                return query
        return None

    @staticmethod
    def _load_yaml(path: str) -> dict:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Config file not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
