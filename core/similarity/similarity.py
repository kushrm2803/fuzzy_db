"""Similarity engine for fuzzy relational operations."""

from __future__ import annotations

import os
from typing import Any

import yaml


class SimilarityEngine:
    """Compute similarity degrees using configurable domain matrices."""

    def __init__(self, similarity_path: str) -> None:
        self.similarity_path = similarity_path
        self.config: dict = self._load_yaml(similarity_path)
        self.matrices: dict = self.config.get("similarity", {})

    def similarity_label(self, domain: str, label_a: Any, label_b: Any) -> float:
        if label_a == label_b:
            return 1.0

        domain_matrix = self.matrices.get(domain, {}).get("matrix", {})
        if not domain_matrix:
            raise KeyError(f"Similarity matrix not found for domain '{domain}'")

        label_a = str(label_a)
        label_b = str(label_b)
        sim_row = domain_matrix.get(label_a, {})
        return float(sim_row.get(label_b, 0.0))

    def similarity_fuzzy_values(
        self, domain: str, fuzzy_a: Any, fuzzy_b: Any
    ) -> float:
        if not isinstance(fuzzy_a, dict) or not isinstance(fuzzy_b, dict):
            return 1.0 if fuzzy_a == fuzzy_b else 0.0

        best_similarity = 0.0
        for label_a, degree_a in fuzzy_a.items():
            for label_b, degree_b in fuzzy_b.items():
                sim = self.similarity_label(domain, label_a, label_b)
                score = degree_a * degree_b * sim
                if score > best_similarity:
                    best_similarity = score
        return round(best_similarity, 4)

    def similarity_to_target(
        self, domain: str, fuzzy_value: Any, target_label: Any
    ) -> float:
        if not isinstance(fuzzy_value, dict):
            return 1.0 if str(fuzzy_value) == str(target_label) else 0.0

        target_label = str(target_label)
        best_similarity = 0.0
        for label, degree in fuzzy_value.items():
            sim = self.similarity_label(domain, label, target_label)
            score = degree * sim
            if score > best_similarity:
                best_similarity = score
        return round(best_similarity, 4)

    def similarity_tuple(
        self,
        domain_map: dict[str, str],
        tuple_a: dict,
        tuple_b: dict,
        attributes: list[str] | None = None,
    ) -> float:
        if attributes is None:
            attributes = list(domain_map.keys())

        similarities: list[float] = []
        for attr in attributes:
            domain = domain_map.get(attr)
            if domain is None:
                similarities.append(1.0 if tuple_a.get(attr) == tuple_b.get(attr) else 0.0)
                continue
            sim = self.similarity_fuzzy_values(
                domain, tuple_a.get(attr), tuple_b.get(attr)
            )
            similarities.append(sim)

        if not similarities:
            return 0.0
        return round(sum(similarities) / len(similarities), 4)

    @staticmethod
    def _load_yaml(path: str) -> dict:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Config file not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
