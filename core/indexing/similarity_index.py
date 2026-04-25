"""Similarity index structures to speed up fuzzy retrieval."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from core.similarity.similarity import SimilarityEngine


class SimilarityIndex:
    """Build and query similarity-based indexes for fuzzy values."""

    def __init__(self, similarity_engine: SimilarityEngine, threshold: float = 0.5) -> None:
        self.similarity_engine = similarity_engine
        self.threshold = threshold
        self.indexes: dict[str, dict[str, dict[str, set[int]]]] = {}
        self.domain_map: dict[str, dict[str, str]] = {}

    def build(
        self,
        relation_data: dict[str, list[dict]],
        domain_map: dict[str, dict[str, str]],
    ) -> None:
        self.indexes = {}
        self.domain_map = domain_map

        for relation_name, rows in relation_data.items():
            self.indexes[relation_name] = {}
            domains = domain_map.get(relation_name, {})

            for attr, domain in domains.items():
                self.indexes[relation_name][attr] = defaultdict(set)
                for idx, row in enumerate(rows):
                    value = row.get(attr)
                    if isinstance(value, dict):
                        for label, degree in value.items():
                            if degree > 0.0:
                                self.indexes[relation_name][attr][str(label)].add(idx)
                    else:
                        self.indexes[relation_name][attr][str(value)].add(idx)

    def query_candidates(
        self,
        relation_name: str,
        attribute: str,
        target_label: Any,
    ) -> set[int]:
        if relation_name not in self.indexes:
            return set()

        attr_index = self.indexes[relation_name].get(attribute, {})
        domain = self.domain_map.get(relation_name, {}).get(attribute)
        if domain is None:
            return set()

        target_label = str(target_label)
        candidates: set[int] = set()
        for label, positions in attr_index.items():
            similarity = self.similarity_engine.similarity_label(domain, label, target_label)
            if similarity >= self.threshold:
                candidates.update(positions)

        return candidates
