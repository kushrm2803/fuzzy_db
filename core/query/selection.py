"""Fuzzy selection operator."""

from __future__ import annotations

from typing import Any

from core.indexing.similarity_index import SimilarityIndex
from core.similarity.similarity import SimilarityEngine


class Selection:
    """Apply fuzzy selection predicates to tuples."""

    def __init__(
        self,
        similarity_engine: SimilarityEngine,
        similarity_index: SimilarityIndex | None = None,
    ) -> None:
        self.similarity_engine = similarity_engine
        self.similarity_index = similarity_index

    def select(
        self,
        data: list[dict],
        criteria: dict[str, Any],
        alpha: float = 0.0,
        domain_map: dict[str, str] | None = None,
        relation_name: str | None = None,
    ) -> list[dict]:
        candidate_rows = data

        if self.similarity_index and relation_name and len(criteria) == 1:
            attr, predicate = next(iter(criteria.items()))
            target_label = predicate.get("value") if isinstance(predicate, dict) else predicate
            if target_label is not None:
                candidate_indices = self.similarity_index.query_candidates(
                    relation_name, attr, target_label
                )
                candidate_rows = [row for idx, row in enumerate(data) if idx in candidate_indices]

        results: list[dict] = []

        for row in candidate_rows:
            matches: list[float] = []
            for attr, predicate in criteria.items():
                target_label = predicate.get("value") if isinstance(predicate, dict) else predicate
                domain = predicate.get("domain") if isinstance(predicate, dict) else None

                if target_label is None:
                    raise ValueError("Each selection condition must include a target value.")

                if domain is None and domain_map is not None:
                    domain = domain_map.get(attr)

                if domain is None:
                    raise ValueError(
                        f"Domain must be provided for attribute '{attr}' when using fuzzy selection."
                    )

                attr_value = row.get(attr)
                score = self.similarity_engine.similarity_to_target(
                    domain, attr_value, target_label
                )
                matches.append(score)

            degree = min(matches) if matches else 0.0
            if degree >= alpha:
                results.append({"tuple": row, "degree": round(degree, 4)})

        results.sort(key=lambda item: item["degree"], reverse=True)
        return results
