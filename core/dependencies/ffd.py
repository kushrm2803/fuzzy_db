"""Fuzzy functional dependency evaluation."""

from __future__ import annotations

from typing import Any

from core.similarity.similarity import SimilarityEngine


class FuzzyFunctionalDependencies:
    """Assess FFD satisfaction strength using fuzzy similarity."""

    def __init__(self, similarity_engine: SimilarityEngine) -> None:
        self.similarity_engine = similarity_engine

    def evaluate(
        self,
        relation_data: list[dict],
        dependency: dict[str, Any],
        domain_map: dict[str, str],
    ) -> dict[str, Any]:
        determinant = dependency.get("determinant", [])
        dependent = dependency.get("dependent", [])
        label = dependency.get("label", "unnamed_dependency")

        if not determinant or not dependent:
            raise ValueError("Dependency must include determinant and dependent attributes.")

        num_pairs = 0
        total_satisfaction = 0.0
        violations: list[dict[str, Any]] = []

        for i, left_row in enumerate(relation_data):
            for j, right_row in enumerate(relation_data):
                if i == j:
                    continue

                sim_x = self._aggregate_similarity(determinant, left_row, right_row, domain_map)
                sim_y = self._aggregate_similarity(dependent, left_row, right_row, domain_map)
                satisfaction = 1.0 - max(0.0, sim_x - sim_y)
                satisfaction = round(max(0.0, min(1.0, satisfaction)), 4)

                if sim_x > sim_y:
                    violations.append(
                        {
                            "pair": (i, j),
                            "sim_X": sim_x,
                            "sim_Y": sim_y,
                            "satisfaction": satisfaction,
                        }
                    )

                total_satisfaction += satisfaction
                num_pairs += 1

        average_satisfaction = round(total_satisfaction / num_pairs, 4) if num_pairs else 0.0

        return {
            "label": label,
            "determinant": determinant,
            "dependent": dependent,
            "satisfaction_degree": average_satisfaction,
            "violations": violations,
            "pairs_evaluated": num_pairs,
        }

    def _aggregate_similarity(
        self,
        attributes: list[str],
        left_row: dict,
        right_row: dict,
        domain_map: dict[str, str],
    ) -> float:
        if not attributes:
            return 0.0

        similarities: list[float] = []
        for attr in attributes:
            domain = domain_map.get(attr)
            left_value = left_row.get(attr)
            right_value = right_row.get(attr)
            sim = self.similarity_engine.similarity_fuzzy_values(domain, left_value, right_value)
            similarities.append(sim)

        return round(min(similarities), 4)
