"""Fuzzy keys and approximate key validation."""

from __future__ import annotations

from typing import Any

from core.similarity.similarity import SimilarityEngine


class FuzzyKeys:
    """Validate candidate fuzzy keys using similarity-based collisions."""

    def __init__(self, similarity_engine: SimilarityEngine) -> None:
        self.similarity_engine = similarity_engine

    def validate(
        self,
        rows: list[dict],
        candidate_keys: list[list[str]],
        domain_map: dict[str, str],
        alpha: float = 0.9,
    ) -> dict[str, Any]:
        results: list[dict[str, Any]] = []

        for key in candidate_keys:
            collisions: list[dict[str, Any]] = []
            total_pairs = 0
            for i in range(len(rows)):
                for j in range(i + 1, len(rows)):
                    total_pairs += 1
                    similarity = self._key_similarity(key, rows[i], rows[j], domain_map)
                    if similarity >= alpha:
                        collisions.append(
                            {
                                "pair": (i, j),
                                "similarity": round(similarity, 4),
                            }
                        )

            validity = 1.0 - (len(collisions) / total_pairs if total_pairs else 0.0)
            results.append(
                {
                    "candidate_key": key,
                    "alpha": alpha,
                    "validity_degree": round(validity, 4),
                    "collision_count": len(collisions),
                    "total_pairs": total_pairs,
                    "violations": collisions,
                }
            )

        overall_degree = (
            sum(item["validity_degree"] for item in results) / len(results)
            if results
            else 0.0
        )

        return {
            "alpha": alpha,
            "overall_validity_degree": round(overall_degree, 4),
            "keys": results,
        }

    def _key_similarity(
        self,
        key_attributes: list[str],
        left_row: dict,
        right_row: dict,
        domain_map: dict[str, str],
    ) -> float:
        similarities: list[float] = []
        for attr in key_attributes:
            left_value = left_row.get(attr)
            right_value = right_row.get(attr)
            domain = domain_map.get(attr)

            if domain is None:
                sim = 1.0 if left_value == right_value else 0.0
            else:
                sim = self.similarity_engine.similarity_fuzzy_values(domain, left_value, right_value)

            similarities.append(sim)

        return round(min(similarities) if similarities else 0.0, 4)
