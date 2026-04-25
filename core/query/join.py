"""Fuzzy join operator."""

from __future__ import annotations

from typing import Any

from core.similarity.similarity import SimilarityEngine


class Join:
    """Perform fuzzy joins over relations using similarity degrees."""

    def __init__(self, similarity_engine: SimilarityEngine) -> None:
        self.similarity_engine = similarity_engine

    def join(
        self,
        left: list[dict],
        right: list[dict],
        condition: dict[str, Any],
        alpha: float = 0.0,
        left_domain_map: dict[str, str] | None = None,
        right_domain_map: dict[str, str] | None = None,
    ) -> list[dict]:
        left_attr = condition.get("left_attribute")
        right_attr = condition.get("right_attribute")
        left_domain = condition.get("left_domain")
        right_domain = condition.get("right_domain")

        if left_attr is None or right_attr is None:
            raise ValueError("Join condition must define left_attribute and right_attribute.")

        if left_domain is None and left_domain_map is not None:
            left_domain = left_domain_map.get(left_attr)
        if right_domain is None and right_domain_map is not None:
            right_domain = right_domain_map.get(right_attr)

        if left_domain is None and right_domain is None:
            raise ValueError("Join condition must resolve a domain for the join attributes.")

        if left_domain is None:
            left_domain = right_domain
        if right_domain is None:
            right_domain = left_domain

        if left_domain != right_domain:
            raise ValueError(
                f"Join domains must match for similarity-based join: {left_domain} != {right_domain}"
            )

        domain = left_domain
        results: list[dict] = []

        for left_row in left:
            for right_row in right:
                left_value = left_row.get(left_attr)
                right_value = right_row.get(right_attr)
                degree = self.similarity_engine.similarity_fuzzy_values(
                    domain, left_value, right_value
                )

                if degree < alpha:
                    continue

                combined = self._combine_rows(left_row, right_row)
                combined["degree"] = round(degree, 4)
                results.append({"tuple": combined, "degree": round(degree, 4)})

        results.sort(key=lambda item: item["degree"], reverse=True)
        return results

    @staticmethod
    def _combine_rows(left_row: dict, right_row: dict) -> dict:
        combined: dict = {}
        for key, value in left_row.items():
            combined[key] = value

        for key, value in right_row.items():
            if key in combined:
                combined[f"right.{key}"] = value
            else:
                combined[key] = value

        return combined
