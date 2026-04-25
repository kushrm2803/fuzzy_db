"""Normalization operations for fuzzy relational schemas."""

from __future__ import annotations

from typing import Any


class Normalization:
    """Analyze fuzzy relations and propose normalized decompositions."""

    def normalize(self, relation_name: str, relation_def: dict[str, Any]) -> dict[str, Any]:
        attributes = list(relation_def.get("attributes", {}).keys())
        candidate_keys = relation_def.get("candidate_keys", [])
        declared_ffds = relation_def.get("declared_ffds", [])

        partial_dependencies: list[dict[str, Any]] = []
        transitive_dependencies: list[dict[str, Any]] = []

        key_sets = [set(key) for key in candidate_keys]

        for ffd in declared_ffds:
            determinant = set(ffd.get("determinant", []))
            dependent = set(ffd.get("dependent", []))
            label = ffd.get("label", "unnamed_dependency")

            is_full_key = any(determinant == key_set for key_set in key_sets)
            is_partial_key = any(determinant < key_set for key_set in key_sets)

            if is_partial_key and dependent and not is_full_key:
                partial_dependencies.append(
                    {
                        "label": label,
                        "determinant": list(determinant),
                        "dependent": list(dependent),
                        "reason": "partial dependency on a subset of a candidate key",
                    }
                )

        for left in declared_ffds:
            left_det = set(left.get("determinant", []))
            left_dep = set(left.get("dependent", []))
            for right in declared_ffds:
                if left is right:
                    continue
                right_det = set(right.get("determinant", []))
                if left_dep & right_det:
                    transitive_dependencies.append(
                        {
                            "source_dependency": left.get("label", "unnamed_dependency"),
                            "intermediate_dependency": right.get("label", "unnamed_dependency"),
                            "transitive_attributes": list(left_dep & right_det),
                            "reason": "transitive dependency through intermediate attribute set",
                        }
                    )

        decomposed_relations: list[dict[str, Any]] = []
        if partial_dependencies or transitive_dependencies:
            for dep in partial_dependencies:
                relation_name_suffix = "_".join(dep["determinant"] + dep["dependent"])
                decomposed_relations.append(
                    {
                        "relation_name": f"{relation_name}_{relation_name_suffix}",
                        "attributes": dep["determinant"] + dep["dependent"],
                        "justification": dep["reason"],
                    }
                )

            for dep in transitive_dependencies:
                decomposed_relations.append(
                    {
                        "relation_name": f"{relation_name}_transitive_{len(decomposed_relations) + 1}",
                        "attributes": list(set(dep["transitive_attributes"])),
                        "justification": dep["reason"],
                    }
                )

        return {
            "relation_name": relation_name,
            "original_attributes": attributes,
            "candidate_keys": candidate_keys,
            "declared_ffds": declared_ffds,
            "partial_dependencies": partial_dependencies,
            "transitive_dependencies": transitive_dependencies,
            "decomposed_relations": decomposed_relations,
            "is_normalized": not (partial_dependencies or transitive_dependencies),
        }
