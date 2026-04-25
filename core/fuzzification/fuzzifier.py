"""Convert crisp tuples into fuzzy representations.

Design principles
-----------------
* Fully config-driven: reads schema.yaml and domains.yaml at runtime.
* Zero hardcoded attribute names — works on ANY relation in schema.yaml.
* Each fuzzy tuple is a dict:
      { attribute_name: { label: membership_degree, ... } }
  Identifier attributes (domain: null) are passed through as-is.

Public API
----------
    fuzzifier = Fuzzifier(schema_path, domains_path)
    fuzzy_row  = fuzzifier.fuzzify_tuple(relation_name, crisp_dict)
    fuzzy_df   = fuzzifier.fuzzify_dataframe(relation_name, df)

Membership function implementations (all in [0.0, 1.0])
---------------------------------------------------------
    triangular(x, left, peak, right)
    trapezoidal(x, left_base, left_peak, right_peak, right_base)
    singleton(x, value)
    categorical_match(value, allowed_values)
"""

from __future__ import annotations

import math
import os
from typing import Any

import pandas as pd
import yaml


# ---------------------------------------------------------------------------
# 1. Low-level membership functions
#    All return a float in [0.0, 1.0].
#    They are module-level so they can be unit-tested independently.
# ---------------------------------------------------------------------------

def triangular(x: float, left: float, peak: float, right: float) -> float:
    """
    Standard triangular membership function.

         1  ·
            /\\
           /  \\
          /    \\
    0 ___/      \\___
       left  peak  right
    """
    if x <= left or x >= right:
        return 0.0
    if x <= peak:
        return (x - left) / (peak - left)
    return (right - x) / (right - peak)


def trapezoidal(
    x: float,
    left_base: float,
    left_peak: float,
    right_peak: float,
    right_base: float,
) -> float:
    """
    Standard trapezoidal membership function.

         1  ·___________·
            /           \\
           /             \\
    0 ____/               \\____
      l_base  l_peak  r_peak  r_base
    """
    if x <= left_base or x >= right_base:
        return 0.0
    if left_peak <= x <= right_peak:
        return 1.0
    if x < left_peak:
        return (x - left_base) / (left_peak - left_base)
    return (right_base - x) / (right_base - right_peak)


def singleton(x: float, value: float, tolerance: float = 1e-9) -> float:
    """Returns 1.0 only when x equals value (within tolerance)."""
    return 1.0 if math.isclose(x, value, abs_tol=tolerance) else 0.0


def categorical_match(value: Any, allowed_values: list) -> float:
    """Returns 1.0 if value is in allowed_values, else 0.0."""
    return 1.0 if str(value).strip() in [str(v).strip() for v in allowed_values] else 0.0


# ---------------------------------------------------------------------------
# 2. MembershipComputer — applies one domain to one crisp value
# ---------------------------------------------------------------------------

class MembershipComputer:
    """
    Given a domain definition (from domains.yaml), compute membership
    degrees for all labels in that domain.

    Parameters
    ----------
    domain_def : dict
        One domain entry from domains.yaml (already loaded as a Python dict).
    domain_name : str
        Used only for error messages.
    """

    def __init__(self, domain_def: dict, domain_name: str) -> None:
        self.domain_name = domain_name
        self.domain_def = domain_def
        self.is_categorical: bool = domain_def.get("type") == "categorical"
        self.labels: dict = domain_def.get("labels", {})

    def compute(self, value: Any) -> dict[str, float]:
        """
        Returns { label_name: membership_degree } for every label in the domain.

        Parameters
        ----------
        value : Any
            The crisp attribute value (numeric or string).
        """
        if self.is_categorical:
            return self._compute_categorical(value)
        return self._compute_numeric(value)

    def _compute_categorical(self, value: Any) -> dict[str, float]:
        memberships: dict[str, float] = {}
        for label, label_def in self.labels.items():
            allowed = label_def.get("values", [])
            memberships[label] = categorical_match(value, allowed)
        return memberships

    def _compute_numeric(self, value: Any) -> dict[str, float]:
        try:
            x = float(value)
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"[{self.domain_name}] Expected numeric value, got '{value}'"
            ) from exc

        memberships: dict[str, float] = {}
        for label, label_def in self.labels.items():
            mf_type = label_def.get("type", "").lower()
            params = label_def.get("params", [])

            if mf_type == "triangular":
                if len(params) != 3:
                    raise ValueError(
                        f"[{self.domain_name}.{label}] triangular requires 3 params, got {params}"
                    )
                memberships[label] = triangular(x, *params)

            elif mf_type == "trapezoidal":
                if len(params) != 4:
                    raise ValueError(
                        f"[{self.domain_name}.{label}] trapezoidal requires 4 params, got {params}"
                    )
                memberships[label] = trapezoidal(x, *params)

            elif mf_type == "singleton":
                if len(params) != 1:
                    raise ValueError(
                        f"[{self.domain_name}.{label}] singleton requires 1 param, got {params}"
                    )
                memberships[label] = singleton(x, params[0])

            else:
                raise ValueError(
                    f"[{self.domain_name}.{label}] Unknown membership function type: '{mf_type}'"
                )

        return memberships


# ---------------------------------------------------------------------------
# 3. Fuzzifier — main public class
# ---------------------------------------------------------------------------

class Fuzzifier:
    """
    Converts crisp tuples/DataFrames → fuzzy tuples for any relation
    defined in schema.yaml, using domain definitions from domains.yaml.

    Parameters
    ----------
    schema_path  : str   Path to config/schema.yaml
    domains_path : str   Path to config/domains.yaml
    """

    def __init__(self, schema_path: str, domains_path: str) -> None:
        self.schema_path = schema_path
        self.domains_path = domains_path

        self.schema: dict = self._load_yaml(schema_path)
        self.domains: dict = self._load_yaml(domains_path)

        self._computers: dict[str, MembershipComputer] = {
            name: MembershipComputer(defn, name)
            for name, defn in self.domains.get("domains", {}).items()
        }

    def fuzzify_tuple(self, relation_name: str, crisp_dict: dict) -> dict:
        relation_def = self._get_relation(relation_name)
        attributes = relation_def.get("attributes", {})

        fuzzy_tuple: dict = {}
        for attr_name, attr_meta in attributes.items():
            domain_name = attr_meta.get("domain")
            role = attr_meta.get("role", "fuzzy_attribute")

            if attr_name not in crisp_dict:
                fuzzy_tuple[attr_name] = None
                continue

            crisp_value = crisp_dict[attr_name]
            if domain_name is None or role == "identifier":
                fuzzy_tuple[attr_name] = crisp_value
            else:
                computer = self._get_computer(domain_name)
                fuzzy_tuple[attr_name] = computer.compute(crisp_value)

        return fuzzy_tuple

    def fuzzify_dataframe(self, relation_name: str, df: pd.DataFrame) -> list[dict]:
        return [
            self.fuzzify_tuple(relation_name, row.to_dict())
            for _, row in df.iterrows()
        ]

    def dominant_label(self, fuzzy_attr_value: dict) -> str:
        if not isinstance(fuzzy_attr_value, dict):
            return str(fuzzy_attr_value)
        return max(fuzzy_attr_value, key=fuzzy_attr_value.get)

    def pretty_print_tuple(self, fuzzy_tuple: dict) -> None:
        print("=" * 56)
        for attr, value in fuzzy_tuple.items():
            if isinstance(value, dict):
                non_zero = {k: round(v, 4) for k, v in value.items() if v > 0.0}
                dominant = self.dominant_label(value)
                print(f"  {attr:<22}  ->  {non_zero}")
                print(f"  {'':22}     dominant: [{dominant}]")
            else:
                print(f"  {attr:<22}  =  {value}")
        print("=" * 56)

    def list_relations(self) -> list[str]:
        return list(self.schema.get("relations", {}).keys())

    def list_domains(self) -> list[str]:
        return list(self.domains.get("domains", {}).keys())

    def get_fuzzy_attributes(self, relation_name: str) -> list[str]:
        rel = self._get_relation(relation_name)
        return [
            name
            for name, meta in rel.get("attributes", {}).items()
            if meta.get("domain") is not None
        ]

    @staticmethod
    def _load_yaml(path: str) -> dict:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Config file not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    def _get_relation(self, relation_name: str) -> dict:
        relations = self.schema.get("relations", {})
        if relation_name not in relations:
            available = list(relations.keys())
            raise KeyError(
                f"Relation '{relation_name}' not found in schema. Available: {available}"
            )
        return relations[relation_name]

    def _get_computer(self, domain_name: str) -> MembershipComputer:
        if domain_name not in self._computers:
            available = list(self._computers.keys())
            raise KeyError(
                f"Domain '{domain_name}' not found in domains config. Available: {available}"
            )
        return self._computers[domain_name]


if __name__ == "__main__":
    SCHEMA_PATH = os.path.normpath(
        os.path.join(os.path.dirname(__file__), "..", "..", "config", "schema.yaml")
    )
    DOMAINS_PATH = os.path.normpath(
        os.path.join(os.path.dirname(__file__), "..", "..", "config", "domains.yaml")
    )

    print("Fuzzy DB Engine — Fuzzifier Self-Test")
    print("=" * 56)

    fz = Fuzzifier(SCHEMA_PATH, DOMAINS_PATH)
    print(f"Relations loaded  : {fz.list_relations()}")
    print(f"Domains loaded    : {fz.list_domains()}")

    crisp_employee = {
        "emp_id": 101,
        "name": "Alice",
        "age": 34,
        "experience_years": 9,
        "salary": 8500,
        "department": "Engineering",
        "performance_score": 82,
    }
    print("\nCrisp Employee tuple:")
    print(f"  {crisp_employee}\n")
    fuzzy_emp = fz.fuzzify_tuple("Employee", crisp_employee)
    fz.pretty_print_tuple(fuzzy_emp)

    crisp_project = {
        "project_id": 1,
        "project_name": "DataLake Upgrade",
        "budget": 350000,
        "duration_months": 14,
        "priority": "P1",
        "completion_pct": 68,
    }
    print("\nCrisp Project tuple:")
    print(f"  {crisp_project}\n")
    fuzzy_proj = fz.fuzzify_tuple("Project", crisp_project)
    fz.pretty_print_tuple(fuzzy_proj)

    print("\nDataFrame fuzzification test:")
    sample_data = pd.DataFrame([
        {
            "emp_id": 1,
            "name": "Bob",
            "age": 22,
            "experience_years": 1,
            "salary": 2500,
            "department": "HR",
            "performance_score": 45,
        },
        {
            "emp_id": 2,
            "name": "Carol",
            "age": 45,
            "experience_years": 18,
            "salary": 14000,
            "department": "Engineering",
            "performance_score": 91,
        },
        {
            "emp_id": 3,
            "name": "Dave",
            "age": 58,
            "experience_years": 32,
            "salary": 18500,
            "department": "Sales",
            "performance_score": 73,
        },
    ])

    fuzzy_rows = fz.fuzzify_dataframe("Employee", sample_data)
    for i, row in enumerate(fuzzy_rows):
        print(f"\nRow {i + 1} dominant labels:")
        for attr, val in row.items():
            if isinstance(val, dict):
                dom = fz.dominant_label(val)
                max_deg = max(val.values())
                print(f"  {attr:<22} -> {dom} ({max_deg:.3f})")
            else:
                print(f"  {attr:<22} = {val}")

    print("\nSelf-test complete.")
